"""The training data of the vision adapter, as files (format: data/README.md).

align_train.py draws its pictures while it trains: every picture is a function of the seed and the step, nothing is read
from disk. This script writes the description of every picture of a whole run, and draws some of them:

  train/pairs.jsonl           one row per training scene. The same scene is drawn twice: all digits black (what the adapted
                              model sees) and every digit in the colour of the mapping (what the unchanged model sees)
  train/keep.jsonl            the "other pictures" of every step, which must stay as the unchanged model sees them
  train/ink_questions.jsonl   second phase: the pictures and questions of the truthfulness term
  train/images/               the pictures of the first --render steps (of each phase for the ink questions)

No task of the benchmark appears here: the scenes are random scatters, no figure is hidden, nothing is counted or asked
except the ink colour in the second phase.

The scene generator and the drawing are taken from align_train.py's own source, so the two cannot drift apart; --check
draws every rendered row a second time from its jsonl row alone and compares the pixels.

usage:  SYN_SMOOTH=4 SYN_PHOTOS=/path/to/mmbench_dev.parquet python data/make_train.py [--render 100] [--check]
"""
import argparse
import ast
import hashlib
import io
import json
import os
import random
import sys
import types

import numpy as np
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import looks as _looks                     # noqa: E402
from scene_lib import Scenes               # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--scheme", default="id9_basic")
p.add_argument("--seed", type=int, default=1)
p.add_argument("--steps", type=int, default=6500, help="training steps in all (both phases)")
p.add_argument("--phase2_from", type=int, default=4501, help="first step with the truthfulness term")
p.add_argument("--batch_size", type=int, default=4)
p.add_argument("--truth_batch", type=int, default=4)
p.add_argument("--symbols", type=int, nargs="+", default=[36, 48])
p.add_argument("--n_symbols", type=int, nargs=2, default=[20, 60])
p.add_argument("--render", type=int, default=100, help="draw the pictures of this many steps")
p.add_argument("--check", action="store_true")
p.add_argument("--out", default=os.path.join(ROOT, "data", "train"))
a = p.parse_args()
assert os.environ.get("SYN_SMOOTH") == "4", "the format of data/ has soft-edged strokes: set SYN_SMOOTH=4"

# ---- scene(), picture() and the constants they use, from align_train.py's source
src = open(os.path.join(ROOT, "align_train.py")).read()
tree = ast.parse(src)
g = {"random": random, "np": np, "Image": Image, "looks": _looks.LOOKS[a.scheme], "GREY_ORDER": _looks.GREY_ORDER,
     "args": types.SimpleNamespace(seed=a.seed, symbols=a.symbols, n_symbols=a.n_symbols),
     "DRAW": {size: Scenes(["1"], ["black"], size=size) for size in a.symbols}}
for node in tree.body:
    if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in ("GREY_ORDER", "OTHER", "TRUTH_Q"):
        exec(ast.get_source_segment(src, node), g)
    if isinstance(node, ast.FunctionDef) and node.name in ("scene", "picture"):
        exec(ast.get_source_segment(src, node), g)
scene, picture, ORDER, TRUTH_Q, LOOK = g["scene"], g["picture"], g["GREY_ORDER"], g["TRUTH_Q"], g["looks"]
VERSION = {"plain": "black", "coded": "coloured", "swapped": "swapped", "other": "one_colour"}      # align_train.py's names -> names used in the files


def symbols(sc):
    """[digit, x, y] with the pixel at which the digit's tile is pasted (its top-left corner)."""
    return [[d, int(x), int(y)] for d, x, y in sc[0]]


def inks(row):
    """digit -> colour of a row's picture."""
    v = row["version"]
    if v == "black":
        return {d: "black" for d in ORDER}
    if v == "one_colour":
        return {d: row["colour"] for d in ORDER}
    shift = row.get("shift", 0)          # swapped: every digit has the colour of the digit `shift` places further in ORDER
    return {d: LOOK[ORDER[(ORDER.index(d) + shift) % 9]] for d in ORDER}


def draw(row):
    """The picture of a row, from the row alone."""
    img, ink = Image.new("RGB", (512, 512), "white"), inks(row)
    for d, x, y in row["symbols"]:
        img.paste(g["DRAW"][row["symbol_size"]].digit(d, ink[d]), (x, y))
    return img


def same(x, y):
    return x.size == y.size and x.tobytes() == y.tobytes()


def save(img, *parts):
    path = os.path.join(a.out, "images", *parts)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path)


# ---- the photographs of the keep term: only their number and their hashes are needed here
photos = None
if os.environ.get("SYN_PHOTOS"):
    import pandas as pd
    photos, seen = [], set()
    for b in pd.read_parquet(os.environ["SYN_PHOTOS"], columns=["image"])["image"]:
        h = hashlib.sha1(b["bytes"]).hexdigest()
        if h not in seen:
            seen.add(h)
            photos.append(h)
    print("photographs:", len(photos), "(the last 100 are held out for the check during training)")
SHAPES = Scenes(["triangle", "heart", "star", "square"], ["red", "green", "blue", "purple"], seed=7)

os.makedirs(a.out, exist_ok=True)
n_drawn = n_checked = 0
with open(os.path.join(a.out, "pairs.jsonl"), "w") as f_pairs, open(os.path.join(a.out, "keep.jsonl"), "w") as f_keep, \
        open(os.path.join(a.out, "ink_questions.jsonl"), "w") as f_ink:
    for step in range(1, a.steps + 1):
        shown = step <= a.render
        # 1. the association: black picture -> tokens of the coloured picture
        for k in range(a.batch_size):
            sc = scene(f"{step} {k}")
            row = {"id": f"p{step:05d}_{k}", "step": step, "symbol_size": sc[1], "n_symbols": len(sc[0]), "symbols": symbols(sc)}
            f_pairs.write(json.dumps(row) + "\n")
            if shown:
                for version, how in (("black", "plain"), ("coloured", "coded")):
                    img = picture(sc, how)
                    save(img, "pairs", version, row["id"] + ".png")
                    n_drawn += 1
                    if a.check:
                        assert same(img, draw({**row, "version": version})), row["id"]
                        n_checked += 1
        # 2. the other pictures of the step (align_train.py: keep_pictures(f"{step} 0", batch_size))
        key = f"{step} 0"
        r = random.Random(f"keep {a.seed} {key}")
        for k in range(a.batch_size):
            kind = ("photo", "digits", "coded", "shapes")[k % 4]
            row = {"id": f"k{step:05d}_{k}", "step": step}
            if kind == "photo":
                if photos is None:
                    row.update(kind="photo")          # without SYN_PHOTOS the choice cannot be reproduced; the later draws of r are then off as well
                else:
                    i = r.choice(range(len(photos) - 100))
                    row.update(kind="photo", photo_index=i, photo_sha1=photos[i])
            elif kind in ("digits", "coded"):
                sc = scene(f"keep {key} {k}")
                row.update(kind="digits", version=VERSION["other" if kind == "digits" else "coded"], symbol_size=sc[1], n_symbols=len(sc[0]), symbols=symbols(sc),
                           **({"colour": sc[2]} if kind == "digits" else {}))
                if shown:
                    img = picture(sc, "other" if kind == "digits" else "coded")
                    save(img, "keep", row["id"] + ".png")
                    n_drawn += 1
                    if a.check:
                        assert same(img, draw(row)), row["id"]
                        n_checked += 1
            else:
                row.update(kind="shapes", objects=SHAPES.make(r.randint(4, 16), r.randint(0, 10 ** 6)))
            f_keep.write(json.dumps(row) + "\n")
        # 3. second phase: questions about the ink (align_train.py: truth_inputs(step))
        if step >= a.phase2_from:
            shown = step < a.phase2_from + a.render
            r = random.Random(f"truth {a.seed} {step} False")
            for k in range(a.truth_batch):
                sc = scene(f"truth {step} {k} False")
                how = r.choice(["plain", "plain", "coded", "swapped", "other"])
                d = r.choice(sorted({d_ for d_, _, _ in sc[0]}))
                question = r.choice(TRUTH_Q).format(d=d)
                row = {"id": f"q{step:05d}_{k}", "step": step, "version": VERSION[how], "digit_asked": d, "question": question,
                       "symbol_size": sc[1], "n_symbols": len(sc[0]), "symbols": symbols(sc)}
                if how == "swapped":
                    row["shift"] = random.Random(f"shift {sc[0][0]}").randint(1, 8)
                if how == "other":
                    row["colour"] = sc[2]
                row["ink_of_digit_asked"] = inks(row)[d]
                f_ink.write(json.dumps(row) + "\n")
                if shown:
                    img = picture(sc, how)
                    save(img, "ink_questions", row["id"] + ".png")
                    n_drawn += 1
                    if a.check:
                        assert same(img, draw(row)), row["id"]
                        n_checked += 1
        if step % 1000 == 0:
            print("step", step, flush=True)
print("pictures drawn:", n_drawn, "| drawn again from their rows and equal:", n_checked)
for name in ("pairs", "keep", "ink_questions"):
    print(name, sum(1 for _ in open(os.path.join(a.out, name + ".jsonl"))), "rows")
