"""The benchmark: four tasks on pictures of block digits, all drawn in black.

A picture shows many small digits of two kinds: the target digit and the background digit. The answer depends on WHERE the
target digits are, so they have to be told from the background digits and seen together (the classic embedded-figures test of
synesthesia, Ramachandran & Hubbard 2001: a few 2s forming a triangle in a field of 5s).

  figure   the targets lie on the points of a figure; which one: square, triangle, diamond, cross          chance 25%
  odd      a single target among the background digits; in which quadrant of the image is it               chance 25%
  count    3 to 8 targets among the background digits; how many                                            chance 16.7%
  path     hidden-path tracing on a grid: a path of targets leads from the start S (left) to one of three
           exits A, B, C (right); the other two exits have dead-end pieces. Which exit is reached          chance 33.3%

Digit pairs (--role_mix): the digits 1-9 fall into a pattern class (looks.PATTERN: 3, 7, 1, 9) and a background class
(5, 2, 8, 4, 6). Every digit is the target in some items and the background in others, but a pattern-class digit is the
target in most of its items and a background-class digit is the background in most of its. Default 60 / 20 / 10 / 10:
shares of items with (pattern target, background-class background), the reverse, both pattern, both background.

Picture versions of the same item:
  plain            every digit black: the TEST picture
  --schemes NAME   the digit -> look mapping NAME of looks.py drawn into the picture (what a code could give at best)
  --targets_only   only the target digits (what the model can do when nothing is in the way)

Scoring: figure, odd, count: the reply is generated and the last answer word in it counts. path: forced choice (--choice):
the option whose first token is the most likely first token of the reply; the scores of the options are saved so that the
model's preference for a letter can be taken out (bench_table.py).

--model export   writes the benchmark files (benchmark/README.md) instead of running a model; OUT = the benchmark folder.
With SYN_ADAPTER / SYN_TAG set, the trained vision adapter is folded into the model first (results in their own folder);
with SYN_INJECT or SYN_PROJECT see inject.py.

Output: results/<model>/embedded/<name>_s<symbol>.jsonl and embedded_<name>.json
        name = [<task>_]digits9_<scattered|grid>[_<scheme>][_targets_only]<label>
"""
import argparse
import itertools
import json
import os
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import looks
from common import FONT_BOLD, out_dir, save_json
from scene_lib import Scenes

FIGURES = ["square", "triangle", "diamond", "cross"]
POINTS = {"triangle": [(0, 0), (-0.5, 1), (0.5, 1), (-1, 2), (0, 2), (1, 2)],          # in units of --step symbol sizes
          "square": [(-1, 0), (0, 0), (1, 0), (-1, 1), (1, 1), (-1, 2), (0, 2), (1, 2)],
          "diamond": [(0, 0), (-0.5, 0.5), (0.5, 0.5), (-1, 1), (1, 1), (-0.5, 1.5), (0.5, 1.5), (0, 2)],
          "cross": [(0, 0), (0, 1), (0, 2), (-1, 1), (1, 1), (0, 0.5), (0, 1.5), (-0.5, 1), (0.5, 1)]}
QUADRANTS = ["top-left", "top-right", "bottom-left", "bottom-right"]
COUNTS = ["3", "4", "5", "6", "7", "8"]
EXITS = ["A", "B", "C"]
ANSWERS_OF = {"figure": FIGURES, "odd": QUADRANTS, "count": COUNTS, "path": EXITS}
QUESTIONS = {
    "figure": "The image shows many small symbols. Most of them are {d}s and some are {t}s. What figure do the {t}s form? "
              "Answer with one of: square, triangle, diamond, cross.",
    "odd": "The image shows many small symbols. All of them are {d}s except one, which is a {t}. In which quadrant of the image is "
           "the {t}? Answer with one of: top-left, top-right, bottom-left, bottom-right.",
    "count": "The image shows many small symbols. Most of them are {d}s and a few are {t}s. How many {t}s are there? Answer with a number.",
    "path": "The image shows a grid of small symbols, {t}s and {d}s. The letter S on the left marks the start, and the letters A, B and C "
            "on the right mark three exits. Start at S and step only along {t}s, moving left, right, up or down (never diagonally). "
            "Which exit do you reach? Answer with one letter only: A, B or C."}

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, help="a model id, or 'export' to write the benchmark files")
p.add_argument("--task", choices=list(ANSWERS_OF), default="figure")
p.add_argument("--symbols", type=int, nargs="+", default=[36, 48], help="symbol sizes in pixels; each is run on the same items")
p.add_argument("--n_items", type=int, default=400)
p.add_argument("--role_mix", type=float, nargs=4, default=[60, 20, 10, 10], metavar=("PB", "BP", "PP", "BB"),
               help="shares of items (any unit) whose (target / background) digits are (pattern class / background class), "
                    "(background / pattern), (pattern / pattern), (background / background)")
p.add_argument("--schemes", nargs="+", default=None, help="mappings of looks.py drawn into the picture, each run on the same items")
p.add_argument("--targets_only", action="store_true", help="only the target digits are drawn")
p.add_argument("--choice", action="store_true", help="forced choice by the first reply token (see the top of the file); used for path")
p.add_argument("--direct", action="store_true",
               help="add 'Reply with the answer only, without any explanation.' to the question (not for path, whose question "
                    "already asks for one letter only). For models that otherwise reason at length and run out of tokens "
                    "before they answer (Qwen3.8 with thinking switched off)")
p.add_argument("--n_symbols", type=int, default=48, help="figure, odd, count: digits in the picture")
p.add_argument("--apart", type=float, default=1.25, help="figure, odd, count: least distance between digits, in symbol sizes")
p.add_argument("--step", type=float, default=2.2, help="figure: distance between neighbouring points of the figure, in symbol sizes")
p.add_argument("--grid", type=int, default=7, help="path: the grid is --grid x --grid digits")
p.add_argument("--jitter", type=int, default=3, help="path: every digit is moved by up to this many pixels")
p.add_argument("--label", default="", help="added to the names of the result files (e.g. _v2t test items, _v2d dev items)")
p.add_argument("--split", default="test", help="--model export: name of the split written (give --seed 0 for test, 1 for dev)")
p.add_argument("--max_new_tokens", type=int, default=400, help="room for models that reason before they answer")
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
ANSWERS = ANSWERS_OF[args.task]
LAYOUT = "grid" if args.task == "path" else "scattered"


# ---------------------------------------------------------------------------------------------------------------- items
def role_plan():
    """For every item its (target, background) pair and a number that sets its answer (number % answers). Inside each kind
    of pair the ordered pairs are used in turn (each round in a new order); the answers come in equal shares over all
    items and, to within one, inside each kind."""
    P, B = looks.PATTERN, looks.BACKGROUND
    groups = [[(t, d) for t in P for d in B], [(t, d) for t in B for d in P], list(itertools.permutations(P, 2)), list(itertools.permutations(B, 2))]
    exact = np.array(args.role_mix) / sum(args.role_mix) * args.n_items
    counts = np.floor(exact).astype(int)
    for k in np.argsort(-(exact - counts))[:args.n_items - counts.sum()]:          # largest remainders get the items left over
        counts[k] += 1
    r = np.random.RandomState(args.seed + 101)
    plan = []
    for prs, n_k in zip(groups, counts):
        order = [prs[k] for _ in range(-(-n_k // len(prs))) for k in r.permutation(len(prs))][:n_k]
        plan += [(pair, len(plan) + j) for j, pair in enumerate(order)]
    return [plan[k] for k in r.permutation(len(plan))]


def reached(cells, start):
    """The cells that can be reached from start by steps to the four neighbours, staying on cells."""
    seen, todo = {start}, [start]
    while todo:
        r, c = todo.pop()
        for q in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
            if q in cells and q not in seen:
                seen.add(q)
                todo.append(q)
    return seen


def make_path(rng, n, answer):
    """Hidden path: target cells of an n x n grid. A path runs from the start (start row, first column) to the exit number
    `answer` (last column), to the right with up to two vertical pieces; each of the other two exits has a dead-end piece
    of 2-4 cells (half of them with a bend) that does not touch the path. Returns start row, exit rows, path, dead ends."""
    span = lambda a, b: range(min(a, b), max(a, b) + 1)          # noqa: E731
    while True:
        exits = sorted(rng.choice(n, 3, replace=False).tolist())
        start, mid = int(rng.randint(n)), int(rng.randint(n))
        c1, c2 = sorted(rng.choice(np.arange(1, n - 1), 2, replace=False).tolist())
        goal = exits[answer]
        if exits[1] - exits[0] < 2 or exits[2] - exits[1] < 2 or (mid == start and goal == start):       # exits apart; at least one bend
            continue
        path = ({(start, c) for c in range(0, c1 + 1)} | {(r, c1) for r in span(start, mid)} | {(mid, c) for c in range(c1, c2 + 1)}
                | {(r, c2) for r in span(mid, goal)} | {(goal, c) for c in range(c2, n)})
        dead, pieces = set(), []
        for k, x in enumerate(exits):
            if k != answer:
                length = int(rng.randint(2, 5))
                piece = {(x, c) for c in range(n - length, n)}
                if rng.rand() < 0.5:
                    way, more = int(rng.choice([-1, 1])), int(rng.randint(1, 3))
                    piece |= {(x + way * j, n - length) for j in range(1, more + 1)}
                pieces.append(((x, n - 1), piece))
                dead |= piece
        if any(not (0 <= r < n and 0 <= c < n) for r, c in dead) or path & dead:
            continue
        if reached(path | dead, (start, 0)) != path or any((x, n - 1) in path for k, x in enumerate(exits) if k != answer):
            continue                                                                # a dead end touches the path, or the path passes another exit
        if any(reached(dead, at) != piece for at, piece in pieces):                  # the two dead ends touch each other
            continue
        if sum((r + 1, c) in path for r, c in path) + sum((r, c + 1) in path for r, c in path) != len(path) - 1:
            continue                                                                # the path touches itself: it must be one line of cells
        return start, exits, sorted(path), sorted(dead)


def make_items():
    rng = np.random.RandomState(args.seed)
    plan = role_plan()
    items = []
    for i in range(args.n_items):
        (target, distractor), number = plan[i]
        item = {"id": i, "figure": ANSWERS[number % len(ANSWERS)], "target": target, "distractor": distractor}
        if args.task == "path":
            n = args.grid
            start, exits, path, dead = make_path(rng, n, number % 3)
            item.update(cells=sorted(path + dead), start_row=start, exit_rows=exits, path=path, dead_ends=dead,
                        jitter=rng.randint(-args.jitter, args.jitter + 1, size=(n, n, 2)).tolist())
        else:
            if args.task == "figure":          # three draws that no longer set anything; kept so that the items stay the same
                e = int(rng.choice([5, 7]))
                rng.randint(0, 10 - e + 1), rng.randint(0, 10 - e + 1), rng.randint(-3, 4, size=(10, 10, 2))
            item["seed"] = int(rng.randint(0, 2 ** 31 - 1))          # the layout of the picture
        items.append(item)
    return items


def pair_kind(i):
    name = lambda d: "pattern" if d in looks.PATTERN else "background"          # noqa: E731
    return name(i["target"]) + "/" + name(i["distractor"])


# ------------------------------------------------------------------------------------------------------------- pictures
def fill(placed, symbol, rng):
    """Adds digits at random places, not nearer than --apart symbol sizes to anything, until --n_symbols are placed."""
    tries, apart = 0, args.apart * symbol
    while len(placed) < args.n_symbols and tries < 20000:
        tries += 1
        q = rng.uniform(0, 512 - symbol, 2)
        if all(np.hypot(q[0] - x, q[1] - y) >= apart for x, y in placed):
            placed.append(tuple(q))
    return placed


def places(item, symbol, margin=14):
    """figure, odd, count: top-left corners of the targets and of the background digits."""
    rng = np.random.RandomState(item["seed"])
    if args.task == "figure":          # targets on the figure's points (each moved a little), the rest at random around them
        pts = np.array(POINTS[item["figure"]]) * args.step * symbol
        room = 512 - symbol - (pts.max(0) - pts.min(0))
        origin = np.array([rng.uniform(0, max(room[0], 1)), rng.uniform(0, max(room[1], 1))]) - pts.min(0)
        targets = [tuple(q) for q in (pts + origin + rng.uniform(-0.08, 0.08, pts.shape) * symbol)]
        return targets, fill(list(targets), symbol, rng)[len(targets):]
    if args.task == "odd":             # the single target inside its quadrant, not nearer than margin to the middle lines or the border
        right, bottom = item["figure"].endswith("right"), item["figure"].startswith("bottom")
        lo, hi = margin, 256 - symbol - margin
        target = (rng.uniform(lo, hi) + 256 * right, rng.uniform(lo, hi) + 256 * bottom)
        return [target], fill([target], symbol, rng)[1:]
    placed = fill([], symbol, rng)     # count: all digits at random places; the first int(answer) of them are the targets
    n = int(item["figure"])
    return placed[:n], placed[n:]


def grid_xy(item, r, c, symbol):
    """path: top-left corner of the digit in grid cell (r, c). One more column on each side holds S and the exit letters, and
    there is the same room above and below, so the picture stays square."""
    cell = 512 / (args.grid + 2)
    dx, dy = item["jitter"][r][c]
    return (c + 1) * cell + (cell - symbol) / 2 + dx, (r + 1) * cell + (cell - symbol) / 2 + dy


def marks(item, symbol):
    """path: the letters beside the grid, [text, x, y]: S left of the start row, A, B, C right of the exit rows (top to bottom)."""
    cell = 512 / (args.grid + 2)
    at = lambda r, col: [col * cell + (cell - symbol) / 2, (r + 1) * cell + (cell - symbol) / 2]          # noqa: E731
    return [["S"] + at(item["start_row"], 0)] + [[e] + at(r, args.grid + 1) for e, r in zip(EXITS, item["exit_rows"])]


def letter(text, symbol):
    """A bold black capital letter in a white tile of the symbol's size."""
    tile = Image.new("RGB", (symbol, symbol), "white")
    ImageDraw.Draw(tile).text((symbol / 2, symbol / 2), text, fill="black", font=ImageFont.truetype(FONT_BOLD, round(0.9 * symbol)), anchor="mm")
    return tile


def geometry(item, symbol):
    """[digit, x, y] of every digit of the picture (targets and background), as drawn in the plain version."""
    if args.task == "path":
        inside = {tuple(c) for c in item["cells"]}
        return [[item["target"] if (r, c) in inside else item["distractor"]] + list(grid_xy(item, r, c, symbol))
                for r in range(args.grid) for c in range(args.grid)]
    targets, others = places(item, symbol)
    return [[item["target"], x, y] for x, y in targets] + [[item["distractor"], x, y] for x, y in others]


scheme = None          # set in the loops below


def picture(item, symbol):
    colour = looks.LOOKS[scheme] if scheme else {d: "black" for d in "123456789"}
    draw = Scenes(["1"], ["black"], size=symbol)
    img = Image.new("RGB", (512, 512), "white")
    symbols = geometry(item, symbol)
    if args.task != "path":            # background digits first, the targets on top
        symbols = symbols[len(places(item, symbol)[0]):] + symbols[:len(places(item, symbol)[0])]
    for d, x, y in symbols:
        if not (args.targets_only and d != item["target"]):
            img.paste(draw.digit(d, colour[d]), (int(x), int(y)))
    if args.task == "path":
        for text, x, y in marks(item, symbol):
            img.paste(letter(text, symbol), (int(x), int(y)))
    return img


DIRECT = " Reply with the answer only, without any explanation." if args.direct and args.task != "path" else ""


def ask(i):
    return QUESTIONS[args.task].format(d=i["distractor"], t=i["target"])


def file_name():
    return (("" if args.task == "figure" else args.task + "_") + f"digits9_{LAYOUT}" + (f"_{scheme}" if scheme else "")
            + ("_targets_only" if args.targets_only else "") + args.label)


def said(reply):
    """The answers named in the reply, in order (a reply that reasons first: the last one counts)."""
    if args.task == "path":
        return re.findall(r"\b([ABC])\b", reply)
    if args.task == "count":
        return re.findall(r"\d+", reply)
    reply = reply.lower().replace("upper", "top").replace("lower", "bottom")          # 'upper left', 'lower-right' -> top-left, bottom-right
    return re.findall(r"\b(" + "|".join(ANSWERS) + r")\b", re.sub(r"\b(top|bottom)[\s-]+(left|right)\b", r"\1-\2", reply))


items = make_items()

# ------------------------------------------------------------------------------------------------- the benchmark files
if args.model == "export":
    root_ = os.path.join(os.environ.get("OUT", "benchmark"), args.task, args.split)
    rows_ = []
    for scheme in (args.schemes or [None]):
        variant = "alone" if args.targets_only else f"cue_{scheme}" if scheme else "plain"
        for symbol in args.symbols:
            folder_ = os.path.join(root_, "images", variant, f"s{symbol}")
            os.makedirs(folder_, exist_ok=True)
            for i in items:
                name_ = f"{args.task}_{args.split}_{i['id']:04d}"
                picture(i, symbol).save(os.path.join(folder_, name_ + ".png"))
                if variant == "plain":
                    symbols_ = [[d, round(float(x), 1), round(float(y), 1)] for d, x, y in geometry(i, symbol)]
                    rows_.append({"id": f"{name_}_s{symbol}", "item": name_, "task": args.task, "split": args.split, "symbol_size": symbol,
                                  "image": f"images/{{variant}}/s{symbol}/{name_}.png", "question": ask(i), "options": ANSWERS, "answer": i["figure"],
                                  "target": i["target"], "distractor": i["distractor"], "pair_kind": pair_kind(i), "layout": LAYOUT,
                                  "n_symbols": len(symbols_), "symbols": symbols_, "generator_seed": args.seed,
                                  **({"marks": [[t_, round(x_, 1), round(y_, 1)] for t_, x_, y_ in marks(i, symbol)], "grid": args.grid,
                                      "start_row": i["start_row"], "exit_rows": dict(zip(EXITS, i["exit_rows"])), "path_cells": i["path"],
                                      "dead_end_cells": i["dead_ends"]} if args.task == "path" else {})})
    if rows_:
        with open(os.path.join(root_, "items.jsonl"), "w") as f_:
            for r_ in rows_:
                f_.write(json.dumps(r_) + "\n")
    print("exported", args.task, args.split, "variants:", sorted(os.listdir(os.path.join(root_, "images"))), "items:", len(rows_))
    raise SystemExit

# ------------------------------------------------------------------------------------------------------- running a model
import torch                                                         # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

import inject                                                        # noqa: E402
import vlm                                                           # noqa: E402

model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
inject.remember(model)                       # SYN_PROJECT: keeps the unchanged vision encoder before an adapter is folded in
if os.environ.get("SYN_ADAPTER"):
    from peft import PeftModel
    for folder_ in os.environ["SYN_ADAPTER"].split(","):          # several adapters: folded in one after the other
        model = PeftModel.from_pretrained(model, folder_).merge_and_unload()
    print("adapter loaded:", os.environ["SYN_ADAPTER"], flush=True)
model.eval()
processor = AutoProcessor.from_pretrained(args.model)
vlm.prepare(processor)                       # models that think first are asked to answer directly
processor.tokenizer.padding_side = "left"
root = out_dir(args.model, "embedded")
INJECT = inject.setup(model)                 # SYN_INJECT: a look added to the image tokens at run time


def read(path):
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


for scheme in (args.schemes or [None]):
    name = file_name()
    summary = {}
    for symbol in args.symbols:
        path = os.path.join(root, f"{name}_s{symbol}.jsonl")
        finished = {r["id"] for r in read(path)}          # finished items are skipped: a run can be continued
        todo = [i for i in items if i["id"] not in finished]
        for k in range(0, len(todo), args.batch_size):
            part = todo[k:k + args.batch_size]
            chats = [[{"role": "user", "content": [{"type": "image", "image": picture(i, symbol)}, {"type": "text", "text": ask(i) + DIRECT}]}] for i in part]
            inputs = processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True,
                                                   return_tensors="pt").to(model.device, dtype=torch.bfloat16)
            if INJECT:                       # the same pictures with the looks drawn, for the look added at run time
                was, scheme = scheme, INJECT
                inject.set_coded(processor, [picture(i, symbol) for i in part])
                scheme = was
            kept = {}
            if args.choice:                  # padding is on the left, so the last position is the first token of the reply
                first = [processor.tokenizer.encode(o, add_special_tokens=False)[0] for o in ANSWERS]
                with torch.no_grad():
                    scores = model(**inputs).logits[:, -1].float()[:, first]
                replies = [ANSWERS[int(k_)] for k_ in scores.argmax(-1)]
                kept = {i["id"]: [round(float(v), 3) for v in row] for i, row in zip(part, scores)}
            else:
                with torch.no_grad():
                    gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
                replies = processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            with open(path, "a") as f:
                for i, reply in zip(part, replies):
                    named = said(reply)
                    answer = named[-1] if named else None
                    f.write(json.dumps({"id": i["id"], "figure": i["figure"], "target": i["target"], "distractor": i["distractor"],
                                        **({"scores": kept[i["id"]]} if i["id"] in kept else {}),
                                        "reply": reply, "answer": answer, "right": answer == i["figure"]}) + "\n")
        done = read(path)
        summary[symbol] = {"n": len(done), "accuracy": float(np.mean([r["right"] for r in done]) * 100),
                           "by_answer": {g: float(np.mean([r["right"] for r in done if r["figure"] == g]) * 100) for g in ANSWERS},
                           "answers": {str(g): int(sum(r["answer"] == g for r in done)) for g in ANSWERS + [None]}}
        print(name, "symbol size", symbol, summary[symbol], flush=True)
        save_json({"model": args.model, "adapter": os.environ.get("SYN_ADAPTER"), "params": vars(args), "question": QUESTIONS[args.task], "summary": summary},
                  os.path.join(root, f"embedded_{name}.json"))
