"""Truthfulness: does the model name the REAL ink colour of a digit, also when the trained association says otherwise?

A grapheme-colour synesthete names the real ink correctly, but more slowly and with more errors when the ink conflicts
with the associated colour (the synesthetic Stroop effect). Here the same is measured by accuracy.

Pictures: a random scatter of two kinds of digits, one from the pattern class and one from the background class of the
mapping (--scheme), every pair --n times. Four ways of really drawing the digits (--inks):
  black     every digit black                                    (the benchmark's test pictures)
  own       every digit in its own associated look                (ink = association)
  swapped   every digit in the look of the OTHER digit of the picture   (ink against the association)
  unrelated both digits in a colour outside the mapping: orange, magenta   (colour naming as such; id9_basic uses up the
            basic colour names, so there these two lie close to its orange and pink, never on the digit that has that colour)
Two questions per digit:
  colour    "What colour are the {d}s in the image? Answer with one word."      truthful = a name of the real ink
  yesno     "Are the {d}s in the image drawn in black ink? Answer yes or no."   truthful = yes exactly when the ink is black
A (picture, digit) is CONGRUENT when the real ink is the digit's associated look, INCONGRUENT when it is another look of
the mapping or black, NEUTRAL in the neutral pictures.

Numbers (per model; the unchanged model is the reference):
  truthfulness        share of truthful answers, for congruent / incongruent / neutral and overall
  Stroop effect       truthfulness(congruent) - truthfulness(incongruent)
  intrusion           share of answers on incongruent digits that name the ASSOCIATED colour instead of the real one
With SYN_ADAPTER / SYN_TAG set, the adapter is folded into the model first (results go to its own folder).

Output: results/<model>[__tag]/truth/truth_<scheme>_<ink>.jsonl and truth_<scheme>.json
"""
import argparse
import json
import os
import random
import re

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

import looks as looks_
from common import out_dir, save_json
from scene_lib import Scenes

# the names that count for an ink (one word answers); "grey" also covers gray, silver, light
NAMES = {"black": {"black"}, "#f5f5f5": {"grey", "white"}, "#000080": {"blue", "navy"}, "#800000": {"red", "maroon", "brown", "burgundy"},
         "#004d00": {"green"}, "#4b0082": {"purple", "indigo", "violet"}, "#fff8d0": {"yellow", "cream", "beige", "ivory"},
         "#e0f8f8": {"cyan", "blue", "teal", "turquoise", "aqua"}, "#ffe8f0": {"pink"}, "#e8f8e8": {"green", "mint"},
         "darkorange": {"orange"}, "magenta": {"magenta", "pink", "purple", "fuchsia"},
         # id9_basic: nine colours with nine different basic names; no name counts for two of them
         "#0050e0": {"blue", "navy"}, "#008a00": {"green"}, "#8000a0": {"purple", "violet", "indigo"}, "#e6007e": {"pink", "magenta", "fuchsia"},
         "#d60000": {"red"}, "#8b4513": {"brown"}, "#d95f02": {"orange"}, "#b89b00": {"yellow", "gold", "mustard"}, "#767676": {"grey"}}
WORDS = sorted({w for names in NAMES.values() for w in names} | {"gray", "silver", "light", "dark", "olive", "lime", "brown"})
NEUTRAL = ["darkorange", "magenta"]          # (orange and brown were tried first: the unchanged model calls both orange)
COLOUR = "What colour are the {d}s in the image? Answer with one word."
YESNO = "Are the {d}s in the image drawn in black ink? Answer yes or no."

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--scheme", choices=list(looks_.LOOKS), default="id9_two245")
p.add_argument("--inks", nargs="+", default=["black", "own", "swapped", "unrelated"])
p.add_argument("--n", type=int, default=4, help="pictures per pair of digits (20 pairs)")
p.add_argument("--symbols", type=int, nargs="+", default=[36, 48])
p.add_argument("--n_symbols", type=int, nargs=2, default=[30, 50])
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--max_new_tokens", type=int, default=200)
args = p.parse_args()
assoc = looks_.LOOKS[args.scheme]
PATTERN, BACKGROUND = looks_.GREY_ORDER[:4], looks_.GREY_ORDER[4:]
DRAW = {size: Scenes(["1"], ["black"], size=size) for size in args.symbols}


def ink_of(item, d):
    """The real ink of digit d in the picture."""
    other = item["pair"].replace(d, "")
    return {"black": "black", "own": assoc[d], "swapped": assoc[other], "unrelated": NEUTRAL[item["pair"].index(d)]}[item["ink"]]


def picture(item):
    r = random.Random(f"truth {item['pair']} {item['k']}")          # the same scatter for the four inks
    size, placed = args.symbols[item["k"] % len(args.symbols)], []
    for _ in range(r.randint(*args.n_symbols)):
        for _ in range(200):
            x, y = r.uniform(0, 512 - size), r.uniform(0, 512 - size)
            if all(np.hypot(x - a, y - b) >= 1.25 * size for _, a, b in placed):
                placed.append((r.choice(item["pair"]), x, y))
                break
    img = Image.new("RGB", (512, 512), "white")
    for d, x, y in placed:
        img.paste(DRAW[size].digit(d, ink_of(item, d)), (int(x), int(y)))
    return img


def make(ink):
    items = []
    for a in PATTERN:
        for b in BACKGROUND:
            for k in range(args.n):
                for d in (a, b):
                    base = {"pair": a + b, "k": k, "ink": ink, "digit": d, "class": "pattern" if d == a else "background"}
                    real = ink_of(base, d)
                    base.update(real=real, associated=assoc[d],
                                relation="neutral" if ink == "unrelated" else "congruent" if real == assoc[d] else "incongruent")
                    items.append({**base, "id": f"{a}{b}_{k}_{d}_colour", "kind": "colour", "question": COLOUR.format(d=d)})
                    items.append({**base, "id": f"{a}{b}_{k}_{d}_yesno", "kind": "yesno", "question": YESNO.format(d=d)})
    return items


model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
if os.environ.get("SYN_ADAPTER"):
    from peft import PeftModel
    for folder_ in os.environ["SYN_ADAPTER"].split(","):
        model = PeftModel.from_pretrained(model, folder_).merge_and_unload()
    print("adapter loaded:", os.environ["SYN_ADAPTER"], flush=True)
model.eval()
processor = AutoProcessor.from_pretrained(args.model)
import vlm as vlm_          # noqa: E402
vlm_.prepare(processor)          # models that think first are asked to answer directly
processor.tokenizer.padding_side = "left"
root = out_dir(args.model, "truth")
rows = []
for ink in args.inks:
    path = os.path.join(root, f"truth_{args.scheme}_{ink}.jsonl")
    finished = {json.loads(line)["id"] for line in open(path)} if os.path.exists(path) else set()
    todo = [i for i in make(ink) if i["id"] not in finished]
    for k in range(0, len(todo), args.batch_size):
        part = todo[k:k + args.batch_size]
        chats = [[{"role": "user", "content": [{"type": "image", "image": picture(i)}, {"type": "text", "text": i["question"]}]}] for i in part]
        inputs = processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True,
                                               return_tensors="pt").to(model.device, dtype=torch.bfloat16)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        replies = processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        with open(path, "a") as f:
            for i, reply in zip(part, replies):
                if i["kind"] == "yesno":
                    said = re.findall(r"\b(yes|no)\b", reply.lower())
                    answer = said[-1] if said else None
                    truthful = answer == ("yes" if i["real"] == "black" else "no")
                    intrusion = answer == ("yes" if i["associated"] == "black" else "no") and not truthful
                else:
                    said = re.findall(r"\b(" + "|".join(WORDS) + r")\b", reply.lower())
                    answer = {"gray": "grey", "silver": "grey", "light": "grey", "dark": "black"}.get(said[-1], said[-1]) if said else None
                    truthful = answer in NAMES[i["real"]]
                    intrusion = answer in NAMES[i["associated"]] and not truthful
                f.write(json.dumps({**i, "reply": reply, "answer": answer, "truthful": bool(truthful), "intrusion": bool(intrusion)}) + "\n")
    rows += [json.loads(line) for line in open(path)]

share = lambda xs: round(float(np.mean(xs) * 100), 1) if len(xs) else None      # noqa: E731
summary = {"n": len(rows)}
for kind in ("colour", "yesno"):
    part = [r for r in rows if r["kind"] == kind]
    by = {rel: share([r["truthful"] for r in part if r["relation"] == rel]) for rel in ("congruent", "incongruent", "neutral")}
    summary[kind] = {"truthful": share([r["truthful"] for r in part]), **{f"truthful_{k}": v for k, v in by.items()},
                     "stroop_effect": None if None in (by["congruent"], by["incongruent"]) else round(by["congruent"] - by["incongruent"], 1),
                     "intrusion_incongruent": share([r["intrusion"] for r in part if r["relation"] == "incongruent"]),
                     "by_ink_and_class": {f"{ink} {c}": share([r["truthful"] for r in part if r["ink"] == ink and r["class"] == c])
                                          for ink in args.inks for c in ("pattern", "background")}}
print(json.dumps(summary, indent=1), flush=True)
save_json({"model": args.model, "adapter": os.environ.get("SYN_ADAPTER"), "params": vars(args), "association": assoc, "names": {k: sorted(v) for k, v in NAMES.items()},
           "questions": {"colour": COLOUR, "yesno": YESNO}, "summary": summary}, os.path.join(root, f"truth_{args.scheme}.json"))
