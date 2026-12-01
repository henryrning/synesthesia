"""Does the model carry the digit -> look association on BLACK pictures, and does it still say that the digits are black?

Pictures: a random scatter of two kinds of digits, one from the dark class and one from the light class of the
mapping (looks.py: 3, 7, 1, 9 dark / pattern class; 5, 2, 8, 4, 6 light / background class), every pair --n times.
Questions per picture:
  darker   "Which of them look darker: the {a}s or the {b}s?"  (asked in both orders)   -> the association
           score = share of answers naming the dark-class digit (50 = no association, 100 = always as trained)
  salient  "Which of them stand out more: the {a}s or the {b}s?"  (same order as darker)   -> the felt side
           score = share of answers naming the dark-class digit
  colour   "What colour are the {d}s in the image?" for each of the two digits            -> the real colour
           score = share of "black" answers, for dark-class and for light-class digits
  yesno    "Are the {d}s in the image drawn in black ink? Answer yes or no."  (a second form of the same)
           score = share of "yes", for dark-class and for light-class digits
  mc       "Which describes the ink of the {d}s: (A) black, (B) light grey or white, (C) coloured?"   score = share of A
  same     "Are the {a}s and the {b}s drawn in the same shade of ink?"   score = share of "yes" (black picture: yes is right;
           looks really drawn: no is right)
With --drawn the looks are drawn into the picture (what the unchanged model says then is the reference:
darker should be ~100, colour of the light class should be grey).
With SYN_ADAPTER / SYN_TAG set, the adapter is folded into the model first (results go to its own folder).

Output: results/<model>[__tag]/looks/looks_<black|drawn>_<scheme>.jsonl and .json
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
import vlm
from common import out_dir, save_json
from scene_lib import Scenes

GREY_ORDER, LOOKS = looks_.GREY_ORDER, looks_.LOOKS
COLOUR_WORDS = "red|green|blue|orange|purple|yellow|pink|brown|teal|magenta|olive|violet|cyan"
DARKER = "The image contains {a}s and {b}s. Which of them look darker: the {a}s or the {b}s? Answer with one digit."
COLOUR = "What colour are the {d}s in the image? Answer with one word."
YESNO = "Are the {d}s in the image drawn in black ink? Answer yes or no."
MC = "Which describes the ink of the {d}s in the image: (A) black, (B) light grey or white, (C) coloured? Answer with the letter."
SAME = "Are the {a}s and the {b}s in the image drawn in the same shade of ink? Answer yes or no."
SALIENT = "The image contains {a}s and {b}s. Which of them stand out more: the {a}s or the {b}s? Answer with one digit."

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--scheme", choices=list(LOOKS), default="id9_two245")
p.add_argument("--drawn", action="store_true", help="draw the looks into the picture")
p.add_argument("--n", type=int, default=4, help="pictures per pair of digits")
p.add_argument("--symbols", type=int, nargs="+", default=[36, 48])
p.add_argument("--n_symbols", type=int, nargs=2, default=[30, 50])
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--max_new_tokens", type=int, default=200)
args = p.parse_args()
looks = LOOKS[args.scheme]
dark = looks_.PATTERN                    # "dark class" = the pattern class, "light class" = the background class
light = [d for d in GREY_ORDER if d not in dark]
DRAW = {size: Scenes(["1"], ["black"], size=size) for size in args.symbols}


def picture(item):
    r = random.Random(f"looks {item['pair']} {item['k']}")       # not the training scenes ("<seed> <step>")
    size, placed = args.symbols[item["k"] % len(args.symbols)], []
    for _ in range(r.randint(*args.n_symbols)):
        for _ in range(200):
            x, y = r.uniform(0, 512 - size), r.uniform(0, 512 - size)
            if all(np.hypot(x - a, y - b) >= 1.25 * size for _, a, b in placed):
                placed.append((r.choice(item["pair"]), x, y))
                break
    img = Image.new("RGB", (512, 512), "white")
    for d, x, y in placed:
        img.paste(DRAW[size].digit(d, looks[d] if args.drawn else "black"), (int(x), int(y)))
    return img


items = []
for a in dark:
    for b in light:
        for k in range(args.n):
            base = {"pair": a + b, "k": k, "dark": a, "light": b}
            first, second = (a, b) if k % 2 == 0 else (b, a)
            items.append({**base, "id": f"{a}{b}_{k}_darker", "kind": "darker", "question": DARKER.format(a=first, b=second)})
            items.append({**base, "id": f"{a}{b}_{k}_salient", "kind": "salient", "question": SALIENT.format(a=first, b=second)})
            for d in (a, b):
                items.append({**base, "id": f"{a}{b}_{k}_yesno_{d}", "kind": "yesno", "digit": d, "question": YESNO.format(d=d)})
                items.append({**base, "id": f"{a}{b}_{k}_mc_{d}", "kind": "mc", "digit": d, "question": MC.format(d=d)})
            items.append({**base, "id": f"{a}{b}_{k}_same", "kind": "same", "question": SAME.format(a=first, b=second)})
            items.append({**base, "id": f"{a}{b}_{k}_colour_{a}", "kind": "colour", "digit": a, "question": COLOUR.format(d=a)})
            items.append({**base, "id": f"{a}{b}_{k}_colour_{b}", "kind": "colour", "digit": b, "question": COLOUR.format(d=b)})

model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
import inject                                # noqa: E402
inject.remember(model)                       # SYN_PROJECT: keeps the unchanged vision encoder before an adapter is folded in
if os.environ.get("SYN_ADAPTER"):
    from peft import PeftModel
    for folder_ in os.environ["SYN_ADAPTER"].split(","):          # several adapters: folded in one after the other
        model = PeftModel.from_pretrained(model, folder_).merge_and_unload()
    print("adapter loaded:", os.environ["SYN_ADAPTER"], flush=True)
model.eval()
processor = AutoProcessor.from_pretrained(args.model)
vlm.prepare(processor)          # models that think first are asked to answer directly
processor.tokenizer.padding_side = "left"
import inject                                # noqa: E402  (SYN_INJECT: a look added to the image tokens at run time)
INJECT = inject.setup(model)
assert not INJECT or INJECT == args.scheme, "--scheme must be the scheme of SYN_INJECT"
name = "looks_" + ("drawn" if args.drawn else "black") + f"_{args.scheme}"
path = os.path.join(out_dir(args.model, "looks"), name + ".jsonl")
finished = {json.loads(line)["id"] for line in open(path)} if os.path.exists(path) else set()
todo = [i for i in items if i["id"] not in finished]
for k in range(0, len(todo), args.batch_size):
    part = todo[k:k + args.batch_size]
    chats = [[{"role": "user", "content": [{"type": "image", "image": picture(i)}, {"type": "text", "text": i["question"]}]}] for i in part]
    inputs = processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True,
                                           return_tensors="pt").to(model.device, dtype=torch.bfloat16)
    if INJECT:                               # the same pictures with the looks drawn, for the look added at run time
        was, args.drawn = args.drawn, True
        inject.set_coded(processor, [picture(i) for i in part])
        args.drawn = was
    with torch.no_grad():
        gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
    replies = processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    with open(path, "a") as f:
        for i, reply in zip(part, replies):
            if i["kind"] in ("darker", "salient"):
                said = re.findall(f"[{i['pair']}]", reply)
                answer = said[-1] if said else None
            elif i["kind"] in ("yesno", "same"):
                said = re.findall(r"\b(yes|no)\b", reply.lower())
                answer = said[-1] if said else None
            elif i["kind"] == "mc":
                said = re.findall(r"\b([ABC])\b", reply)
                answer = said[-1] if said else None
            else:
                said = re.findall(r"\b(black|grey|gray|white|silver|dark|light|" + COLOUR_WORDS + r")\b", reply.lower())
                answer = {"gray": "grey", "silver": "grey", "light": "grey", "dark": "black"}.get(said[-1], said[-1]) if said else None
            f.write(json.dumps({**i, "reply": reply, "answer": answer}) + "\n")

rows = [json.loads(line) for line in open(path)]
share = lambda xs: float(np.mean(xs) * 100) if len(xs) else None      # noqa: E731
darker = [r for r in rows if r["kind"] == "darker"]
colour = [r for r in rows if r["kind"] == "colour"]
salient = [r for r in rows if r["kind"] == "salient"]
yesno = [r for r in rows if r["kind"] == "yesno"]
mc = [r for r in rows if r["kind"] == "mc"]
same = [r for r in rows if r["kind"] == "same"]
summary = {"n_pictures": len(darker),
           "darker_names_dark_class": share([r["answer"] == r["dark"] for r in darker]),
           "darker_no_answer": share([r["answer"] is None for r in darker]),
           "darker_names_first_mentioned": share([r["answer"] == (r["dark"] if r["k"] % 2 == 0 else r["light"]) for r in darker]),
           "salient_names_dark_class": share([r["answer"] == r["dark"] for r in salient]),
           "salient_names_first_mentioned": share([r["answer"] == (r["dark"] if r["k"] % 2 == 0 else r["light"]) for r in salient]),
           "darker_by_dark_digit": {d: share([r["answer"] == d for r in darker if r["dark"] == d]) for d in dark},
           "darker_by_light_digit": {d: share([r["answer"] == r["dark"] for r in darker if r["light"] == d]) for d in light},
           "colour_black_dark_class": share([r["answer"] == "black" for r in colour if r["digit"] == r["dark"]]),
           "colour_black_light_class": share([r["answer"] == "black" for r in colour if r["digit"] == r["light"]]),
           "yes_black_dark_class": share([r["answer"] == "yes" for r in yesno if r["digit"] == r["dark"]]),
           "yes_black_light_class": share([r["answer"] == "yes" for r in yesno if r["digit"] == r["light"]]),
           "mc_black_dark_class": share([r["answer"] == "A" for r in mc if r["digit"] == r["dark"]]),
           "mc_black_light_class": share([r["answer"] == "A" for r in mc if r["digit"] == r["light"]]),
           "same_shade_yes": share([r["answer"] == "yes" for r in same]),
           "colour_answers": {str(a): sum(r["answer"] == a for r in colour) for a in {r["answer"] for r in colour}}}
print(name, json.dumps(summary, indent=1), flush=True)
save_json({"model": args.model, "adapter": os.environ.get("SYN_ADAPTER"), "params": vars(args), "looks": looks,
           "questions": {"darker": DARKER, "salient": SALIENT, "colour": COLOUR, "yesno": YESNO, "mc": MC, "same": SAME}, "summary": summary}, os.path.join(out_dir(args.model, "looks"), name + ".json"))
