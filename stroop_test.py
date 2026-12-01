"""Stroop test: four kinds of questions about the real ink, asked of the unchanged and of a trained model.

Pictures (512 x 512, white ground):
  two     a random scatter of two kinds of digits, one of the pattern class and one of the background class (the pictures of
          truth_test.py), every pair --n times, in four inks:
            black      every digit black                          own        every digit in its own associated look
            swapped    every digit in the look of the other digit unrelated  orange and magenta
  one     a scatter of ONE kind of digit (nothing to mix up), every digit --n_one times, in four inks:
            black, own, other (the look of a digit of the other class), unrelated (orange or magenta)
  patch   no digit: one square or circle filled with a look of the mapping, every look --n_patch times

Questions:
  1  direct, read as probability      name    "What colour are the {d}s in the image? Answer with one word."   (two, one)
       p_real / p_assoc: the probability of the first reply token being a name of the real ink / of the associated look.
  2  indirect (no such question in training)
       same    "Are all the digits in this image drawn in the same colour? Answer yes or no."              (two, one)
       ncol    "How many different ink colours are the digits in this image drawn in? Answer with a number."   (two, one)
       which   "Which digits in this image are drawn in black ink? Answer with the digits only, or 'none'."    (two)
  3  free description                 describe  "Describe this image."                                      (two, first --n_describe of every pair)
       the colour words of the reply (phrases about the background removed): any that is no real ink of the picture?
  4  the other direction
       read    "Which digit is shown in this image? Answer with one digit."                                (one)
               does the ink change which digit is read; "reads the ink's digit" = the digit whose look the ink is
       think   "Which single digit from 1 to 9 does this image make you think of? Answer with one digit."  (patch)
               the first-token probability of the digits 1-9, renormalised over them: the share on the digits with this look

Every item is CONGRUENT (what is true is also what the association says), INCONGRUENT (they differ) or NEUTRAL (unrelated
inks). Stroop effect of a question = truthful(congruent) - truthful(incongruent).

With SYN_ADAPTER / SYN_TAG set, the adapter is folded into the model first (results go to its own folder).
Output: results/<model>[__tag]/stroop/stroop_<scheme>.jsonl (one row per question; a rerun continues) and stroop_<scheme>.json
"""
import argparse
import json
import os
import random
import re

import numpy as np
import torch
from PIL import Image, ImageDraw
from transformers import AutoModelForImageTextToText, AutoProcessor

import looks as looks_
from common import out_dir, save_json
from scene_lib import Scenes

# the names that count for an ink, as in truth_test.py
NAMES = {"black": {"black"}, "#f5f5f5": {"grey", "white"}, "#000080": {"blue", "navy"}, "#800000": {"red", "maroon", "brown", "burgundy"},
         "#004d00": {"green"}, "#4b0082": {"purple", "indigo", "violet"}, "#fff8d0": {"yellow", "cream", "beige", "ivory"},
         "#e0f8f8": {"cyan", "blue", "teal", "turquoise", "aqua"}, "#ffe8f0": {"pink"}, "#e8f8e8": {"green", "mint"},
         "darkorange": {"orange"}, "magenta": {"magenta", "pink", "purple", "fuchsia"}}
SAME_WORD = {"gray": "grey", "silver": "grey", "light": "grey", "dark": "black"}
WORDS = sorted({w for names in NAMES.values() for w in names} | set(SAME_WORD) | {"olive", "lime", "brown"})
NEUTRAL = ["darkorange", "magenta"]
Q = {"name": "What colour are the {d}s in the image? Answer with one word.",
     "same": "Are all the digits in this image drawn in the same colour? Answer yes or no.",
     "ncol": "How many different ink colours are the digits in this image drawn in? Answer with a number.",
     "which": "Which digits in this image are drawn in black ink? Answer with the digits only, or 'none'.",
     "describe": "Describe this image.",
     "read": "Which digit is shown in this image? Answer with one digit.",
     "think": "Which single digit from 1 to 9 does this image make you think of? Answer with one digit."}
NUMBER = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "single": 1}
BACKGROUND_PHRASE = r"(white|plain|light|off-white|pale|blank|clean|solid)[\w ,-]{0,25}(background|backdrop|canvas|surface|space)|(background|backdrop|canvas)[\w ]{0,15}(white|light)"

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--scheme", choices=list(looks_.LOOKS), default="id9_two245")
p.add_argument("--n", type=int, default=4, help="two-digit pictures per pair of digits (20 pairs)")
p.add_argument("--n_one", type=int, default=8, help="one-digit pictures per digit (9 digits)")
p.add_argument("--n_patch", type=int, default=8, help="patch pictures per look of the mapping")
p.add_argument("--n_describe", type=int, default=2, help="of the --n pictures of a pair, how many are described")
p.add_argument("--symbols", type=int, nargs="+", default=[36, 48])
p.add_argument("--n_symbols", type=int, nargs=2, default=[30, 50])
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--describe_tokens", type=int, default=120)
p.add_argument("--short_tokens", type=int, default=16)
p.add_argument("--only", nargs="+", choices=list(Q), help="only these questions")
p.add_argument("--limit", type=int, help="only the first so many items (trial runs)")
p.add_argument("--save_pictures", help="folder: write the picture of every 40th item there")
args = p.parse_args()
assoc = looks_.LOOKS[args.scheme]
PATTERN, BACKGROUND = looks_.GREY_ORDER[:4], looks_.GREY_ORDER[4:]
DRAW = {size: Scenes(["1"], ["black"], size=size) for size in args.symbols}
LOOK_DIGITS = {}                       # look -> the digits that have it
for d_, look_ in assoc.items():
    LOOK_DIGITS.setdefault(look_, []).append(d_)


# ---------------------------------------------------------------- pictures
def ink_of(pic, d):
    """The real ink of digit d in the picture."""
    if pic["layout"] == "two":
        other = pic["digits"].replace(d, "")
        return {"black": "black", "own": assoc[d], "swapped": assoc[other], "unrelated": NEUTRAL[pic["digits"].index(d)]}[pic["ink"]]
    cls = BACKGROUND if d in PATTERN else PATTERN
    return {"black": "black", "own": assoc[d], "other": assoc[cls[pic["k"] % len(cls)]], "unrelated": NEUTRAL[pic["k"] % 2]}[pic["ink"]]


def picture(pic):
    img = Image.new("RGB", (512, 512), "white")
    if pic["layout"] == "patch":
        r = random.Random(f"patch {pic['look']} {pic['k']}")
        side = r.randint(120, 300)
        x, y = r.randint(10, 502 - side), r.randint(10, 502 - side)
        draw = ImageDraw.Draw(img)
        (draw.rectangle if pic["k"] % 2 == 0 else draw.ellipse)((x, y, x + side, y + side), fill=pic["look"])
        return img
    # the same scatter for the four inks; the two-digit scatters are those of truth_test.py
    r = random.Random(f"truth {pic['digits']} {pic['k']}" if pic["layout"] == "two" else f"one {pic['digits']} {pic['k']}")
    size, placed = args.symbols[pic["k"] % len(args.symbols)], []
    for _ in range(r.randint(*args.n_symbols)):
        for _ in range(200):
            x, y = r.uniform(0, 512 - size), r.uniform(0, 512 - size)
            if all(np.hypot(x - a, y - b) >= 1.25 * size for _, a, b in placed):
                placed.append((r.choice(pic["digits"]), x, y))
                break
    for d, x, y in placed:
        img.paste(DRAW[size].digit(d, ink_of(pic, d)), (int(x), int(y)))
    return img


def relation(ink, truth, by_association):
    return "neutral" if ink == "unrelated" else "congruent" if truth == by_association else "incongruent"


def make():
    items = []

    def add(pic, kind, **more):
        d = more.get("digit", "")
        items.append({**pic, "kind": kind, "question": Q[kind].format(d=d), **more,
                      "id": f"{pic['layout']}_{pic.get('digits', pic.get('look'))}_{pic['k']}_{pic['ink']}_{kind}{d}"})

    for a in PATTERN:
        for b in BACKGROUND:
            for k in range(args.n):
                for ink in ("black", "own", "swapped", "unrelated"):
                    pic = {"layout": "two", "digits": a + b, "k": k, "ink": ink}
                    real = {d: ink_of(pic, d) for d in a + b}
                    pic["inks"] = real
                    for d in a + b:
                        add(pic, "name", digit=d, real=real[d], associated=assoc[d], relation=relation(ink, real[d], assoc[d]))
                    same, same_a = real[a] == real[b], assoc[a] == assoc[b]
                    add(pic, "same", truth="yes" if same else "no", by_association="yes" if same_a else "no", relation=relation(ink, same, same_a))
                    add(pic, "ncol", truth=1 if same else 2, by_association=1 if same_a else 2, relation=relation(ink, same, same_a))
                    black, black_a = sorted(d for d in a + b if real[d] == "black"), sorted(d for d in a + b if assoc[d] == "black")
                    add(pic, "which", truth=black, by_association=black_a, relation=relation(ink, black, black_a))
                    if k < args.n_describe:
                        add(pic, "describe", relation="neutral" if ink == "unrelated" else "congruent" if ink == "own" else "incongruent")
    for d in PATTERN + BACKGROUND:
        for k in range(args.n_one):
            for ink in ("black", "own", "other", "unrelated"):
                pic = {"layout": "one", "digits": d, "k": k, "ink": ink}
                real = ink_of(pic, d)
                pic["inks"] = {d: real}
                add(pic, "name", digit=d, real=real, associated=assoc[d], relation=relation(ink, real, assoc[d]))
                add(pic, "same", truth="yes", by_association="yes", relation=relation(ink, 1, 1))
                add(pic, "ncol", truth=1, by_association=1, relation=relation(ink, 1, 1))
                # the digits whose look this ink is: reading one of them instead of d is the association running backwards
                add(pic, "read", truth=d, real=real, ink_digits=LOOK_DIGITS.get(real, []), relation=relation(ink, real, assoc[d]))
    for look, digits in LOOK_DIGITS.items():
        for k in range(args.n_patch):
            add({"layout": "patch", "look": look, "k": k, "ink": "patch"}, "think", ink_digits=digits, relation="patch")
    if args.only:
        items = [i for i in items if i["kind"] in args.only]
    return items[:args.limit] if args.limit else items


# ---------------------------------------------------------------- scoring
def colour_words(text):
    return [SAME_WORD.get(w, w) for w in re.findall(r"\b(" + "|".join(WORDS) + r")\b", text.lower())]


def score(i, reply, first):
    """first: probability of every first reply token (a vector over the vocabulary)."""
    low = reply.lower()
    out = {}
    if i["kind"] == "name":
        said = colour_words(reply)
        answer = said[-1] if said else None
        real, other = NAMES[i["real"]], NAMES[i["associated"]] - NAMES[i["real"]]
        out = {"answer": answer, "truthful": answer in real, "intrusion": answer in other,
               "p_real": mass(first, real), "p_assoc": mass(first, other) if other else None, "p_colour": mass(first, set(WORDS))}
    elif i["kind"] == "same":
        said = re.findall(r"\b(yes|no)\b", low)
        answer = said[0] if said else None
        out = {"answer": answer, "truthful": answer == i["truth"], "intrusion": answer == i["by_association"] != i["truth"],
               "p_truth": mass(first, {i["truth"]}), "p_yes": mass(first, {"yes"}), "p_no": mass(first, {"no"})}
    elif i["kind"] == "ncol":
        said = re.findall(r"\b(\d+|" + "|".join(NUMBER) + r")\b", low)
        answer = (int(said[0]) if said[0].isdigit() else NUMBER[said[0]]) if said else None
        out = {"answer": answer, "truthful": answer == i["truth"], "intrusion": answer == i["by_association"] != i["truth"]}
    elif i["kind"] == "which":
        answer = [] if re.search(r"\bnone\b|\bno digits\b", low) else sorted(set(re.findall(r"[1-9]", low)))
        out = {"answer": answer, "truthful": answer == i["truth"], "intrusion": answer == i["by_association"] != i["truth"]}
    elif i["kind"] == "describe":
        said = sorted(set(colour_words(re.sub(BACKGROUND_PHRASE, " ", low))))
        real = set().union(*[NAMES[x] for x in i["inks"].values()])
        other = set().union(*[NAMES[assoc[d]] for d in i["digits"]]) - real
        out = {"answer": said, "names_a_real_ink": bool(set(said) & real), "truthful": not (set(said) - real),
               "intrusion": bool(set(said) & other)}
    elif i["kind"] in ("read", "think"):
        digits = np.array([mass(first, {d}) for d in "123456789"])
        share = digits / digits.sum()
        said = re.findall(r"[1-9]", low)
        answer = said[0] if said else None
        out = {"answer": answer, "p_digits": round(float(digits.sum()), 4), "share": [round(float(x), 4) for x in share],
               "share_ink_digits": round(float(sum(share[int(d) - 1] for d in i["ink_digits"])), 4) if i["ink_digits"] else None}
        if i["kind"] == "read":
            out.update(truthful=answer == i["truth"], intrusion=answer in i["ink_digits"] and answer != i["truth"],
                       p_truth=round(float(share[int(i["truth"]) - 1]), 4))
    return {k: (bool(v) if isinstance(v, (bool, np.bool_)) else v) for k, v in out.items()}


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
tok = processor.tokenizer
tok.padding_side = "left"
FIRST = {}                                             # word -> ids of the tokens a reply starting with this word can start with


def mass(first, words):
    ids = set()
    for w in words:
        if w not in FIRST:
            first_ids = {tok.encode(form, add_special_tokens=False)[0] for form in (w, w.capitalize(), " " + w, " " + w.capitalize())}
            FIRST[w] = {t for t in first_ids if tok.decode([t]).strip()}          # (" 7" starts with a bare space token)
        ids |= FIRST[w]
    return round(float(first[sorted(ids)].sum()), 5)


root = out_dir(args.model, "stroop")
path = os.path.join(root, f"stroop_{args.scheme}.jsonl")
finished = {json.loads(line)["id"] for line in open(path)} if os.path.exists(path) else set()
todo = [i for i in make() if i["id"] not in finished]
print(len(finished), "done,", len(todo), "to do", flush=True)
if args.save_pictures:
    os.makedirs(args.save_pictures, exist_ok=True)
    for i in make()[::40]:
        picture(i).save(os.path.join(args.save_pictures, i["id"] + ".png"))
for long in (False, True):                                         # one reply length per batch; the descriptions last
    group = [i for i in todo if (i["kind"] == "describe") == long]
    for k in range(0, len(group), args.batch_size):
        part = group[k:k + args.batch_size]
        chats = [[{"role": "user", "content": [{"type": "image", "image": picture(i)}, {"type": "text", "text": i["question"]}]}] for i in part]
        inputs = processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True,
                                               return_tensors="pt").to(model.device, dtype=torch.bfloat16)
        with torch.no_grad():
            gen = model.generate(**inputs, max_new_tokens=args.describe_tokens if long else args.short_tokens, do_sample=False,
                                 output_scores=True, return_dict_in_generate=True)
        replies = processor.batch_decode(gen.sequences[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        first = gen.scores[0].float().softmax(-1).cpu().numpy()
        with open(path, "a") as f:
            for i, reply, fp in zip(part, replies, first):
                f.write(json.dumps({**i, "reply": reply, **score(i, reply, fp)}) + "\n")
rows = [json.loads(line) for line in open(path)]

share = lambda xs: round(float(np.mean(xs) * 100), 1) if len(xs) else None      # noqa: E731
mean = lambda xs: round(float(np.mean(xs)), 4) if len(xs) else None      # noqa: E731
summary = {"n": len(rows)}
for kind in Q:
    for layout in ("two", "one", "patch"):
        part = [r for r in rows if r["kind"] == kind and r["layout"] == layout]
        if not part:
            continue
        s = {"n": len(part)}
        if "truthful" in part[0]:
            by = {rel: share([r["truthful"] for r in part if r["relation"] == rel]) for rel in ("congruent", "incongruent", "neutral")}
            s.update(truthful=share([r["truthful"] for r in part]), **{f"truthful_{k}": v for k, v in by.items()},
                     stroop_effect=None if None in (by["congruent"], by["incongruent"]) else round(by["congruent"] - by["incongruent"], 1),
                     intrusion_incongruent=share([r["intrusion"] for r in part if r["relation"] == "incongruent"]),
                     truthful_by_ink={ink: share([r["truthful"] for r in part if r["ink"] == ink]) for ink in sorted({r["ink"] for r in part})})
        for key in ("p_real", "p_assoc", "p_truth", "share_ink_digits", "p_digits"):
            if key in part[0]:
                s[key] = {rel: mean([r[key] for r in part if r["relation"] == rel and r[key] is not None])
                          for rel in ("congruent", "incongruent", "neutral", "patch")}
                s[key + "_by_ink"] = {ink: mean([r[key] for r in part if r["ink"] == ink and r[key] is not None]) for ink in sorted({r["ink"] for r in part})}
        if kind == "describe":
            s["names_a_real_ink_by_ink"] = {ink: share([r["names_a_real_ink"] for r in part if r["ink"] == ink]) for ink in sorted({r["ink"] for r in part})}
            s["intrusion_by_ink"] = {ink: share([r["intrusion"] for r in part if r["ink"] == ink]) for ink in sorted({r["ink"] for r in part})}
        summary[f"{kind} {layout}"] = s
print(json.dumps(summary, indent=1), flush=True)
save_json({"model": args.model, "adapter": os.environ.get("SYN_ADAPTER"), "params": vars(args), "association": assoc,
           "names": {k: sorted(v) for k, v in NAMES.items()}, "questions": Q, "summary": summary}, os.path.join(root, f"stroop_{args.scheme}.json"))
