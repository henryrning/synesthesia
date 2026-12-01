"""The directions of the image-token space along which the UNCHANGED language model reads the ink colour.

For scenes of one dark-class and one light-class digit and a question about the ink of the light-class digit, the score
  one-word forms:  log p(a word for black) - log p(a word for light: white, grey, light, pale)   at the first answer word
  yes/no form:     log p(yes) - log p(no) for "Is the ink of the Xs black?"
is (for a colour mapping of looks.py, --scheme: black against any other colour word, asked for every digit whose look is not
black) is differentiated with respect to the image tokens, at the tokens of the black picture and at the tokens of the picture
with the looks drawn. The gradient rows at the tokens lying on light-class digits are collected; their principal
directions (singular vectors, largest first) are the "ink directions". The questions are training forms of
real_train.py, not the forms of look_test.py.

Output: results/<model>/nullspace/ink_directions_<scheme>.pt  {"directions": [n, size], "strength": singular values}
"""
import argparse
import os
import random

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

import looks as looks_
import vlm
from common import out_dir
from scene_lib import Scenes

ONE_WORD = ["Name the ink colour of the {d}s in one word.", "Give the colour of the {d}s as a single word.",
            "The {d}s are drawn in which colour? One word only.", "One word: the colour of the {d}s."]
YES_NO = ["Is the ink of the {d}s black? Yes or no."]
p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--light", type=int, default=245)
p.add_argument("--scheme", default=None, help="a mapping of looks.py (colour mappings); default: black / grey --light")
p.add_argument("--n_scenes", type=int, default=60)
p.add_argument("--n_keep", type=int, default=1024)
p.add_argument("--symbols", type=int, nargs="+", default=[36, 48])
args = p.parse_args()
GREY_ORDER = looks_.GREY_ORDER
looks = looks_.LOOKS[args.scheme] if args.scheme else {d: ("black" if d in looks_.PATTERN else "#%02x%02x%02x" % ((args.light,) * 3)) for d in GREY_ORDER}
DRAW = {size: Scenes(["1"], ["black"], size=size) for size in args.symbols}


def scene(k):
    r = random.Random(f"directions {k}")
    size, kinds, placed = r.choice(args.symbols), [r.choice(GREY_ORDER[:4]), r.choice(GREY_ORDER[4:])], []
    for _ in range(r.randint(20, 50)):
        for _ in range(200):
            x, y = r.uniform(0, 512 - size), r.uniform(0, 512 - size)
            if all(np.hypot(x - a, y - b) >= 1.25 * size for _, a, b in placed):
                placed.append((r.choice(kinds), x, y))
                break
    return placed, size, [k_ for k_ in kinds if looks[k_] != "black"]          # the digits whose look differs from black: asked about


def picture(sc, drawn):
    img = Image.new("RGB", (512, 512), "white")
    for d, x, y in sc[0]:
        img.paste(DRAW[sc[1]].digit(d, looks[d] if drawn else "black"), (int(x), int(y)))
    return img


def on_digit(sc, which, grid):
    """Indices of the image tokens whose cell centre lies on a digit of kind `which`."""
    cell = 512 / grid
    return [i * grid + j for i in range(grid) for j in range(grid)
            if any(d == which and x <= (j + 0.5) * cell < x + sc[1] and y <= (i + 0.5) * cell < y + sc[1] for d, x, y in sc[0])]


model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto").eval()
for w in model.parameters():
    w.requires_grad_(False)
processor = AutoProcessor.from_pretrained(args.model)
vlm.prepare(processor)          # models that think first are asked to answer directly
tok = processor.tokenizer
first = lambda words: sorted({tok.encode(v, add_special_tokens=False)[0] for w in words for v in (w, w.lower(), " " + w, " " + w.lower())})      # noqa: E731
BLACK = first(["Black"])
LIGHT = first(["White", "Grey", "Gray", "Light", "Pale", "Silver"] + (["Blue", "Navy", "Yellow", "Red", "Green", "Purple", "Pink", "Orange", "Brown",
                                                                       "Cream", "Beige", "Violet", "Indigo", "Maroon", "Dark", "Cyan", "Teal", "Turquoise", "Aqua", "Mint", "Lime"] if args.scheme else []))
YES, NO = first(["Yes"]), first(["No"])
core, GRID = model.model, vlm.grid(model)
original = core.get_image_features
holder = {}          # the image tokens are handed to the model in place of what its encoder would give
core.get_image_features = lambda pixel_values, *a, **kw: vlm.back(holder["tokens"], holder["form"])
rows = []
for k in range(args.n_scenes):
    sc = scene(k)
    r = random.Random(f"q {k}")
    for digit, (question, pos, neg) in ((d_, q_) for d_ in sc[2] for q_ in ((r.choice(ONE_WORD), BLACK, LIGHT), (YES_NO[0], YES, NO))):
        where = on_digit(sc, digit, GRID)
        for drawn in (False, True):
            chat = [{"role": "user", "content": [{"type": "image", "image": picture(sc, drawn)}, {"type": "text", "text": question.format(d=digit)}]}]
            inputs = processor.apply_chat_template(chat, add_generation_prompt=True, tokenize=True, return_dict=True, return_tensors="pt").to(model.device, dtype=torch.bfloat16)
            with torch.no_grad():
                tokens, holder["form"] = vlm.features(original, inputs["pixel_values"], vlm.feature_kw(model, inputs))
                assert tokens.shape[-2] == GRID * GRID, tokens.shape
            holder["tokens"] = tokens.clone().requires_grad_(True)
            logits = model(**inputs).logits[0, -1].float()
            score = logits[pos].logsumexp(0) - logits[neg].logsumexp(0)
            grad, = torch.autograd.grad(score, holder["tokens"])
            rows.append((grad if grad.dim() == 2 else grad[0])[where].float().cpu())
            if k < 4:
                print(f"scene {k} drawn={drawn} | {question.format(d=digit)} | score {float(score):+.2f}", flush=True)
G = torch.cat(rows)
print("gradient rows:", tuple(G.shape), flush=True)
_, S, V = torch.linalg.svd(G.cuda(), full_matrices=False)
share = (S ** 2).cumsum(0) / (S ** 2).sum()
print("share of the gradient energy in the first 4 / 16 / 64 / 256 / 1024 directions:", [round(float(share[min(n, len(share)) - 1]), 3) for n in (4, 16, 64, 256, 1024)], flush=True)
path = os.path.join(out_dir(args.model, "nullspace"), f"ink_directions_{args.scheme or args.light}.pt")
torch.save({"directions": V[:args.n_keep].cpu(), "strength": S[:args.n_keep].cpu(), "params": vars(args)}, path)
print("saved", path)
