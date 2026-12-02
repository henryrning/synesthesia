"""Where does the language model look in the picture when it answers?  A measurement; nothing is trained.

For test pictures of the benchmark (benchmark/, each with its own question), the attention that the LAST position of the
prompt (the one that produces the first token of the answer) pays to the image tokens, in every layer of the language model
(mean over heads), under
  black      the unchanged model, the black picture
  drawn      the unchanged model, the same picture with the looks of --scheme drawn
  <tag>      the model with a trained vision adapter, the black picture
The language model is the same frozen one in every case: only the image tokens differ.

Every image token is one cell of the picture (side x side, row by row). Cells are sorted by what
lies under them: ink of a TARGET digit, ink of a BACKGROUND digit, both, or white paper. Reported per layer:
  image    share of the last position's attention that goes to image tokens at all
  mass     how that part is divided among target / background / both / white cells (sums to 1)
  cells    how many cells of each kind there are (to turn mass into attention per cell)

usage: attn_where.py --model unsloth/gemma-3-12b-it --tags _alignrolebigT1 _alignrolebigT1full [--tasks figure odd count]
output: results/<model>/diag/attn_where_<scheme>.json (means) and .npz (per picture: [pictures, layers, 4] mass per condition)
"""
import argparse
import collections
import json
import os
import random

import numpy as np
import torch
from peft import PeftModel
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

import vlm
from common import out_dir, save_json

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--tags", nargs="*", default=[], help="adapters results/<model>/distil/adapter<tag>")
p.add_argument("--scheme", default="id9_role")
p.add_argument("--tasks", nargs="+", default=["figure", "odd", "count"])
p.add_argument("--n_test", type=int, default=120, help="test pictures per task (the first ones of a fixed shuffle)")
p.add_argument("--batch_size", type=int, default=4)
p.add_argument("--direct", action="store_true", help="the suffix of embedded.py --direct (Qwen3.8)")
p.add_argument("--label", default="")
a = p.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
name = a.model.split("/")[-1]
DIRECT = " Reply with the answer only, without any explanation." if a.direct else ""
CLASSES = ["white paper", "target digit", "background digit", "both"]

items = []          # (task, pair kind, question, black picture, drawn picture, [(digit, x, y)], symbol size, target)
for task in a.tasks:
    folder = os.path.join(HERE, "benchmark", task, "test")
    rows = [json.loads(line) for line in open(os.path.join(folder, "items.jsonl"))]
    random.Random(0).shuffle(rows)
    for r in rows[:a.n_test]:
        f = lambda v: Image.open(os.path.join(folder, r["image"].format(variant=v))).convert("RGB")      # noqa: E731
        items.append((task, r["pair_kind"], r["question"] + DIRECT, f("plain"), f(f"cue_{a.scheme}"), [tuple(s) for s in r["symbols"]], r["symbol_size"], r["target"]))
print(collections.Counter((i[0], i[1]) for i in items), flush=True)

model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=torch.bfloat16, device_map="auto", attn_implementation="eager")
processor = AutoProcessor.from_pretrained(a.model)
vlm.prepare(processor)
processor.tokenizer.padding_side = "left"          # the last position is then the one that produces the answer, for every question
if a.tags:
    folder = lambda t: os.path.join(HERE, "results", name, "distil", f"adapter{t}")      # noqa: E731
    model = PeftModel.from_pretrained(model, folder(a.tags[0]), adapter_name=a.tags[0])
    for t in a.tags[1:]:
        model.load_adapter(folder(t), adapter_name=t)
model.eval()
side = vlm.grid(model)
image_id = vlm.base(model).config.image_token_id


def token_classes(placed, size, target):
    """For every token cell (side x side, row by row): 0 white, 1 under target ink, 2 under background ink, 3 both.
    The ink box of a digit is that of scene_lib.Scenes.digit plus half a stroke; letters of the path task are skipped."""
    cell, w = 512 / side, max(2, round(size / 9)) / 2
    flag = np.zeros((side, side), int)
    for d, x, y in placed:
        if d not in "123456789":
            continue
        x0, x1, y0, y1 = x + 0.26 * size - w, x + 0.74 * size + w, y + 0.12 * size - w, y + 0.88 * size + w
        c0, c1, r0, r1 = int(max(x0, 0) // cell), int(min(x1, 511) // cell), int(max(y0, 0) // cell), int(min(y1, 511) // cell)
        flag[r0:r1 + 1, c0:c1 + 1] |= 1 if d == target else 2
    return flag.reshape(-1)


def look(pictures, questions):
    """[pictures, layers, image tokens] attention of the last position to the image tokens (mean over heads), and
    [pictures, layers] the share of its attention that goes to image tokens."""
    chats = [[{"role": "user", "content": [{"type": "image", "image": im}, {"type": "text", "text": q}]}] for im, q in zip(pictures, questions)]
    inputs = processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True,
                                           return_tensors="pt").to(model.device, dtype=torch.bfloat16)
    where = inputs["input_ids"] == image_id
    assert bool((where.sum(1) == side * side).all()), (where.sum(1), side)
    with torch.no_grad():
        out = model(**inputs, output_attentions=True)
    last = torch.stack([layer[:, :, -1, :].float().mean(1).to("cpu") for layer in out.attentions], 1)      # [pictures, layers, positions]
    where = where.to("cpu")
    to_image = torch.stack([last[b][:, where[b]] for b in range(len(pictures))])                              # [pictures, layers, side * side]
    return to_image, to_image.sum(-1)


conditions = ["black", "drawn"] + a.tags
detail = {c: [] for c in conditions}          # per picture: [layers, 4] mass
sums = collections.defaultdict(lambda: 0)          # (condition, task, pair kind) -> sums over pictures of [layers, 4] mass, [layers] image share, count, [4] cells
for i in range(0, len(items), a.batch_size):
    part = items[i:i + a.batch_size]
    cls = [token_classes(pl, s, t) for _, _, _, _, _, pl, s, t in part]
    for c in conditions:
        if a.tags:
            if c in a.tags:
                model.set_adapter(c)
        pictures = [x[4] if c == "drawn" else x[3] for x in part]
        if a.tags and c not in a.tags:
            with model.disable_adapter():
                to_image, share = look(pictures, [x[2] for x in part])
        else:
            to_image, share = look(pictures, [x[2] for x in part])
        for b, x in enumerate(part):
            mass = torch.stack([to_image[b][:, torch.as_tensor(cls[b] == k)].sum(-1) for k in range(4)], -1) / to_image[b].sum(-1, keepdim=True)
            key = (c, x[0], x[1])
            detail[c].append(mass.numpy().astype(np.float32))
            sums[key + ("mass",)] = sums[key + ("mass",)] + mass.double().numpy()
            sums[key + ("image",)] = sums[key + ("image",)] + share[b].double().numpy()
            sums[key + ("cells",)] = sums[key + ("cells",)] + np.bincount(cls[b], minlength=4)
            sums[key + ("n",)] = sums[key + ("n",)] + 1
    if (i // a.batch_size) % 10 == 0:
        print("pictures", i + len(part), "/", len(items), flush=True)

rows = []
for (c, task, kind, what), v in sums.items():
    if what != "n":
        continue
    n = v
    rows.append({"condition": c, "task": task, "pair_kind": kind, "n": int(n), "mass": (sums[(c, task, kind, "mass")] / n).tolist(),
                 "image": (sums[(c, task, kind, "image")] / n).tolist(), "cells": (sums[(c, task, kind, "cells")] / n).tolist()})
save_json({"params": vars(a), "classes": CLASSES, "side": side, "rows": rows}, os.path.join(out_dir(a.model, "diag"), f"attn_where_{a.scheme}{a.label}.json"))
np.savez_compressed(os.path.join(out_dir(a.model, "diag"), f"attn_where_{a.scheme}{a.label}.npz"), task=[x[0] for x in items], pair_kind=[x[1] for x in items],
                    **{("adapter" + c if c in a.tags else c): np.stack(v) for c, v in detail.items()})
print("saved", len(rows), "rows")
