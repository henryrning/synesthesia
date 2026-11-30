"""Train a digit -> look association into the vision side of a vision-language model, by aligning what the model
sees: no question, no answer, no labels. The language model is never changed.

  teacher   the UNCHANGED model's image tokens (vision encoder + projector output, what the language model reads) for the
            picture in which every digit has its fixed look (--scheme, a mapping of looks.py)
  student   the image tokens of the same model with a LoRA adapter on the vision encoder, for the same picture with
            every digit black
  wanted    plain + (coded - plain), with the part of (coded - plain) along the first k ink directions left out
            (--protect <ink_directions.pt>:<k>, from ink_directions.py): along the directions from which the language
            model reads the ink colour, the black picture must stay black
  miss      squared distance between the student's tokens and the wanted tokens, in units of the squared distance
            between the teacher's coded and plain tokens (1 = nothing learned, 0 = exactly as wanted); errors along the
            ink directions count --protect_weight times
With --keep, every step also has a batch of OTHER pictures (photographs, digits drawn in other colours, with --keep_drawn
digits whose look is really drawn, scenes of coloured shapes) whose tokens must stay what the unchanged model gives: only
black digits should get the look ("change on other pictures", same unit as the miss).
Training pictures: random scatters of one to four kinds of digits. No benchmark item and no task is seen.

The recipe in use (jobs/train.sbatch): --mlp --rank 32 --keep --keep_drawn, 4500 steps with --protect_weight 1, then 2000
more steps (--resume --steps 6500) with --protect_weight 5.

Output: results/<model>/distil/adapter<tag>/  (use with SYN_ADAPTER / SYN_TAG in embedded.py and look_test.py)
"""
import argparse
import os
import random

import numpy as np
import torch
import json

from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

import looks as looks_
import vlm
from common import out_dir, save_json
from scene_lib import Scenes

LOOKS = looks_.LOOKS
OTHER = ["red", "blue", "green", "purple", "orange", "#808080"]

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--scheme", choices=list(LOOKS), default="id9_two245")
p.add_argument("--strength", type=float, default=1.0)
p.add_argument("--protect_weight", type=float, default=1.0,
               help="with --protect: how much more an error ALONG the ink directions counts than an error elsewhere "
                    "(there the tokens must be exactly those of the black picture, or the model stops calling it black)")
p.add_argument("--keep", action="store_true")
p.add_argument("--protect", default=None,
               help="<ink_directions.pt>:<k> : the part of the look that lies along the first k ink directions (the ones the "
                    "language model reads the ink colour from, ink_directions.py) is left out of the target")
p.add_argument("--keep_weight", type=float, default=1.0)
p.add_argument("--keep_drawn", action="store_true", help="the other pictures also include digits whose look is really drawn")
p.add_argument("--save_every", type=int, default=250)
p.add_argument("--resume", action="store_true")
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--batch_size", type=int, default=4)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--rank", type=int, default=16)
p.add_argument("--mlp", action="store_true", help="adapter also on the vision encoder's feed-forward layers")
p.add_argument("--symbols", type=int, nargs="+", default=[36, 48])
p.add_argument("--n_symbols", type=int, nargs=2, default=[20, 60])
p.add_argument("--n_check", type=int, default=40)
p.add_argument("--tag", default="")
p.add_argument("--seed", type=int, default=1)
args = p.parse_args()
torch.manual_seed(args.seed)
looks = LOOKS[args.scheme]
DRAW = {size: Scenes(["1"], ["black"], size=size) for size in args.symbols}


def scene(key):
    """A random scatter of one to four kinds of digits: [(digit, x, y)] and the symbol size."""
    r = random.Random(f"align {args.seed} {key}")
    size = r.choice(args.symbols)
    kinds = r.sample("123456789", r.choice([1, 2, 2, 3, 3, 4]))
    weights = [r.random() + 0.15 for _ in kinds]
    placed = []
    for _ in range(r.randint(*args.n_symbols)):
        for _ in range(200):
            x, y = r.uniform(0, 512 - size), r.uniform(0, 512 - size)
            if all(np.hypot(x - a, y - b) >= 1.25 * size for _, a, b in placed):
                placed.append((r.choices(kinds, weights)[0], x, y))
                break
    return placed, size, r.choice(OTHER)


def picture(sc, how):
    placed, size, other = sc
    img = Image.new("RGB", (512, 512), "white")
    for d, x, y in placed:
        img.paste(DRAW[size].digit(d, looks[d] if how == "coded" else other if how == "other" else "black"), (int(x), int(y)))
    return img


model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
processor = AutoProcessor.from_pretrained(args.model)
folder = os.path.join(out_dir(args.model, "distil"), f"adapter{args.tag}")
os.makedirs(folder, exist_ok=True)
state_file = os.path.join(folder, "progress.json")
done = json.load(open(state_file))["steps"] if args.resume and os.path.exists(state_file) else 0
if done:
    model = PeftModel.from_pretrained(model, folder, is_trainable=True)
    print("continued from step", done, flush=True)
else:
    model = get_peft_model(model, LoraConfig(r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.0, bias="none",
                                             target_modules=vlm.lora_targets(model, args.mlp)))
weights = [w for w in model.parameters() if w.requires_grad]
for w in weights:
    w.data = w.data.float()
print(f"trainable weights: {sum(w.numel() for w in weights):,} (all in the vision encoder)", flush=True)
optimiser = torch.optim.AdamW(weights, lr=args.lr, weight_decay=0.0)
device = vlm.vision_device(model)


PROTECT = None
if args.protect:
    file_, k_ = args.protect.rsplit(":", 1)
    PROTECT = torch.load(file_)["directions"][:int(k_)].to(device, torch.float32)
    print(f"{int(k_)} ink directions protected ({file_})", flush=True)


def pixels(images):
    return vlm.pixels(model, processor, images)


def tokens(px):
    return vlm.tokens(model, px)


if args.keep:      # other pictures, whose tokens must stay as the unchanged model gives them
    import hashlib
    import io

    import pandas as pd
    NATURAL, seen = [], set()
    for b in pd.read_parquet(os.environ["SYN_PHOTOS"], columns=["image"])["image"]:          # a parquet file with an "image" column of {"bytes": ...}
        h = hashlib.sha1(b["bytes"]).hexdigest()
        if h not in seen:
            seen.add(h)
            NATURAL.append(b["bytes"])
    SHAPES = Scenes(["triangle", "heart", "star", "square"], ["red", "green", "blue", "purple"], seed=7)
    print("photographs for the keep term:", len(NATURAL), "(the last 100 only for the check)", flush=True)


def keep_pictures(key, n, held_out=False):
    """n other pictures: photographs (MMBench development images), digits in another colour, coloured shapes."""
    r, out = random.Random(f"keep {args.seed} {key}"), []
    for k in range(n):
        kind = ("photo", "digits", "coded" if args.keep_drawn else "photo", "shapes")[k % 4]
        if kind == "photo":
            out.append(Image.open(io.BytesIO(r.choice(NATURAL[-100:] if held_out else NATURAL[:-100]))).convert("RGB"))
        elif kind == "digits":
            out.append(picture(scene(f"keep {key} {k}"), "other"))
        elif kind == "coded":          # digits whose look is really drawn: they must stay what they are
            out.append(picture(scene(f"keep {key} {k}"), "coded"))
        else:
            out.append(SHAPES.picture(SHAPES.make(r.randint(4, 16), r.randint(0, 10 ** 6))))
    return out


def look(delta):
    """The change that is trained in: the whole difference, or the difference without its part along the ink directions."""
    return delta if PROTECT is None else delta - (delta @ PROTECT.T) @ PROTECT


def batch(keys, other, held_out=False):
    """Student input and wanted tokens. other: other pictures, to be kept as they are."""
    if other:
        px = pixels(keep_pictures(keys[0], len(keys), held_out))
        with torch.no_grad(), model.disable_adapter():
            return px, tokens(px)
    scenes = [scene(k) for k in keys]
    with torch.no_grad(), model.disable_adapter():
        plain, coded = tokens(pixels([picture(s, "plain") for s in scenes])), tokens(pixels([picture(s, "coded") for s in scenes]))
    return pixels([picture(s, "plain") for s in scenes]), plain + args.strength * look(coded - plain)


def check(when):
    model.eval()
    out = {}
    for other in ([False, True] if args.keep else [False]):
        miss = []
        for i in range(0, args.n_check, args.batch_size):
            px, wanted = batch([f"check {k}" for k in range(i, i + args.batch_size)], other, held_out=True)
            with torch.no_grad():
                miss.append(float(((tokens(px) - wanted) ** 2).sum(-1).mean() / scale))
        out["change_on_other_pictures" if other else "miss"] = float(np.mean(miss))
    print(when, out, flush=True)
    model.train()
    return out


# the unit of the miss: the mean squared distance between the unchanged model's coded and plain tokens, over the check
# scenes (one number for the whole run; a scene with dark-class digits only has coded = plain)
with torch.no_grad(), model.disable_adapter():
    scale = float(np.mean([float((look(tokens(pixels([picture(scene(f"check {k}"), "coded")])) - tokens(pixels([picture(scene(f"check {k}"), "plain")]))) ** 2).sum(-1).mean())
                           for k in range(args.n_check)]))
print("unit of the miss (squared distance coded - plain per token):", scale, flush=True)
before = check("before training:")
model.train()
running, running_keep, running_along = [], [], []
for step in range(done + 1, args.steps + 1):
    for g in optimiser.param_groups:          # rises over 50 steps, then falls linearly to 5% (a function of the step, so a run can be continued)
        g["lr"] = args.lr * min(1.0, step / 50) * max(0.05, 1 - (step - 1) / args.steps)
    px, wanted = batch([f"{step} {k}" for k in range(args.batch_size)], False)
    error = tokens(px) - wanted
    loss = (error ** 2).sum(-1).mean() / scale
    along = ((error @ PROTECT.T) ** 2).sum(-1).mean() / scale if PROTECT is not None else None
    if along is not None:
        running_along.append(float(along.detach()))
    full = loss if along is None or args.protect_weight == 1.0 else loss + (args.protect_weight - 1.0) * along
    full.backward()
    if args.keep:      # every step: the association on black digits, then the keep term on other pictures
        px, wanted = batch([f"{step} {k}" for k in range(args.batch_size)], True)
        kept = args.keep_weight * ((tokens(px) - wanted) ** 2).sum(-1).mean() / scale
        kept.backward()
        running_keep.append(float(kept.detach()) / args.keep_weight)
    torch.nn.utils.clip_grad_norm_(weights, 1.0)
    optimiser.step()
    optimiser.zero_grad()
    running.append(float(loss.detach()))
    if step % 50 == 0:
        print(f"  step {step} miss {np.mean(running[-50:]):.4f}" + (f" | change on other pictures {np.mean(running_keep[-50:]):.4f}" if args.keep else "")
              + (f" | of the miss, along the ink directions {np.mean(running_along[-50:]):.5f}" if running_along else ""), flush=True)
    if step % 500 == 0:
        check(f"step {step}:")
    if step % args.save_every == 0:
        model.save_pretrained(folder)
        json.dump({"steps": step}, open(state_file, "w"))
after = check("after training:")
model.save_pretrained(folder)
json.dump({"steps": args.steps}, open(state_file, "w"))
save_json({"model": args.model, "params": vars(args), "looks": looks, "before": before, "after": after}, os.path.join(folder, "training.json"))
