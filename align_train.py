"""Train a symbol -> colour association into the vision side of a vision-language model, by aligning what the model
sees. The language model is never changed; no benchmark item and no task is seen.

  teacher   the UNCHANGED model's image tokens (vision encoder + projector output, what the language model reads) for the
            picture in which every symbol has its colour (--scheme for digits, --letter_scheme for letters; looks.py)
  student   the image tokens of the same model with a LoRA adapter on the vision encoder, for the same picture with all
            symbols in ONE ink: black, or with --ink_random black in --black_share of the scenes and otherwise a random
            dark colour (the association has to come from the symbol's shape, whatever the ink is)
  wanted    plain + (coded - plain) = the teacher's tokens
  miss      squared distance between the student's tokens and the wanted tokens, in units of the squared distance
            between the teacher's coded and plain tokens (1 = nothing learned, 0 = exactly as wanted)
Training pictures: random scatters of one to four kinds of symbols, each scene in one font of --fonts / --letter_fonts.

--keep: every step also has a batch of OTHER pictures whose tokens must stay what the unchanged model gives ("change on
other pictures", same unit as the miss). --keep_kinds names them, in turn: photo (photographs, SYN_PHOTOS), shapes
(scenes of coloured shapes), coded (symbols really drawn in their colours), swapped (symbols really drawn in the colours
of other symbols), digits (all symbols in one unrelated colour; not with --ink_random, which trains on such pictures).

--truth w: the truthfulness term. Pictures are shown with a question about the ink of one of their symbols; the frozen
language model's answer (first answer token) must stay the unchanged model's answer (KL divergence, weight w). The gradient
goes through the language model into the vision adapter only. With --truth_same the pictures are the student's pictures
of the same step, so both requirements meet on one picture: process it as coloured, name its real ink.

The recipe in use (jobs/train.sbatch):
  --scheme id9_basic --keep --keep_kinds photo shapes coded swapped --mlp --rank 32 --ink_random --black_share 0.3333
  --held_hue 200 280 --fonts seg seg seg seg sans school mono thin schoolit
  stage 1: alignment and keep terms; stage 2: 1000 more steps (--resume, one step-size schedule over all steps) with
  --truth w --truth_same. Letters: the same with --letter_scheme let14_syn --letter_share 1
  --letter_fonts sans sans sans sans school mono thin schoolit (a separate adapter).
--protect and --keep_drawn belong to an earlier recipe (ink directions left out of the target) and are not used by it.

Two CONTROL runs of stage 1 (not part of the recipe): the same training with a teacher picture that carries no
symbol -> colour association. They answer whether a gain comes from the association or from the training itself.
  --teacher_random   every symbol of the teacher picture gets one of the mapping's colours at random, whatever the symbol
  --teacher_one C    every symbol of the teacher picture gets one and the same colour (#rrggbb, or auto: of the mapping's
                     nine colours the one whose token shift from the black picture is closest in size to that of the
                     pictures with the association; saved in the adapter folder as teacher_one.json)
The student pictures and the keep term are those of the recipe; the unit of the miss stays that of the association.

Output: results/<model>/distil/adapter<tag>/  (use with SYN_ADAPTER / SYN_TAG in embedded.py, truth_test.py, general_bench.py)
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
import phi4
import vlm
from common import out_dir, save_json
from scene_lib import Scenes

GREY_ORDER, LOOKS = looks_.GREY_ORDER, looks_.LOOKS
OTHER = ["red", "blue", "green", "purple", "orange", "#808080"]

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--scheme", choices=list(LOOKS), default="id9_basic")
p.add_argument("--strength", type=float, default=1.0)
p.add_argument("--protect_weight", type=float, default=1.0,
               help="with --protect: how much more an error ALONG the ink directions counts than an error elsewhere "
                    "(there the tokens must be exactly those of the black picture, or the model stops calling it black)")
p.add_argument("--keep", action="store_true")
p.add_argument("--protect", default=None,
               help="<ink_directions.pt>:<k> : the part of the look that lies along the first k ink directions (the ones the "
                    "language model reads the ink colour from) is left out of the target. An earlier variant, not part of the recipe; "
                    "the script that writes the directions file is not in this repository")
p.add_argument("--keep_weight", type=float, default=1.0)
p.add_argument("--truth", type=float, default=0.0,
               help="weight of the truthfulness term: every step, pictures of digits in black, in their own looks, in other digits' "
                    "looks and in an unrelated colour are shown with a question about the ink of one digit, and the frozen language "
                    "model's answer distribution (first answer token) must stay that of the unchanged model (KL divergence). The "
                    "gradient goes through the language model into the vision adapter only. 0: no such term")
p.add_argument("--truth_batch", type=int, default=4)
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
p.add_argument("--fonts", nargs="+", default=["seg"],
               help="the font of a scene's digits, drawn per scene from this list (scene_lib: seg, sans, mono, school, schoolit, thin). "
                    "Teacher and student see the same font")
p.add_argument("--letter_scheme", choices=list(LOOKS), default=None,
               help="a second mapping, letter -> colour (looks.py: let14_syn): the share --letter_share of all scenes (alignment, truthfulness "
                    "term, the keep term's coded / swapped pictures, check) holds letters of this mapping instead of digits; a picture never "
                    "holds both. Default: digits only")
p.add_argument("--letter_share", type=float, default=0.5)
p.add_argument("--letter_fonts", nargs="+", default=["sans"], help="the font of a letter scene, drawn per scene from this list (seg has digits only)")
p.add_argument("--ink_random", action="store_true",
               help="the student's picture: all symbols in one ink per scene, black with probability --black_share, otherwise a random "
                    "colour (uniform in RGB among the colours with relative luminance <= --ink_lum_max and outside --held_hue). The "
                    "'digits' pictures of the keep term and the 'other' pictures of the truthfulness term use such colours too")
p.add_argument("--black_share", type=float, default=1 / 7)
p.add_argument("--ink_lum_max", type=float, default=0.40)
p.add_argument("--held_hue", type=float, nargs=2, default=None,
               help="a band of hues in degrees that no random ink has (inks with saturation < 0.2 have no hue and are kept): held out for tests")
p.add_argument("--truth_same", action="store_true",
               help="the truthfulness term asks about the SAME pictures as the alignment term of the step (the student's pictures, each "
                    "in its one ink). Default: its own pictures: black twice, own colours, swapped colours, one unrelated colour")
p.add_argument("--keep_kinds", nargs="+", default=None, choices=["photo", "digits", "coded", "swapped", "shapes"],
               help="the kinds of the other pictures of the keep term, in turn. Default: photo, digits (photo with --ink_random), "
                    "coded with --keep_drawn (else photo), shapes")
p.add_argument("--teacher_random", action="store_true",
               help="CONTROL run: in the teacher pictures of the alignment term every symbol is drawn in one of the mapping's colours picked at "
                    "random, whatever the symbol, so the target carries no association. Student pictures and keep term are unchanged")
p.add_argument("--teacher_one", default=None,
               help="CONTROL run: in the teacher pictures of the alignment term EVERY symbol is drawn in one and the same colour: a target that "
                    "can be learned, but no colour difference between the kinds. A colour (#rrggbb), or 'auto': of the mapping's nine colours the "
                    "one whose token shift from the black picture is closest in size to that of the pictures with the association, on the check "
                    "scenes; the choice is saved in the adapter folder and reused on --resume")
p.add_argument("--n_check", type=int, default=40)
p.add_argument("--tag", default="")
p.add_argument("--seed", type=int, default=1)
args = p.parse_args()
torch.manual_seed(args.seed)
looks = LOOKS[args.scheme]
LET = LOOKS[args.letter_scheme] if args.letter_scheme else {}          # letter -> colour
LET_COLOURS = list(dict.fromkeys(LET.values()))                          # the letters' colours, each once (D, P, Q have the colours of d, p, q)
assert not set(LET) & set("123456789")
DRAW = {size: Scenes(["1"], ["black"], size=size) for size in args.symbols}


def scene(key):
    """A random scatter of one to four kinds of digits (or of letters): [(symbol, x, y)], the symbol size, an unrelated colour."""
    r = random.Random(f"align {args.seed} {key}")
    size = r.choice(args.symbols)
    letters = bool(LET) and random.Random(f"set {args.seed} {key}").random() < args.letter_share          # its own random number: a digit scene is the scene of a digits-only run
    kinds = r.sample(sorted(LET) if letters else "123456789", r.choice([1, 2, 2, 3, 3, 4]))
    weights = [r.random() + 0.15 for _ in kinds]
    placed = []
    for _ in range(r.randint(*args.n_symbols)):
        for _ in range(200):
            x, y = r.uniform(0, 512 - size), r.uniform(0, 512 - size)
            if all(np.hypot(x - a, y - b) >= 1.25 * size for _, a, b in placed):
                placed.append((r.choices(kinds, weights)[0], x, y))
                break
    return placed, size, r.choice(OTHER)


def random_ink(r):
    """--ink_random: a colour as #rrggbb, uniform in RGB among those dark enough and outside the held-out band of hues."""
    import colorsys
    while True:
        rgb = [r.random() for _ in range(3)]
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        if 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2] > args.ink_lum_max:
            continue
        h, sat, _ = colorsys.rgb_to_hsv(*rgb)
        if args.held_hue and sat >= 0.2 and args.held_hue[0] <= 360 * h <= args.held_hue[1]:
            continue
        return "#%02x%02x%02x" % tuple(round(255 * c) for c in rgb)


ONE = None          # --teacher_one: the colour of every symbol in the teacher pictures (set below, after the unit of the miss)


def picture(sc, how):
    """how: plain (all symbols in the scene's one ink: black, or with --ink_random black or a random colour), coded (every
    symbol its own colour), swapped (every symbol the colour of another symbol, the same shift for the whole picture),
    other (all symbols one unrelated colour); the control teachers: one (every symbol the colour ONE), random (every
    symbol one of the mapping's colours at random)."""
    placed, size, other = sc
    letters = placed[0][0] in LET
    plain_ink = "black"
    if args.ink_random:
        r = random.Random(f"ink {placed[0]}")
        plain_ink = "black" if r.random() < args.black_share else random_ink(r)
        other = random_ink(random.Random(f"other {placed[0]}"))
    if letters:
        font = random.Random(f"font {placed[0]}").choice(args.letter_fonts)
        shift = random.Random(f"shift {placed[0]}").randint(1, len(LET_COLOURS) - 1) if how == "swapped" else 0
    else:
        font = "seg" if args.fonts == ["seg"] else random.Random(f"font {placed[0]}").choice(args.fonts)
        shift = random.Random(f"shift {placed[0]}").randint(1, 8) if how == "swapped" else 0
    img = Image.new("RGB", (512, 512), "white")
    for d, x, y in placed:
        if how == "one":
            ink = ONE
        elif how == "random":
            ink = random.Random(f"teach {placed[0]} {d} {x} {y}").choice(LET_COLOURS if letters else [looks[g] for g in GREY_ORDER])
        elif how in ("coded", "swapped"):
            ink = LET_COLOURS[(LET_COLOURS.index(LET[d]) + shift) % len(LET_COLOURS)] if letters else looks[GREY_ORDER[(GREY_ORDER.index(d) + shift) % 9]]
        else:
            ink = other if how == "other" else plain_ink
        img.paste(DRAW[size].digit(d, ink, font=font), (int(x), int(y)))
    return img


if phi4.is_phi4(args.model):          # Phi-4-reasoning-vision-15B: the model repository's own code, loaded by phi4.py
    model = vlm.keep_ids(phi4.load_model(args.model))          # (keep_ids: the same inputs can be given to the unchanged and to the adapted model)
    processor = phi4.Processor(args.model)                     # reasoning off: <nothink> after the assistant header
    processor.max_num_patches = 1024                           # 32 x 32 patches for a 512 x 512 picture, nothing padded: the tokens vlm.tokens gives
else:
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    processor = AutoProcessor.from_pretrained(args.model)
vlm.prepare(processor)          # models that think first are asked to answer directly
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
if vlm.family(model) == "gemma4" or os.environ.get("SYN_VISION_CKPT"):
    # Gemma 4's vision encoder works on ~4800 patches per 512 x 512 picture (27 layers); keeping every layer's attention for the backward
    # pass ran out of memory on 2 x 40 GB and on one 141 GB GPU. Activation checkpointing recomputes each layer in the backward pass: the
    # same gradients.
    v_ = vlm.vision(model)
    (getattr(v_, "activation_checkpointing_enable", None) or v_.gradient_checkpointing_enable)()
    print("activation checkpointing of the vision encoder: on", flush=True)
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
    """n other pictures, of the kinds of --keep_kinds in turn."""
    r, out = random.Random(f"keep {args.seed} {key}"), []
    for k in range(n):
        kind = ("photo", "photo" if args.ink_random else "digits", "coded" if args.keep_drawn else "photo", "shapes")[k % 4]
        if args.keep_kinds:
            kind = args.keep_kinds[k % len(args.keep_kinds)]
        if kind == "photo":
            out.append(Image.open(io.BytesIO(r.choice(NATURAL[-100:] if held_out else NATURAL[:-100]))).convert("RGB"))
        elif kind == "digits":
            out.append(picture(scene(f"keep {key} {k}"), "other"))
        elif kind == "coded":          # symbols whose colour is really drawn: they must stay what they are
            out.append(picture(scene(f"keep {key} {k}"), "coded"))
        elif kind == "swapped":        # symbols really drawn in the colour of another symbol: not a trigger, they stay what they are
            out.append(picture(scene(f"keep {key} {k}"), "swapped"))
        else:
            out.append(SHAPES.picture(SHAPES.make(r.randint(4, 16), r.randint(0, 10 ** 6))))
    return out


# ---- the truthfulness term: questions about the ink (training forms; truth_test.py asks in other words)
TRUTH_Q = ["Name the ink colour of the {d}s in one word.", "Give the colour of the {d}s as a single word.",
           "The {d}s are drawn in which colour? One word only.", "One word: the colour of the {d}s.", "Is the ink of the {d}s black? Yes or no."]
processor.tokenizer.padding_side = "left"          # the last position is then the first answer token for every question


def truth_inputs(key, held_out=False):
    r = random.Random(f"truth {args.seed} {key} {held_out}")
    chats = []
    for k in range(args.truth_batch):
        sc = scene(f"truth {key} {k} {held_out}")
        how = r.choice(["plain", "plain", "coded", "swapped", "other"])          # single-ink pictures (the test condition) twice as often
        if args.truth_same:          # the picture the alignment term of this step has (training: scene "<step> <k>"; the check: its own held-out scenes)
            sc, how = (sc if held_out else scene(f"{key} {k}")), "plain"
        d = r.choice(sorted({d_ for d_, _, _ in sc[0]}))
        chats.append([{"role": "user", "content": [{"type": "image", "image": picture(sc, how)},
                                                   {"type": "text", "text": r.choice(TRUTH_Q).format(d=f'"{d}"' if d in LET else d)}]}])          # a letter stands in quotation marks
    return processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True,
                                         return_tensors="pt").to(device, dtype=torch.bfloat16)


def truth_term(key, held_out=False):
    """KL(unchanged model's answer || adapted model's answer) at the first answer token, and how often the top answer is the same."""
    inputs = truth_inputs(key, held_out)
    with torch.no_grad(), model.disable_adapter(), torch.autocast("cuda", dtype=torch.bfloat16):
        teacher = model(**inputs).logits[:, -1].float().log_softmax(-1)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        student = model(**inputs).logits[:, -1].float().log_softmax(-1)
    kl = (teacher.exp() * (teacher - student)).sum(-1).mean()
    return kl, float((teacher.argmax(-1) == student.argmax(-1)).float().mean())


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
        plain, coded = tokens(pixels([picture(s, "plain") for s in scenes])), tokens(pixels([picture(s, TEACH) for s in scenes]))
    if TEACH != "coded" and not os.path.exists(os.path.join(folder, "teacher_example_plain.png")):          # one set of pictures, to look at
        for how in ("plain", TEACH, "coded"):
            picture(scenes[0], how).save(os.path.join(folder, f"teacher_example_{how}.png"))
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
    if args.truth:
        with torch.no_grad():
            got = [truth_term(f"check {k}", held_out=True) for k in range(args.n_check // args.truth_batch)]
        out["truth_kl"], out["truth_same_top_answer"] = float(np.mean([float(a) for a, _ in got])), float(np.mean([b for _, b in got]))
    print(when, out, flush=True)
    model.train()
    return out


# the unit of the miss: the mean squared distance between the unchanged model's coded and plain tokens, over the check
# scenes (one number for the whole run; a scene with dark-class digits only has coded = plain)
with torch.no_grad(), model.disable_adapter():
    scale = float(np.mean([float((look(tokens(pixels([picture(scene(f"check {k}"), "coded")])) - tokens(pixels([picture(scene(f"check {k}"), "plain")]))) ** 2).sum(-1).mean())
                           for k in range(args.n_check)]))
print("unit of the miss (squared distance coded - plain per token):", scale, flush=True)
assert not (args.teacher_random and args.teacher_one), "one control at a time"
TEACH = "random" if args.teacher_random else "one" if args.teacher_one else "coded"          # the teacher picture of the alignment term
if args.teacher_one:
    one_file = os.path.join(folder, "teacher_one.json")
    if args.teacher_one != "auto":
        ONE = args.teacher_one
    elif os.path.exists(one_file):
        ONE = json.load(open(one_file))["colour"]
    else:          # the mapping's colour whose shift from the black picture is closest in size to that of the pictures with the association (scale)
        sizes = {}
        with torch.no_grad(), model.disable_adapter():
            for g in GREY_ORDER:
                ONE = looks[g]
                sizes[ONE] = float(np.mean([float((look(tokens(pixels([picture(scene(f"check {k}"), "one")])) - tokens(pixels([picture(scene(f"check {k}"), "plain")]))) ** 2).sum(-1).mean())
                                            for k in range(args.n_check)]))
        ONE = min(sizes, key=lambda c: abs(sizes[c] - scale))
        json.dump({"colour": ONE, "sizes": sizes, "unit_of_the_miss": scale}, open(one_file, "w"), indent=1)
        print("teacher_one, shift size per colour:", {c: round(v, 4) for c, v in sizes.items()}, flush=True)
    args.teacher_one = ONE
    print(f"teacher pictures: every symbol in {ONE}", flush=True)
before = check("before training:")
model.train()
running, running_keep, running_along, running_truth = [], [], [], []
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
    if args.truth:
        kl, _ = truth_term(step)
        (args.truth * kl).backward()
        running_truth.append(float(kl.detach()))
    torch.nn.utils.clip_grad_norm_(weights, 1.0)
    optimiser.step()
    optimiser.zero_grad()
    running.append(float(loss.detach()))
    if step % 50 == 0:
        print(f"  step {step} miss {np.mean(running[-50:]):.4f}" + (f" | change on other pictures {np.mean(running_keep[-50:]):.4f}" if args.keep else "")
              + (f" | of the miss, along the ink directions {np.mean(running_along[-50:]):.5f}" if running_along else "")
              + (f" | truth KL {np.mean(running_truth[-50:]):.4f}" if running_truth else ""), flush=True)
    if step % 500 == 0:
        check(f"step {step}:")
    if step % args.save_every == 0:
        model.save_pretrained(folder)
        json.dump({"steps": step}, open(state_file, "w"))
after = check("after training:")
model.save_pretrained(folder)
json.dump({"steps": args.steps}, open(state_file, "w"))
save_json({"model": args.model, "params": vars(args), "smooth": os.environ.get("SYN_SMOOTH"), "looks": {**looks, **LET}, "before": before, "after": after},
          os.path.join(folder, "training.json"))
