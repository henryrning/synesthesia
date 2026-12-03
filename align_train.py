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

With --truth, every step also shows pictures of digits (black, in their own looks, in other digits' looks, in an unrelated
colour) with a question about the ink of one digit; the frozen language model's answer (first answer token) must stay the
unchanged model's answer (KL divergence). The gradient goes through the language model into the vision adapter only.

With --deep, every step also compares what the frozen language model MAKES of the picture. The picture is given to it alone,
without a question, and its states at the image positions after the layers --deep must be, for the black picture seen
through the adapter, those of the unchanged model for the picture with the looks drawn:
  deep miss  squared distance between the two, per layer in units of the squared distance between the unchanged model's
             states for the drawn and the black picture (1 = nothing learned, 0 = read exactly as the drawn picture), mean
             over the layers
The image tokens stand before the question in a chat, so these states are the same whatever is asked. Nothing is left out
of this target: with it, the answers about the ink are guarded by --truth alone. --token_weight 0 drops the first term, so
that the deep term takes its place; --deep_weight 0 only reports the deep miss in the checks. The gradient goes through
the first layers of the language model (up to the deepest of --deep) into the vision adapter only.

A step has --batch_size pictures per term (--truth_batch for the truthfulness term). They go through the model --at_once
at a time (default: one) and the gradients are added up before the optimiser moves: the step is the same one whatever
--at_once is, and the memory needed is that of --at_once pictures (the peak is printed at every save).

The recipe in use (jobs/train.sbatch): --mlp --rank 32 --keep --keep_drawn, 4500 steps, then 2000 more steps
(--resume --steps 6500) with --truth.

Output: results/<model>/distil/adapter<tag>/  (use with SYN_ADAPTER / SYN_TAG in embedded.py and look_test.py)
"""
import argparse
import os
import random
import time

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

GREY_ORDER, LOOKS = looks_.GREY_ORDER, looks_.LOOKS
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
p.add_argument("--truth", type=float, default=0.0,
               help="weight of the truthfulness term: every step, pictures of digits in black, in their own looks, in other digits' "
                    "looks and in an unrelated colour are shown with a question about the ink of one digit, and the frozen language "
                    "model's answer distribution (first answer token) must stay that of the unchanged model (KL divergence). The "
                    "gradient goes through the language model into the vision adapter only. 0: no such term")
p.add_argument("--truth_batch", type=int, default=4)
p.add_argument("--deep", type=int, nargs="*", default=[],
               help="layers of the language model (1 = after its first layer): after each of them the states at the image positions, "
                    "for the black picture given without a question, must be those of the unchanged model for the picture with the "
                    "looks drawn (see the top of the file). Not given: no such term")
p.add_argument("--deep_weight", type=float, default=1.0, help="weight of the deep term; 0: the deep miss is only reported in the checks")
p.add_argument("--token_weight", type=float, default=1.0, help="weight of the first term (the image tokens); 0 with --deep: the deep term takes its place")
p.add_argument("--keep_drawn", action="store_true", help="the other pictures also include digits whose look is really drawn")
p.add_argument("--save_every", type=int, default=250)
p.add_argument("--resume", action="store_true")
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--batch_size", type=int, default=4)
p.add_argument("--at_once", type=int, default=1,
               help="pictures that go through the model at once. A step has --batch_size pictures per term whatever this is: the "
                    "gradients of the parts are added up before the optimiser moves. 1 needs the least memory; with --batch_size "
                    "(and --truth_batch no larger) every term is one pass, as before this option existed")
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
    """how: plain (all black), coded (every digit its own look), swapped (every digit the look of another digit, the same
    shift for the whole picture), other (all digits one unrelated colour)."""
    placed, size, other = sc
    shift = random.Random(f"shift {placed[0]}").randint(1, 8) if how == "swapped" else 0
    img = Image.new("RGB", (512, 512), "white")
    for d, x, y in placed:
        ink = looks[GREY_ORDER[(GREY_ORDER.index(d) + shift) % 9]] if how in ("coded", "swapped") else other if how == "other" else "black"
        img.paste(DRAW[size].digit(d, ink), (int(x), int(y)))
    return img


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


# ---- the truthfulness term: questions about the ink (training forms; look_test.py and truth_test.py ask in other words)
TRUTH_Q = ["Name the ink colour of the {d}s in one word.", "Give the colour of the {d}s as a single word.",
           "The {d}s are drawn in which colour? One word only.", "One word: the colour of the {d}s.", "Is the ink of the {d}s black? Yes or no."]
processor.tokenizer.padding_side = "left"          # the last position is then the first answer token for every question


def chat_inputs(chats, reply=True):
    """The processor's output for a batch of chats. reply: the reply is started, so the last position gives its first token."""
    return processor.apply_chat_template(chats, add_generation_prompt=reply, tokenize=True, return_dict=True, padding=True,
                                         return_tensors="pt").to(device, dtype=torch.bfloat16)


def truth_chats(key, held_out=False):
    r = random.Random(f"truth {args.seed} {key} {held_out}")
    chats = []
    for k in range(args.truth_batch):
        sc = scene(f"truth {key} {k} {held_out}")
        how = r.choice(["plain", "plain", "coded", "swapped", "other"])          # black pictures (the test condition) twice as often
        d = r.choice(sorted({d_ for d_, _, _ in sc[0]}))
        chats.append([{"role": "user", "content": [{"type": "image", "image": picture(sc, how)}, {"type": "text", "text": r.choice(TRUTH_Q).format(d=d)}]}])
    return chats


def truth_term(key, held_out=False):
    """For --at_once chats of the batch at a time: KL(unchanged model's answer || adapted model's answer) at the first answer
    token, how often the top answer is the same, and the share of the batch that these chats are."""
    chats = truth_chats(key, held_out)
    for i in range(0, len(chats), args.at_once):
        inputs = chat_inputs(chats[i:i + args.at_once])
        with torch.no_grad(), model.disable_adapter(), torch.autocast("cuda", dtype=torch.bfloat16):
            teacher = model(**inputs).logits[:, -1].float().log_softmax(-1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            student = model(**inputs).logits[:, -1].float().log_softmax(-1)
        kl = (teacher.exp() * (teacher - student)).sum(-1).mean()
        yield kl, float((teacher.argmax(-1) == student.argmax(-1)).float().mean()), len(teacher) / len(chats)


def look(delta):
    """The change that is trained in: the whole difference, or the difference without its part along the ink directions."""
    return delta if PROTECT is None else delta - (delta @ PROTECT.T) @ PROTECT


def batch(keys, other, held_out=False):
    """For --at_once pictures of the batch at a time: student input, wanted tokens, and the share of the batch that these
    pictures are. other: other pictures, to be kept as they are."""
    if other:
        pictures = keep_pictures(keys[0], len(keys), held_out)
    else:
        scenes = [scene(k) for k in keys]
    for i in range(0, len(keys), args.at_once):
        if other:
            px = pixels(pictures[i:i + args.at_once])
            with torch.no_grad(), model.disable_adapter():
                wanted = tokens(px)
        else:
            part = scenes[i:i + args.at_once]
            with torch.no_grad(), model.disable_adapter():
                plain, coded = tokens(pixels([picture(s, "plain") for s in part])), tokens(pixels([picture(s, "coded") for s in part]))
            px, wanted = pixels([picture(s, "plain") for s in part]), plain + args.strength * look(coded - plain)
        yield px, wanted, len(wanted) / len(keys)


# ---- the deep term: what the frozen language model makes of the picture, given to it without a question
def deep_states(images):
    """The language model's states at the image positions after the layers --deep, for chats that hold a picture and nothing else."""
    return vlm.states(model, chat_inputs([[{"role": "user", "content": [{"type": "image", "image": im}]}] for im in images], reply=False), args.deep)


def deep_term(keys):
    """For --at_once scenes of the batch at a time: the deep miss after each of the layers --deep (black picture through the
    adapter against the unchanged model's drawn picture), and the share of the batch that these scenes are."""
    scenes = [scene(k) for k in keys]
    for i in range(0, len(scenes), args.at_once):
        part = scenes[i:i + args.at_once]
        with torch.no_grad(), model.disable_adapter():
            teacher = deep_states([picture(s, "coded") for s in part])
        student = deep_states([picture(s, "plain") for s in part])
        yield torch.stack([((student[k] - teacher[k]) ** 2).sum(-1).mean() / deep_scale[k] for k in args.deep]), len(part) / len(scenes)


def check(when):
    model.eval()
    out = {}
    for other in ([False, True] if args.keep else [False]):
        miss = []
        for i in range(0, args.n_check, args.batch_size):
            with torch.no_grad():
                miss.append(sum(share * float(((tokens(px) - wanted) ** 2).sum(-1).mean() / scale)
                                for px, wanted, share in batch([f"check {k}" for k in range(i, i + args.batch_size)], other, held_out=True)))
        out["change_on_other_pictures" if other else "miss"] = float(np.mean(miss))
    if args.truth:
        with torch.no_grad():
            got = [(share * float(kl), share * same) for k in range(args.n_check // args.truth_batch) for kl, same, share in truth_term(f"check {k}", held_out=True)]
        out["truth_kl"], out["truth_same_top_answer"] = (float(np.sum([v[j] for v in got]) / (args.n_check // args.truth_batch)) for j in (0, 1))
    if args.deep:
        with torch.no_grad():
            got = [share * miss.cpu().numpy() for i in range(0, args.n_check, args.batch_size)
                   for miss, share in deep_term([f"check {k}" for k in range(i, i + args.batch_size)])]
        by_layer = np.sum(got, 0) / len(range(0, args.n_check, args.batch_size))
        out["deep_miss"], out["deep_miss_by_layer"] = float(by_layer.mean()), {str(k): float(v) for k, v in zip(args.deep, by_layer)}
    print(when, out, flush=True)
    model.train()
    return out


# the unit of the miss: the mean squared distance between the unchanged model's coded and plain tokens, over the check
# scenes (one number for the whole run; a scene with dark-class digits only has coded = plain)
with torch.no_grad(), model.disable_adapter():
    scale = float(np.mean([float((look(tokens(pixels([picture(scene(f"check {k}"), "coded")])) - tokens(pixels([picture(scene(f"check {k}"), "plain")]))) ** 2).sum(-1).mean())
                           for k in range(args.n_check)]))
print("unit of the miss (squared distance coded - plain per token):", scale, flush=True)
if args.deep:      # the unit of the deep miss: the same distance between the language model's states, for every layer of --deep
    with torch.no_grad(), model.disable_adapter():
        apart = [[float(((coded[k] - plain[k]) ** 2).sum(-1).mean()) for k in args.deep]
                 for coded, plain in ((deep_states([picture(scene(f"check {j}"), "coded")]), deep_states([picture(scene(f"check {j}"), "plain")])) for j in range(args.n_check))]
    deep_scale = dict(zip(args.deep, np.mean(apart, 0).tolist()))
    print("unit of the deep miss per layer (squared distance coded - plain per image position):", deep_scale, flush=True)
before = check("before training:")
model.train()
started = time.time()
running = {"miss": [], "deep miss": [], "change on other pictures": [], "of the miss, along the ink directions": [], "truth KL": []}
for step in range(done + 1, args.steps + 1):
    for g in optimiser.param_groups:          # rises over 50 steps, then falls linearly to 5% (a function of the step, so a run can be continued)
        g["lr"] = args.lr * min(1.0, step / 50) * max(0.05, 1 - (step - 1) / args.steps)
    keys = [f"{step} {k}" for k in range(args.batch_size)]
    # every term: the pictures of the step --at_once at a time, each part's gradient added to the others' with its share
    if args.token_weight:      # the association on black digits, in the image tokens
        loss, along = 0.0, 0.0
        for px, wanted, share in batch(keys, False):
            error = tokens(px) - wanted
            miss = (error ** 2).sum(-1).mean() / scale
            on_ink = ((error @ PROTECT.T) ** 2).sum(-1).mean() / scale if PROTECT is not None else None
            full = miss if on_ink is None or args.protect_weight == 1.0 else miss + (args.protect_weight - 1.0) * on_ink
            (args.token_weight * share * full).backward()
            loss, along = loss + share * float(miss.detach()), along + (share * float(on_ink.detach()) if on_ink is not None else 0.0)
        running["miss"].append(loss)
        if PROTECT is not None:
            running["of the miss, along the ink directions"].append(along)
    if args.deep and args.deep_weight:      # the same scenes, in the states of the language model
        loss = 0.0
        for miss, share in deep_term(keys):
            (args.deep_weight * share * miss.mean()).backward()
            loss += share * float(miss.mean().detach())
        running["deep miss"].append(loss)
    if args.keep:      # the keep term on other pictures
        loss = 0.0
        for px, wanted, share in batch(keys, True):
            kept = ((tokens(px) - wanted) ** 2).sum(-1).mean() / scale
            (args.keep_weight * share * kept).backward()
            loss += share * float(kept.detach())
        running["change on other pictures"].append(loss)
    if args.truth:
        loss = 0.0
        for kl, _, share in truth_term(step):
            (args.truth * share * kl).backward()
            loss += share * float(kl.detach())
        running["truth KL"].append(loss)
    torch.nn.utils.clip_grad_norm_(weights, 1.0)
    optimiser.step()
    optimiser.zero_grad()
    if step % 50 == 0:
        print(f"  step {step} " + " | ".join(f"{name} {np.mean(v[-50:]):.{5 if 'ink' in name else 4}f}" for name, v in running.items() if v), flush=True)
    if step % 500 == 0:
        check(f"step {step}:")
    if step % args.save_every == 0:
        model.save_pretrained(folder)
        json.dump({"steps": step}, open(state_file, "w"))
        print(f"  saved at step {step} | {(time.time() - started) / (step - done):.1f} s per step (checks included) | peak GPU memory "
              f"{sum(torch.cuda.max_memory_allocated(k) for k in range(torch.cuda.device_count())) / 2 ** 30:.1f} GiB", flush=True)
after = check("after training:")
model.save_pretrained(folder)
json.dump({"steps": args.steps}, open(state_file, "w"))
save_json({"model": args.model, "params": vars(args), "looks": looks, "before": before, "after": after}, os.path.join(folder, "training.json"))
