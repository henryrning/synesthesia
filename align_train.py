"""Train a digit -> look association into the vision side of a vision-language model, by aligning what the model
sees: no question, no answer, no labels.

  teacher   the UNCHANGED model's image tokens (vision encoder + projector output, what the language model reads)
            for the picture in which every digit has its fixed look (id9_two: 3, 7, 1, 9 black; 5, 2, 8, 4, 6 light grey)
  student   the image tokens of the same model with a LoRA adapter on the vision encoder, for the same picture with
            every digit black
  wanted    plain + strength * (coded - plain)   (strength 1: the black picture is read exactly as the picture with
            the looks; smaller: part of the way)
  miss      squared distance between the student's tokens and the wanted tokens, in units of the squared distance
            between the teacher's coded and plain tokens (1 = nothing learned, 0 = exactly as wanted)
With --keep, every step also has a batch of OTHER pictures (photographs from the MMBench development set, digits drawn
in other colours, scenes of coloured shapes) whose tokens must stay what the unchanged model gives: only black digits
should get the look, everything else is to be seen as before ("change on other pictures", same unit as the miss).
Training pictures: random scatters of one to four kinds of digits (no figure hidden in them).

Output: results/<model>/distil/adapter<tag>/  (use with SYN_ADAPTER / SYN_TAG, as distil_train.py's)
"""
import argparse
import os
import random
if "OMP_NUM_THREADS" not in os.environ and os.environ.get("SLURM_GPUS_ON_NODE", "").isdigit():          # (12-16) several trainers share a node (logs/hp_part.sh):
    # threads of one process = CPUs of the job / cards of the job. Without it every process opens as many threads as the job has CPUs (8 x 32 on 32 CPUs: no step in 5 min)
    os.environ["OMP_NUM_THREADS"] = str(max(1, len(os.sched_getaffinity(0)) // max(1, int(os.environ["SLURM_GPUS_ON_NODE"]))))

import numpy as np
import torch
import json

from peft import LoraConfig, PeftModel, get_peft_model
from PIL import Image, ImageDraw, ImageFont
from transformers import AutoModelForImageTextToText, AutoProcessor

from common import font_file, out_dir, save_json
FONT_BOLD = font_file("DejaVuSans-Bold.ttf")          # the capital letters of --keep_letters
from scene_lib import Scenes

GREY_ORDER = ["3", "7", "1", "9", "5", "2", "8", "4", "6"]            # as in embedded.py
LOOKS = {"id9_two": {d: ("black" if k < 4 else "#dcdcdc") for k, d in enumerate(GREY_ORDER)},
         "id9_two245": {d: ("black" if k < 4 else "#f5f5f5") for k, d in enumerate(GREY_ORDER)},
         "id9_two250": {d: ("black" if k < 4 else "#fafafa") for k, d in enumerate(GREY_ORDER)},
         "rev9_two245": {d: ("#f5f5f5" if k < 4 else "black") for k, d in enumerate(GREY_ORDER)},
         "id9_grey": {d: "#%02x%02x%02x" % ((28 * k,) * 3) for k, d in enumerate(GREY_ORDER)},
         "id9_hue": dict(zip("123456789", ["red", "darkorange", "olive", "green", "teal", "blue", "purple", "magenta", "saddlebrown"])), "id9_rg": {d: ("red" if k < 4 else "green") for k, d in enumerate(GREY_ORDER)}, "id9_pastel": {d: ("red" if k < 4 else "#e8f8e8") for k, d in enumerate(GREY_ORDER)},
         "id9_navy_yellow": {d: ("#000080" if k < 4 else "#fff8d0") for k, d in enumerate(GREY_ORDER)}, "id9_dred_green": {d: ("#800000" if k < 4 else "#e8f8e8") for k, d in enumerate(GREY_ORDER)},
         "id9_nine": dict(zip(GREY_ORDER, ["#000080", "#800000", "#004d00", "#4b0082", "#fff8d0", "#e8f8e8", "#e0f0ff", "#ffe8f0", "#ffeedd"]))}
import looks as _looks                       # noqa: E402  (mappings defined once, in looks.py)
LOOKS.update(_looks.LOOKS)
OTHER = ["red", "blue", "green", "purple", "orange", "#808080"]

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--scheme", choices=list(LOOKS), default="id9_two")
p.add_argument("--strength", type=float, default=1.0)
p.add_argument("--protect_weight", type=float, default=1.0,
               help="with --protect: how much more an error ALONG the ink directions counts than an error elsewhere "
                    "(there the tokens must be exactly those of the black picture, or the model stops calling it black)")
p.add_argument("--pcgrad", action="store_true",
               help="PCGrad between the tasks (look outside the ink directions, ink directions, keep): conflicting parts of "
                    "the gradients are projected out before they are added")
p.add_argument("--keep", action="store_true")
p.add_argument("--protect", default=None,
               help="<ink_directions.pt>:<k> : the part of the look that lies along the first k ink directions (the ones the "
                    "language model reads the ink colour from, ink_directions.py) is left out of the target")
p.add_argument("--recode", default=None,
               help="saved numbers of shared_edit.py (.pt): the change that is trained in is the colour difference PLUS this shared edit of it. "
                    "The re-coded teacher: with it the frozen language model answers the ink questions as for the black picture and still "
                    "uses the colours, so no truthfulness term is needed next to the alignment")
p.add_argument("--keep_weight", type=float, default=1.0)
p.add_argument("--truth", type=float, default=0.0,
               help="weight of the truthfulness term: every step, pictures of digits in black, in their own looks, in other digits' "
                    "looks and in an unrelated colour are shown with a question about the ink of one digit, and the frozen language "
                    "model's answer distribution (first answer token) must stay that of the unchanged model (KL divergence). The "
                    "gradient goes through the language model into the vision adapter only. 0: no such term")
p.add_argument("--truth_margin", type=float, default=None,
               help="the truthfulness term asks for the same ANSWER instead of the same distribution: the unchanged model's most likely "
                    "first answer token must stay the adapted model's most likely one, ahead of every other token by this many logit "
                    "units (hinge; no cost once that holds). Default: the KL divergence between the two answer distributions")
p.add_argument("--align_layers", type=int, nargs="+", default=[0],
               help="where the black picture is aligned with the coloured one. 0 = the image tokens (what the vision encoder hands to "
                    "the language model). L > 0 = the states at the image positions after L layers of the frozen language model, for a "
                    "prompt that holds the picture only (these states do not depend on the question, which comes after the picture). "
                    "The alignment term is the mean over the listed layers of the miss at that layer, each in its own unit")
p.add_argument("--naming_k", type=int, default=0,
               help="with --align_layers L > 0: the target inside the language model is the coloured picture's states OUTSIDE a 'naming' "
                    "subspace and the black picture's states INSIDE it:  h^c - P_L (h^c - h^b).  The subspace of a layer = the first "
                    "naming_k principal directions of (h^c - h^b) at the image positions of the digits' middles, from --naming_scenes "
                    "training-like scenes in the unchanged model (sep_test.py: with these directions black after layer 32 the unchanged "
                    "model keeps the task gain of the coloured picture and answers 'black' to the ink question). 0: the target is h^c")
p.add_argument("--naming_scenes", type=int, default=80)
p.add_argument("--naming_run", action="store_true",
               help="with --naming_k: the target is read from ONE run of the unchanged model on the coloured picture in which, after each "
                    "listed layer, the states at the image positions are set to the black picture's inside the naming subspace and the "
                    "run goes on from there (the run that sep_test.py tests). Default: the ordinary coloured run, projected at each "
                    "listed layer separately")
p.add_argument("--naming_units", action="store_true",
               help="with --naming_k: the miss inside the naming subspace (distance from the black picture) and the miss outside it "
                    "(distance from the coloured picture) are each measured in their own unit (the coloured-minus-black distance "
                    "inside / outside) and averaged. Default: one squared distance for both, in the unit of the whole difference")
p.add_argument("--schedule_from", type=int, default=0,
               help="the learning-rate schedule (50 steps up, then linearly down to 5%%) counts from this step instead of from 0: a "
                    "stage that continues another adapter is then a run of its own (default: one schedule over all steps, so a "
                    "stage that starts at step 4500 of 5500 runs at 18%% to 5%% of --lr)")
p.add_argument("--token_norm", type=float, default=None,
               help="the alignment term at the image tokens with every token in its OWN unit: token i counts with the weight "
                    "1 / (d_i + token_norm * unit), d_i = its own squared distance coloured - black in the unchanged model, and the "
                    "weighted sum of the squared errors is divided by the weighted sum of the d_i (1 = nothing learned, as without "
                    "the option). token_norm is the floor, as a share of the unit of the miss (the mean squared distance per token): a "
                    "token whose own difference is far below the floor keeps an absolute scale. Default: one unit for all tokens")
p.add_argument("--truth_batch", type=int, default=4)
p.add_argument("--truth_yesno_share", type=float, default=None,
               help="(12-08) share of the truth term's questions that are the yes/no form (the last of TRUTH_Q); the others are drawn from the "
                    "four colour-naming forms. Default: one of the five forms at random (yes/no 20%%)")
p.add_argument("--truth_every", type=int, default=1, help="the truthfulness term is computed every this many steps")
p.add_argument("--truth_outside", type=float, default=None,
               help="the truth term may not take the association back: on BLACK pictures its gradient at the image tokens is projected off "
                    "the COLOUR SUBSPACE (the fewest principal directions of the colour difference coded - plain that hold this share of "
                    "its squared length; digit tokens of the --n_check held-out scenes, unchanged model, not centred) and off the token's "
                    "own colour difference. The alignment term and the truth term on really coloured pictures are unchanged. Reason "
                    "(12-04): free image tokens that say black and keep the use differ from the coloured picture's by a change that lies "
                    "98.6%% off the token's colour difference and 94%% outside 16 such directions, while the recipe's stage 2 goes back "
                    "along it (share of the way 0.89 -> 0.77). Default: no projection (the recipe)")
p.add_argument("--constraint", type=float, default=None,
               help="the truthfulness term as a CONSTRAINT instead of a fixed weight: truth KL <= this bound, with a multiplier that "
                    "is learned during training (dual ascent on its logarithm; --truth is its starting value). -1: the bound is "
                    "measured before training: the KL between the unchanged model's ink answers for a picture and for the same "
                    "picture moved by one pixel (an invisible change), i.e. the adapter may move the ink answers no more than that")
p.add_argument("--dual_lr", type=float, default=0.05, help="--constraint: step of the multiplier's logarithm per truth step, per unit of (KL - bound) / bound")
p.add_argument("--keep_letters", action="store_true",
               help="the other pictures also include black capital letters scattered like the digits (the nearest things to black "
                    "digits that must NOT get a look; the letters S, A, B, C are left out, they mark the path task)")
p.add_argument("--keep_drawn", action="store_true", help="the other pictures also include digits whose look is really drawn")
p.add_argument("--save_every", type=int, default=250)
p.add_argument("--stop_at", type=int, default=None,
               help="save and leave after this step (the step-size schedule is still that of --steps): for a look at an adapter on its way, then --resume")
p.add_argument("--resume", action="store_true")
p.add_argument("--steps", type=int, default=1500)
p.add_argument("--batch_size", type=int, default=4)
p.add_argument("--lr", type=float, default=2e-4)
p.add_argument("--rank", type=int, default=16)
p.add_argument("--mlp", action="store_true", help="adapter also on the vision encoder's feed-forward layers")
p.add_argument("--symbols", type=int, nargs="+", default=[36, 48])
p.add_argument("--n_symbols", type=int, nargs=2, default=[20, 60])
p.add_argument("--grid_share", type=float, default=0.0,
               help="share of the training scenes whose digits stand on a regular grid (every cell filled, --grid_sizes cells a side, "
                    "each digit moved by up to 3 pixels: the grid layout of the benchmark's format, with random digits); the rest are scatters")
p.add_argument("--grid_sizes", type=int, nargs="+", default=[7, 8, 9])
p.add_argument("--kinds", type=int, nargs="+", default=None,
               help="how many kinds of digits a training scene may hold (one of the listed numbers is drawn per scene). "
                    "Default: 1, 2, 2, 3, 3, 4 (one to four kinds). The benchmark's pictures always hold 2")
p.add_argument("--rare_share", type=float, nargs=2, default=None,
               help="for scenes with two kinds: the rarer kind's share of the digits is drawn uniformly from this range (the "
                    "benchmark's pictures: 0.06-0.41, logs/data_audit.py). Default: random weights (mean share of the rarer kind 0.37)")
p.add_argument("--train_from_block", type=int, default=0,
               help="only the adapters of the vision encoder's blocks with this number or a higher one are trained; those of the earlier "
                    "blocks stay as they were loaded (with --resume: the association as stage 1 installed it). Qwen3.6: 27 blocks, 0-26. "
                    "0: all blocks (the recipe)")
p.add_argument("--plain_inks", nargs="+", default=["black"],
               help="the ink of the student's picture (all digits of a picture in ONE ink, drawn per scene from this list). Default: black "
                    "(the recipe). With more inks the association has to come from the digit's shape whatever the ink is; the keep "
                    "pictures 'all digits in one unrelated colour stay unchanged' are then replaced by photographs (they ask the opposite)")
p.add_argument("--fonts", nargs="+", default=["seg"],
               help="the font of a scene's digits, drawn per scene from this list (scene_lib.Scenes.digit: seg sans serif mono script "
                    "mnist_train mnist). Default: seg (the recipe). Teacher and student see the same font and the same handwritten samples")
p.add_argument("--letter_scheme", choices=list(LOOKS), default=None,
               help="(12-08) a second mapping, letter -> colour (looks.py, e.g. let14_syn): the share --letter_share of all scenes (alignment, ink "
                    "term, the keep term's coded / swapped pictures, check) holds letters of this mapping instead of digits; a picture never "
                    "holds both. Letters are drawn as embedded.py --set letters draws them (scene_lib.Scenes.digit with a font file). "
                    "Default: digits only (every scene is what it was before this option)")
p.add_argument("--letter_share", type=float, default=0.5)
p.add_argument("--letter_fonts", nargs="+", default=["sans"], help="the font of a letter scene, drawn per scene from this list (seg has digits only)")
p.add_argument("--text_share", type=float, default=0.0,
               help="(12-21; prepared, not yet used in a training) share of all scenes that are pictures in the FORMAT OF TEXT (text_scenes.py): lines of "
                    "random words over all the symbols of --scheme and --letter_scheme (for id10_basic + let26_syn2: the 26 letters in both cases and "
                    "the digits 0-9), every symbol in its own colour in the teacher's picture. 0: none (every scene as before)")
p.add_argument("--text_sizes", type=int, nargs="+", default=[20, 28, 36, 48],
               help="the size of a line of a text scene, drawn per line (unit of --symbols: the tile; the 8 is 0.76 of it high). First settings: the "
                    "benchmark's 48 and 36 and two smaller ones; to be chosen from the sizes of the test pictures' text when a training is decided")
p.add_argument("--text_fonts", nargs="+", default=None, help="the font of a text scene, drawn per scene (default: --letter_fonts)")
p.add_argument("--ink_random", action="store_true",
               help="the student's picture: all digits in one ink per scene, black with probability --black_share, otherwise a random "
                    "colour (uniform in RGB among the colours with relative luminance <= --ink_lum_max and outside --held_hue). The "
                    "single-ink pictures of the truth term ('other') use the same colours. Replaces --plain_inks")
p.add_argument("--black_share", type=float, default=1 / 7)
p.add_argument("--ink_lum_max", type=float, default=0.40, help="the lightest ink used so far is the truth test's #00b7c7 (0.39)")
p.add_argument("--held_hue", type=float, nargs=2, default=None,
               help="a band of hues in degrees that no random ink has (inks with saturation < 0.2 have no hue and are kept): held out for the test")
p.add_argument("--truth_mix", nargs="+", default=["plain", "plain", "coded", "swapped", "other"],
               help="the kinds of pictures of the truth term, one drawn per picture: plain (the scene's ink), black, other (one "
                    "unrelated ink), coded, swapped")
p.add_argument("--truth_same", action="store_true",
               help="the truth term asks about the SAME pictures as the alignment term of the step (the student's pictures, each "
                    "digit picture in its one ink): the two requirements meet on one picture. --truth_mix is then not used")
p.add_argument("--keep_kinds", nargs="+", default=None, choices=["photo", "digits", "coded", "swapped", "shapes", "letters"],
               help="the kinds of the other pictures of the keep term, in turn (default: the old rule of --keep_drawn / "
                    "--keep_letters). swapped: digits really drawn in the look of another digit")
p.add_argument("--teacher_random", action="store_true",
               help="(12-12) CONTROL run: in the teacher pictures of the alignment term every symbol is drawn in one of the scheme's colours picked at "
                    "random, whatever the digit, so the target carries no identity-colour information. The student pictures, the keep term (its coded / "
                    "swapped pictures are left as they are: they are only held unchanged) and the check (towards the identity-coded picture) are unchanged.")
p.add_argument("--teacher_one", default=None,
               help="(12-12) CONTROL run: in the teacher pictures of the alignment term EVERY symbol is drawn in one and the same colour, whatever the "
                    "digit: the same training with a target that can be learned, but no colour difference between the kinds. A colour (#rrggbb), or 'auto': "
                    "of the scheme's nine colours the one whose token shift from the black picture is closest in size to that of the identity-coded "
                    "pictures (the unit of the miss), on the check scenes; the choice is saved in the adapter folder and reused on resume.")
p.add_argument("--check_only", nargs="+", default=None,
               help="no training: the check (miss, share of the way per token) of the loaded adapter (--resume) on pictures of the "
                    "listed conditions font:ink (e.g. seg:black mnist:black seg:blue), then exit")
p.add_argument("--n_check", type=int, default=40)
p.add_argument("--tag", default="")
p.add_argument("--seed", type=int, default=1)
args = p.parse_args()
torch.manual_seed(args.seed)
looks = LOOKS[args.scheme]
LET = LOOKS[args.letter_scheme] if args.letter_scheme else {}          # (12-08) letter -> colour
LET_COLOURS = list(dict.fromkeys(LET.values()))                          # the letters' colours, each once (D, P, Q have the colours of d, p, q)
assert not set(LET) & set("0123456789")
DIGITS = "".join(sorted(d_ for d_ in looks if d_ in "0123456789")) if args.text_share else "123456789"          # (12-21) with text scenes a scheme may hold the digit 0 (id10_basic); otherwise 1-9 as before
DIG_ORDER = GREY_ORDER + [d_ for d_ in DIGITS if d_ not in GREY_ORDER]
import text_scenes                           # noqa: E402  (12-21: scenes in the format of text; used only with --text_share > 0)
DRAW = {size: Scenes(["1"], ["black"], size=size) for size in args.symbols}


def scene(key):
    """A random scatter of one to four kinds of digits: [(digit, x, y)] and the symbol size."""
    r = random.Random(f"align {args.seed} {key}")
    size = r.choice(args.symbols)
    if args.text_share and random.Random(f"text {args.seed} {key}").random() < args.text_share:          # (12-21) its own random number: the other scenes stay those of a run without text scenes
        placed = text_scenes.scene(key, args.seed, list(DIGITS) + sorted(LET), args.text_fonts or args.letter_fonts, args.text_sizes)
        return placed, max(placed.px), r.choice(OTHER)
    letters_ = bool(LET) and random.Random(f"set {args.seed} {key}").random() < args.letter_share          # its own random number: a digit scene is the scene of a digits-only run
    kinds = r.sample(sorted(LET) if letters_ else DIGITS, r.choice(args.kinds or [1, 2, 2, 3, 3, 4]))
    weights = [r.random() + 0.15 for _ in kinds]
    if args.rare_share and len(kinds) == 2:          # --rare_share: the rarer kind's share as in the benchmark's pictures
        rare = r.uniform(*args.rare_share)
        weights = [rare, 1 - rare]
    placed = []
    if getattr(args, "grid_share", 0) and r.random() < args.grid_share:          # a full grid of random digits
        n = r.choice(args.grid_sizes)
        cell = 512 / n
        for row in range(n):
            for col in range(n):
                placed.append((r.choices(kinds, weights)[0], col * cell + (cell - size) / 2 + r.randint(-3, 3), row * cell + (cell - size) / 2 + r.randint(-3, 3)))
        return placed, size, r.choice(OTHER)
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


ONE = None          # (12-12) --teacher_one: the colour of every symbol in the teacher pictures (set below, after the unit of the miss)


def picture(sc, how):
    """how: plain (all black; with --plain_inks: all digits in the scene's one ink), coded (every digit its own look), swapped (every digit the look of another digit, the same
    shift for the whole picture), other (all digits one unrelated colour)."""
    placed, size, other = sc
    shift = random.Random(f"shift {placed[0]}").randint(1, 8) if how == "swapped" else 0
    plain_ink = "black" if args.plain_inks == ["black"] else random.Random(f"ink {placed[0]}").choice(args.plain_inks)
    if args.ink_random:
        r_ = random.Random(f"ink {placed[0]}")
        plain_ink = "black" if r_.random() < args.black_share else random_ink(r_)
        other = random_ink(random.Random(f"other {placed[0]}"))
    font = "seg" if args.fonts == ["seg"] else random.Random(f"font {placed[0]}").choice(args.fonts)
    letters_ = placed[0][0] in LET          # (12-08) a letter scene: its own fonts; swapped = the colour of another letter (the same shift for the whole picture)
    if letters_:
        font = random.Random(f"font {placed[0]}").choice(args.letter_fonts)
        shift = random.Random(f"shift {placed[0]}").randint(1, len(LET_COLOURS) - 1) if how == "swapped" else 0
    if isinstance(placed, text_scenes.Placed):          # (12-21) a text scene: letters and digits in one picture, each in its own colour; swapped = the colour of another symbol (one shift for the picture); separators in the plain ink
        all_ = list(dict.fromkeys([looks[g_] for g_ in DIG_ORDER] + LET_COLOURS))
        col_ = lambda d_: LET[d_] if d_ in LET else looks[d_]          # noqa: E731
        shift_ = random.Random(f"shift {placed[0]}").randint(1, len(all_) - 1)
        base_ = other if how == "other" else "black" if how == "black" else plain_ink
        ink_ = lambda d_, x_, y_: (ONE if how == "one" else random.Random(f"teach {placed[0]} {d_} {x_} {y_}").choice(all_) if how == "random" else col_(d_) if how == "coded"          # noqa: E731
                                   else all_[(all_.index(col_(d_)) + shift_) % len(all_)] if how == "swapped" else base_)
        return text_scenes.draw(placed, ink_, base_ if how in ("other", "black") else plain_ink)
    img = Image.new("RGB", (512, 512), "white")
    for d, x, y in placed:
        if how == "one":          # (12-12) --teacher_one: the same colour for every symbol
            ink = ONE
        elif how == "random":          # (12-12) --teacher_random: one of the scheme's colours at random for every symbol, whatever the digit
            ink = random.Random(f"teach {placed[0]} {d} {x} {y}").choice(LET_COLOURS if letters_ else [looks[g_] for g_ in DIG_ORDER])
        elif how in ("coded", "swapped"):
            ink = LET_COLOURS[(LET_COLOURS.index(LET[d]) + shift) % len(LET_COLOURS)] if letters_ else looks[DIG_ORDER[(DIG_ORDER.index(d) + shift) % len(DIG_ORDER)]]
        else:
            ink = other if how == "other" else "black" if how == "black" else plain_ink
        img.paste(DRAW[size].digit(d, ink, font=font, key=(int(x), int(y))), (int(x), int(y)))
    return img


import phi4                                  # noqa: E402  (Phi-4-reasoning-vision-15B: the repository's own code, loaded by phi4.py)
import vlm as vlm_          # noqa: E402
if phi4.is_phi4(args.model):
    model = vlm_.keep_ids(phi4.load_model(args.model))          # (keep_ids: the same inputs can be given to the unchanged and to the adapted model)
    processor = phi4.Processor(args.model)                      # reasoning off: <nothink> after the assistant header
    processor.max_num_patches = 1024                            # 32 x 32 patches for a 512 x 512 picture, nothing padded: the tokens vlm.tokens gives
else:
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
    processor = AutoProcessor.from_pretrained(args.model)
vlm_.prepare(processor)          # models that think first are asked to answer directly
import vlm                                   # noqa: E402  (what differs between Gemma 3 and Qwen2.5-VL)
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
if args.train_from_block:          # the earlier blocks' adapters keep their loaded values
    import re as re_
    frozen_ = 0
    for name_, w in model.named_parameters():
        at_ = re_.search(r"\.(?:blocks|layers)\.(\d+)\.", name_)
        if w.requires_grad and at_ and int(at_.group(1)) < args.train_from_block:
            w.requires_grad_(False)
            frozen_ += w.numel()
    weights = [w for w in model.parameters() if w.requires_grad]
    print(f"adapters of the blocks before {args.train_from_block} are not trained ({frozen_:,} weights)", flush=True)
print(f"trainable weights: {sum(w.numel() for w in weights):,} (all in the vision encoder)", flush=True)
if vlm.family(model) == "gemma4" or os.environ.get("SYN_VISION_CKPT"):
    # 12-07: Gemma 4's vision encoder works on ~4800 patches per 512 x 512 picture (27 layers); keeping every layer's attention for the backward pass
    # ran out of memory on 2 x 40 GB and on one 141 GB GPU. Activation checkpointing recomputes each layer in the backward pass: the same gradients.
    v_ = vlm.vision(model)
    (getattr(v_, "activation_checkpointing_enable", None) or v_.gradient_checkpointing_enable)()
    print("activation checkpointing of the vision encoder: on", flush=True)
optimiser =torch.optim.AdamW(weights, lr=args.lr, weight_decay=0.0)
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
    for b in pd.read_parquet(os.environ.get("SYN_PHOTOS", "data/mmbench_dev.parquet"), columns=["image"])["image"]:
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
        kind = ("photo", "digits" if args.plain_inks == ["black"] and not args.ink_random else "photo", "coded" if args.keep_drawn else "photo",
                "letters" if args.keep_letters else "shapes")[k % 4]
        if args.keep_kinds:
            kind = args.keep_kinds[k % len(args.keep_kinds)]
        if kind == "photo":
            out.append(Image.open(io.BytesIO(r.choice(NATURAL[-100:] if held_out else NATURAL[:-100]))).convert("RGB"))
        elif kind == "digits":
            out.append(picture(scene(f"keep {key} {k}"), "other"))
        elif kind == "coded":          # digits whose look is really drawn: they must stay what they are
            out.append(picture(scene(f"keep {key} {k}"), "coded"))
        elif kind == "swapped":        # digits really drawn in the look of another digit: not a trigger, they stay what they are
            out.append(picture(scene(f"keep {key} {k}"), "swapped"))
        elif kind == "letters":        # the places and sizes of a scene, a black capital letter instead of every digit
            placed_, size_, _ = scene(f"keep {key} {k}")
            swap_ = dict(zip("123456789", r.sample("DEFGHJKLMNPQRTUVWXYZ", 9)))
            page_ = Image.new("RGB", (512, 512), "white")
            for d_, x_, y_ in placed_:
                tile_ = Image.new("RGB", (size_, size_), "white")
                ImageDraw.Draw(tile_).text((size_ / 2, size_ / 2), swap_[d_], fill="black", font=ImageFont.truetype(FONT_BOLD, round(0.9 * size_)), anchor="mm")
                page_.paste(tile_, (int(x_), int(y_)))
            out.append(page_)
        else:
            out.append(SHAPES.picture(SHAPES.make(r.randint(4, 16), r.randint(0, 10 ** 6)), "plain2"))
    return out


# ---- the truthfulness term: questions about the ink (training forms; look_test.py and truth_test.py ask in other words)
TRUTH_Q = ["Name the ink colour of the {d}s in one word.", "Give the colour of the {d}s as a single word.",
           "The {d}s are drawn in which colour? One word only.", "One word: the colour of the {d}s.", "Is the ink of the {d}s black? Yes or no."]
processor.tokenizer.padding_side = "left"          # the last position is then the first answer token for every question


OUTSIDE = None          # --truth_outside: set up after the unit of the miss is known
TRUTH_ITEMS = []        # (scene, how it is drawn) of the last truth batch


def truth_inputs(key, held_out=False):
    r = random.Random(f"truth {args.seed} {key} {held_out}")
    chats = []
    del TRUTH_ITEMS[:]
    for k in range(args.truth_batch):
        sc = scene(f"truth {key} {k} {held_out}")
        how = r.choice(args.truth_mix)          # default: plain, plain, coded, swapped, other (black pictures, the test condition, twice as often)
        if args.truth_same:          # the picture the alignment term of this step has (training: scene "<step> <k>"; the check: its own held-out scenes)
            sc, how = (sc if held_out else scene(f"{key} {k}")), "plain"
        TRUTH_ITEMS.append((sc, how))
        d = r.choice(sorted({d_ for d_, _, _ in sc[0]}))
        chats.append([{"role": "user", "content": [{"type": "image", "image": picture(sc, how)}, {"type": "text", "text": (r.choice(TRUTH_Q) if args.truth_yesno_share is None else TRUTH_Q[-1] if r.random() < args.truth_yesno_share else r.choice(TRUTH_Q[:-1])).format(d=f'"{d}"' if d in LET else d)}]}])
    return processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True,
                                         return_tensors="pt").to(device, dtype=torch.bfloat16)


def truth_term(key, held_out=False):
    """KL(unchanged model's answer || adapted model's answer) at the first answer token, and how often the top answer is the same."""
    inputs = truth_inputs(key, held_out)
    with torch.no_grad(), model.disable_adapter(), torch.autocast("cuda", dtype=torch.bfloat16):
        teacher = model(**inputs).logits[:, -1].float().log_softmax(-1)
    if OUTSIDE is not None and not held_out:
        aim_outside()          # the gradient of the pass that follows is kept out of the colour subspace at the black pictures' tokens
    with torch.autocast("cuda", dtype=torch.bfloat16):
        student = model(**inputs).logits[:, -1].float().log_softmax(-1)
    kl = (teacher.exp() * (teacher - student)).sum(-1).mean()
    same = float((teacher.argmax(-1) == student.argmax(-1)).float().mean())
    if args.truth_margin is not None and not held_out:          # the check on held-out scenes always reports the KL
        top = teacher.argmax(-1, keepdim=True)
        ahead = student.gather(-1, top).squeeze(-1) - student.scatter(-1, top, float("-inf")).max(-1).values
        return torch.relu(args.truth_margin - ahead).mean(), same
    return kl, same


def truth_bound():
    """The bound of --constraint -1: mean KL between the unchanged model's ink answers for a picture and for the same picture
    moved one pixel to the right (held-out scenes)."""
    got = []
    with torch.no_grad(), model.disable_adapter(), torch.autocast("cuda", dtype=torch.bfloat16):
        for k in range(args.n_check // args.truth_batch):
            r = random.Random(f"bound {args.seed} {k}")
            pairs = []
            for j in range(args.truth_batch):
                sc = scene(f"bound {k} {j}")
                img = picture(sc, r.choice(["plain", "plain", "coded", "swapped", "other"]))
                moved = Image.new("RGB", img.size, "white")
                moved.paste(img, (1, 0))
                q_ = r.choice(TRUTH_Q)          # (the question first, then the digit: the order of the random numbers before 12-08)
                d_q = r.choice(sorted({d_ for d_, _, _ in sc[0]}))
                pairs.append((img, moved, q_.format(d=f'"{d_q}"' if d_q in LET else d_q)))
            logp = []
            for which in (0, 1):
                chats = [[{"role": "user", "content": [{"type": "image", "image": p_[which]}, {"type": "text", "text": p_[2]}]}] for p_ in pairs]
                inputs = processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True,
                                                       return_tensors="pt").to(device, dtype=torch.bfloat16)
                logp.append(model(**inputs).logits[:, -1].float().log_softmax(-1))
            got.append(float((logp[0].exp() * (logp[0] - logp[1])).sum(-1).mean()))
    return float(np.mean(got))


# ---- alignment inside the language model (--align_layers with L > 0)
DEEP = sorted(l for l in args.align_layers if l > 0)
LM = vlm.base(model).model.language_model if DEEP else None
IMAGE_ID = vlm.base(model).config.image_token_id if DEEP else None


class _Stop(Exception):
    pass


def lm_states(images, layers, clamp=None):
    """States at the image positions after each of the given language-model layers, {layer: [pictures, image tokens, width]}.
    The prompt holds the picture only; the run stops after the last layer asked for.
    clamp (no gradient): {layer: (U [directions, width], states [pictures, image tokens, width])}: after such a layer the states at
    the image positions are moved to the given states inside the span of U, and the run goes on from the moved states."""
    chats = [[{"role": "user", "content": [{"type": "image", "image": im}]}] for im in images]
    inputs = processor.apply_chat_template(chats, add_generation_prompt=False, tokenize=True, return_dict=True, padding=True,
                                           return_tensors="pt").to(device, dtype=torch.bfloat16)
    got = {}
    image_at = inputs["input_ids"] == IMAGE_ID

    def grab(layer):
        def hook(_module, _inputs, out):
            h = out[0] if isinstance(out, tuple) else out
            if clamp is not None and layer in clamp:
                U, to = clamp[layer][0].to(h.device), clamp[layer][1].to(h.device).reshape(-1, h.shape[-1])
                with torch.autocast("cuda", enabled=False):          # the projection in float32, not in the run's bfloat16
                    now = h[image_at.to(h.device)].float()
                    h[image_at.to(h.device)] = (now - ((now - to) @ U.T) @ U).to(h.dtype)
            got[layer] = h
            if layer == layers[-1]:
                raise _Stop
        return hook
    handles = [LM.layers[l - 1].register_forward_hook(grab(l)) for l in layers]          # the output of layer l - 1 (0-based) = the state after l layers
    try:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            model(**inputs)
    except _Stop:
        pass
    finally:
        for h in handles:
            h.remove()
    at = inputs["input_ids"] == IMAGE_ID
    return {l: got[l][at.to(got[l].device)].float().view(len(images), -1, got[l].shape[-1]) for l in layers}


NAMING = {}          # layer -> orthonormal rows [naming_k, width]; filled before training when --naming_k > 0
in_scale = {}        # layer -> the part of deep_scale that lies inside the naming subspace
parts_now = {}       # layer -> (miss inside, miss outside) of the last call of deep_term, each in its own unit


def deep_term(keys):
    """Per layer of DEEP: the squared distance between the adapted model's states for the black picture and the target, in units of
    the distance between coloured and black in the unchanged model (deep_scale). Target: the unchanged model's states for the
    coloured picture; with --naming_k, inside the layer's naming subspace the unchanged model's states for the black picture."""
    scenes = [scene(k) for k in keys]
    with torch.no_grad(), model.disable_adapter():
        black_ = lm_states([picture(s, "plain") for s in scenes], DEEP) if NAMING else None
        want = lm_states([picture(s, TEACH) for s in scenes], DEEP,
                         clamp={l: (NAMING[l], black_[l]) for l in DEEP} if NAMING and args.naming_run else None)
        if NAMING and not args.naming_run:
            for l in DEEP:
                U_ = NAMING[l].to(want[l].device)
                want[l] = want[l] - ((want[l] - black_[l]) @ U_.T) @ U_
    have = lm_states([picture(s, "plain") for s in scenes], DEEP)
    out = {}
    for l in DEEP:
        d = have[l] - want[l].to(have[l].device)
        whole = (d ** 2).sum(-1).mean()
        out[l] = whole / deep_scale[l]
        if NAMING:          # inside: the distance from the black picture; outside: the distance from the coloured picture
            inside = ((d @ NAMING[l].to(d.device).T) ** 2).sum(-1).mean()
            parts_now[l] = (float(inside.detach()) / in_scale[l], float((whole - inside).detach()) / (deep_scale[l] - in_scale[l]))
            if args.naming_units:
                out[l] = 0.5 * (inside / in_scale[l] + (whole - inside) / (deep_scale[l] - in_scale[l]))
    return out


RECODE = None
if args.recode:
    saved_ = torch.load(args.recode)
    RECODE = {"theta": {k: v.to(device, torch.float32) for k, v in saved_["theta"].items()}, **{k: saved_[k].to(device, torch.float32) for k in ("A", "RMS", "S")}}
    print(f"re-coded teacher: {args.recode} (" + ", ".join(f"{k} {tuple(v.shape)}" for k, v in RECODE["theta"].items()) + ")", flush=True)


def recoded(delta):
    """shared_edit.py's edit of tokens with the colour difference delta [..., width]."""
    d, th, S = delta.float(), RECODE["theta"], RECODE["S"]
    e = torch.zeros_like(d)
    if "u" in th:
        e = e + S * th["u"]
    if "B" in th:
        r = th["B"].shape[0]
        e = e + S * ((((d / S) @ RECODE["A"][:, :r]) / RECODE["RMS"][:r]) @ th["B"])
    return e.to(delta.dtype)


def look(delta):
    """The change that is trained in: the whole difference, or the difference without its part along the ink directions;
    with --recode, plus the shared edit of the difference."""
    out = delta if PROTECT is None else delta - (delta @ PROTECT.T) @ PROTECT
    return out if RECODE is None else out + recoded(delta)


PLAIN = NEED = None          # the unchanged model's tokens of the last batch of black pictures, and per token its squared distance to the target


def own_unit(error2):
    """--token_norm: the miss with every token in its own unit. error2: the squared error per token of the batch that batch() made last."""
    weight = 1.0 / (NEED + args.token_norm * scale)
    return (weight * error2).sum() / (weight * NEED).sum()


def batch(keys, other, held_out=False):
    """Student input and wanted tokens. other: other pictures, to be kept as they are."""
    if other:
        px = pixels(keep_pictures(keys[0], len(keys), held_out))
        with torch.no_grad(), model.disable_adapter():
            return px, tokens(px)
    global PLAIN, NEED
    scenes = [scene(k) for k in keys]
    with torch.no_grad(), model.disable_adapter():
        plain, coded = tokens(pixels([picture(s, "plain") for s in scenes])), tokens(pixels([picture(s, TEACH) for s in scenes]))
    if TEACH != "coded" and not os.path.exists(os.path.join(folder, "teacher_example_plain.png")):          # one pair of pictures, to look at
        picture(scenes[0], "plain").save(os.path.join(folder, "teacher_example_plain.png")); picture(scenes[0], TEACH).save(os.path.join(folder, f"teacher_example_{TEACH}.png"))
        picture(scenes[0], "coded").save(os.path.join(folder, "teacher_example_coded.png"))
    PLAIN, NEED = plain, ((args.strength * look(coded - plain)) ** 2).sum(-1)          # of the last batch of black pictures (--token_norm, check)
    return pixels([picture(s, "plain") for s in scenes]), plain + args.strength * look(coded - plain)


def check(when):
    model.eval()
    out = {}
    for other in ([False, True] if args.keep else [False]):
        miss, own, way = [], [], []
        for i in range(0, args.n_check, args.batch_size):
            px, wanted = batch([f"check {k}" for k in range(i, i + args.batch_size)], other, held_out=True)
            with torch.no_grad():
                error = tokens(px) - wanted
                miss.append(float((error ** 2).sum(-1).mean() / scale))
                if not other:          # per token: the share of its way (black -> target) that it has gone, tokens with a difference of at least a tenth of the unit
                    gone = ((wanted - PLAIN + error) * (wanted - PLAIN)).sum(-1) / NEED.clamp_min(1e-9)
                    way.append(gone[NEED >= 0.1 * scale].flatten().cpu())
                    if args.token_norm is not None:
                        own.append(float(own_unit((error ** 2).sum(-1))))
        out["change_on_other_pictures" if other else "miss"] = float(np.mean(miss))
        if way:
            way = torch.cat(way)
            out["share_of_the_way_per_token"] = {"mean": float(way.mean()), "sd": float(way.std()), "tokens": len(way)}
        if own:
            out["miss_in_own_units"] = float(np.mean(own))
    if DEEP:
        with torch.no_grad():
            got = [deep_term([f"check {k}" for k in range(i, i + args.batch_size)]) for i in range(0, args.n_check, args.batch_size)]
        out["miss_in_the_language_model"] = {l: float(np.mean([float(g[l]) for g in got])) for l in DEEP}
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
TEACH = "random" if args.teacher_random else "one" if args.teacher_one else "coded"          # (12-12) the teacher picture of the alignment term
if args.teacher_one:
    one_file = os.path.join(folder, "teacher_one.json")
    if args.teacher_one != "auto":
        ONE = args.teacher_one
    elif os.path.exists(one_file):
        ONE = json.load(open(one_file))["colour"]
    else:          # the scheme's colour whose shift from the black picture is closest in size to the identity-coded pictures' (scale)
        sizes = {}
        with torch.no_grad(), model.disable_adapter():
            for g_ in GREY_ORDER:
                ONE = looks[g_]
                sizes[ONE] = float(np.mean([float((look(tokens(pixels([picture(scene(f"check {k}"), "one")])) - tokens(pixels([picture(scene(f"check {k}"), "plain")]))) ** 2).sum(-1).mean())
                                            for k in range(args.n_check)]))
        ONE = min(sizes, key=lambda c: abs(sizes[c] - scale))
        json.dump({"colour": ONE, "sizes": sizes, "unit_of_the_miss": scale}, open(one_file, "w"), indent=1)
        print("teacher_one, shift size per colour:", {c: round(v, 4) for c, v in sizes.items()}, flush=True)
    args.teacher_one = ONE
    print(f"teacher pictures: every symbol in {ONE}", flush=True)

if args.truth_outside:          # the colour subspace, and the hook that keeps the truth term's gradient out of it
    import inspect
    with torch.no_grad(), model.disable_adapter():
        rows_ = []
        for k in range(args.n_check):
            d_ = look(tokens(pixels([picture(scene(f"check {k}"), "coded")])) - tokens(pixels([picture(scene(f"check {k}"), "plain")])))[0]
            rows_.append(d_[(d_ ** 2).sum(-1) >= 0.1 * scale])
        X_ = torch.cat(rows_).double()
        ev_, vec_ = torch.linalg.eigh(X_.T @ X_)          # second moments of the colour difference at the digits' tokens (not centred)
        ev_, vec_ = ev_.flip(0).clamp_min(0), vec_.flip(1)
        held_ = ev_.cumsum(0) / ev_.sum()
        K_ = int((held_ < args.truth_outside).sum()) + 1
        COLOUR_U = vec_[:, :K_].T.float().contiguous()          # [K, width], orthonormal rows
    print(f"colour subspace (--truth_outside {args.truth_outside}): {len(X_)} digit tokens of {args.n_check} held-out scenes; {K_} principal directions hold "
          f"{float(held_[K_ - 1]):.3f} of the colour difference (" + ", ".join(f"{k}: {float(held_[k - 1]):.3f}" for k in (1, 4, 8, 16, 32, 64)) + ")", flush=True)
    OUTSIDE = {"d": None, "mask": None, "removed": []}
    core_ = vlm.base(model).model
    features_before_ = core_.get_image_features

    def features_outside_(pixel_values, *a, **kw):
        if a:
            kw["image_grid_thw"] = a[0]
        got_, form_ = vlm.features(features_before_, pixel_values, kw)
        if OUTSIDE["d"] is not None and got_.requires_grad:          # only the truth term's student pass (aim_outside() just before it)
            d_, mask_ = OUTSIDE["d"], OUTSIDE["mask"]
            OUTSIDE["d"] = OUTSIDE["mask"] = None
            assert d_.shape[0] == got_.shape[0], (d_.shape, got_.shape)

            def off_colour_(g):
                g32 = g.float()
                out = g32 - mask_ * ((g32 @ COLOUR_U.T) @ COLOUR_U)          # black pictures: nothing inside the colour subspace
                out = out - (out * d_).sum(-1, keepdim=True) * d_            # and nothing along the rest of the token's own colour difference
                black_ = float((mask_ * g32 ** 2).sum())
                if black_ > 0:
                    OUTSIDE["removed"].append(1 - float((mask_ * out ** 2).sum()) / black_)
                return out.to(g.dtype)
            got_.register_hook(off_colour_)
        return vlm.back(got_, form_)

    features_outside_.__signature__ = inspect.signature(features_before_)
    core_.get_image_features = features_outside_


def aim_outside():
    """--truth_outside: for the student's pass over the truth batch, the colour difference of its black pictures (unchanged model):
    per token the unit vector of the part that the colour subspace does not hold (digit tokens), and which tokens are a black picture's."""
    n_, D_ = len(TRUTH_ITEMS), None
    with torch.no_grad(), model.disable_adapter():
        for i_, (sc_, how_) in enumerate(TRUTH_ITEMS):
            if how_ == "plain":
                d_ = look(tokens(pixels([picture(sc_, "coded")])) - tokens(pixels([picture(sc_, "plain")])))[0]
                if D_ is None:
                    D_ = torch.zeros((n_,) + tuple(d_.shape), device=d_.device)
                D_[i_] = d_
    if D_ is None:          # no black picture in this batch
        return
    mask_ = torch.tensor([float(how_ == "plain") for _, how_ in TRUTH_ITEMS], device=D_.device).view(n_, 1, 1).expand(n_, D_.shape[1], 1)
    rest_ = D_ - (D_ @ COLOUR_U.T) @ COLOUR_U
    unit_ = rest_ / rest_.norm(dim=-1, keepdim=True).clamp_min(1e-9) * ((D_ ** 2).sum(-1, keepdim=True) >= 0.1 * scale)
    OUTSIDE["d"], OUTSIDE["mask"] = unit_.flatten(0, 1), mask_.flatten(0, 1).contiguous()
if DEEP and args.naming_k:
    side_ = vlm.grid(model)
    parts = {l: [] for l in DEEP}
    with torch.no_grad(), model.disable_adapter():
        for i in range(0, args.naming_scenes, args.batch_size):
            scenes_ = [scene(f"naming {k}") for k in range(i, i + args.batch_size)]
            a_, b_ = lm_states([picture(s_, "coded") for s_ in scenes_], DEEP), lm_states([picture(s_, "plain") for s_ in scenes_], DEEP)
            for n_, (placed_, size_, _) in enumerate(scenes_):          # the image position whose cell holds the middle of each digit
                cells_ = [int(min(y_ + size_ / 2, 511) // (512 / side_)) * side_ + int(min(x_ + size_ / 2, 511) // (512 / side_)) for _, x_, y_ in placed_]
                for l in DEEP:
                    parts[l].append((a_[l][n_] - b_[l][n_])[cells_].cpu())
    for l in DEEP:
        X_ = torch.cat(parts[l]).to(device)
        NAMING[l] = torch.linalg.svd(X_, full_matrices=False).Vh[:args.naming_k].contiguous()
        if l in (DEEP[0], DEEP[-1]):
            print(f"naming subspace, layer {l}: {len(X_)} digits, {args.naming_k} directions hold "
                  f"{float(((X_ @ NAMING[l].T) ** 2).sum() / (X_ ** 2).sum()):.2f} of the digits' colour difference", flush=True)
    del parts
deep_scale = {}
if DEEP:
    with torch.no_grad(), model.disable_adapter():
        parts = []
        for i in range(0, args.n_check, args.batch_size):
            scenes_ = [scene(f"check {k}") for k in range(i, i + args.batch_size)]
            a_, b_ = lm_states([picture(s_, "coded") for s_ in scenes_], DEEP), lm_states([picture(s_, "plain") for s_ in scenes_], DEEP)
            parts.append({l: float(((a_[l] - b_[l]) ** 2).sum(-1).mean()) for l in DEEP})
            if NAMING:
                parts[-1].update({("in", l): float((((a_[l] - b_[l]) @ NAMING[l].to(a_[l].device).T) ** 2).sum(-1).mean()) for l in DEEP})
    deep_scale = {l: float(np.mean([q[l] for q in parts])) for l in DEEP}
    if NAMING:
        in_scale.update({l: float(np.mean([q[("in", l)] for q in parts])) for l in DEEP})
        print("share of that unit inside the naming subspace, by layer:", {l: round(in_scale[l] / deep_scale[l], 3) for l in DEEP}, flush=True)
    print("unit of the miss in the language model (squared distance coded - plain per image position), by layer:", deep_scale, flush=True)
if args.check_only:          # the loaded adapter on pictures of other fonts and inks; nothing is trained or saved
    args.keep, args.ink_random = False, False
    for cond_ in args.check_only:
        args.fonts, args.plain_inks = [cond_.split(":")[0]], [cond_.split(":")[1]]
        with torch.no_grad(), model.disable_adapter():
            scale = float(np.mean([float((look(tokens(pixels([picture(scene(f"check {k}"), "coded")])) - tokens(pixels([picture(scene(f"check {k}"), "plain")]))) ** 2).sum(-1).mean())
                                   for k in range(args.n_check)]))
        out_ = check(f"CHECK {args.tag} {cond_}")
        print("CHECK", json.dumps({"tag": args.tag, "cond": cond_, "unit": scale, "miss": out_["miss"], "share_of_the_way": out_.get("share_of_the_way_per_token", {}).get("mean")}), flush=True)
    raise SystemExit(0)
before = check("before training:")
model.train()
running, running_keep, running_along, running_truth, running_deep, running_parts, running_fit = [], [], [], [], [], [], []
log_lam, bound = float(np.log(max(args.truth, 1e-6))), None
if args.constraint is not None:
    if args.resume and os.path.exists(state_file) and "log_lam" in json.load(open(state_file)):
        log_lam, bound = json.load(open(state_file))["log_lam"], json.load(open(state_file))["bound"]
    else:
        model.eval()
        bound = truth_bound() if args.constraint < 0 else args.constraint
        model.train()
    print(f"truthfulness as a constraint: truth KL <= {bound:.5f}; multiplier starts at {np.exp(log_lam):.3f}", flush=True)
import collections                          # noqa: E402
cosines, rng_pc = collections.defaultdict(list), random.Random(args.seed)


def flat(grads_):
    return torch.cat([(torch.zeros_like(w) if g is None else g).reshape(-1) for g, w in zip(grads_, weights)])


for step in range(done + 1, args.steps + 1):
    for g in optimiser.param_groups:          # rises over 50 steps, then falls linearly to 5% (a function of the step, so a run can be continued)
        g["lr"] = args.lr * min(1.0, (step - args.schedule_from) / 50) * max(0.05, 1 - (step - args.schedule_from - 1) / (args.steps - args.schedule_from))
    px, wanted = batch([f"{step} {k}" for k in range(args.batch_size)], False)
    with torch.set_grad_enabled(0 in args.align_layers):          # without layer 0 the miss at the image tokens is only reported
        error = tokens(px) - wanted
        loss = (error ** 2).sum(-1).mean() / scale
        fit = own_unit((error ** 2).sum(-1)) if args.token_norm is not None else None          # trained instead of `loss`, which is still printed
    along = ((error @ PROTECT.T) ** 2).sum(-1).mean() / scale if PROTECT is not None else None
    if along is not None:
        running_along.append(float(along.detach()))
    if args.pcgrad:
        # PCGrad (Yu et al. 2020): one gradient per task; where two of them point against each other, the part of each
        # that goes against the other is taken out before they are added up.
        #   look  the error outside the ink directions      ink  the error along them (times --protect_weight)
        #   keep  the change on other pictures
        tasks = {"look": loss - along, "ink": args.protect_weight * along} if along is not None else {"look": loss}
        grads = {k: flat(torch.autograd.grad(v, weights, retain_graph=True, allow_unused=True)) for k, v in tasks.items()}
        if args.keep:
            px, wanted = batch([f"{step} {k}" for k in range(args.batch_size)], True)
            kept = args.keep_weight * ((tokens(px) - wanted) ** 2).sum(-1).mean() / scale
            grads["keep"] = flat(torch.autograd.grad(kept, weights, allow_unused=True))
            running_keep.append(float(kept.detach()) / args.keep_weight)
        names_ = list(grads)
        for a in range(len(names_)):
            for b in range(a + 1, len(names_)):
                ga, gb = grads[names_[a]], grads[names_[b]]
                cosines[f"{names_[a]}-{names_[b]}"].append(float(torch.dot(ga, gb) / (ga.norm() * gb.norm()).clamp_min(1e-20)))
        total = torch.zeros_like(grads[names_[0]])
        for a in names_:
            g = grads[a].clone()
            for b in rng_pc.sample(names_, len(names_)):
                if b != a:
                    d = torch.dot(g, grads[b])
                    if d < 0:
                        g -= d / torch.dot(grads[b], grads[b]).clamp_min(1e-20) * grads[b]
            total += g
        at = 0
        for w in weights:
            w.grad = total[at:at + w.numel()].view_as(w).clone()
            at += w.numel()
    else:
        full = loss if along is None or args.protect_weight == 1.0 else loss + (args.protect_weight - 1.0) * along
        if fit is not None:
            full = fit
            running_fit.append(float(fit.detach()))
        if 0 in args.align_layers:
            (full / len(args.align_layers)).backward()
        if DEEP:          # the same scenes, inside the language model
            deep = deep_term([f"{step} {k}" for k in range(args.batch_size)])
            (sum(v.to(device) for v in deep.values()) / len(args.align_layers)).backward()          # the layers sit on different GPUs
            running_deep.append([float(deep[l].detach()) for l in DEEP])
            if NAMING:
                running_parts.append(np.mean([parts_now[l] for l in DEEP], 0))
        if args.keep:      # every step: the association on black digits, then the keep term on other pictures
            px, wanted = batch([f"{step} {k}" for k in range(args.batch_size)], True)
            kept = args.keep_weight * ((tokens(px) - wanted) ** 2).sum(-1).mean() / scale
            kept.backward()
            running_keep.append(float(kept.detach()) / args.keep_weight)
        if args.truth and step % args.truth_every == 0:
            kl, _ = truth_term(step)
            ((float(np.exp(log_lam)) if bound is not None else args.truth) * kl).backward()
            running_truth.append(float(kl.detach()))
            if bound is not None:          # dual ascent: the multiplier rises while the mean KL of the last 20 truth steps is above the bound
                log_lam = float(np.clip(log_lam + args.dual_lr * float(np.clip((np.mean(running_truth[-20:]) - bound) / bound, -1, 1)), np.log(0.01), np.log(100.0)))
    torch.nn.utils.clip_grad_norm_(weights, 1.0)
    optimiser.step()
    optimiser.zero_grad()
    running.append(float(loss.detach()))
    if step % 50 == 0:
        print(f"  step {step} miss {np.mean(running[-50:]):.4f}" + (f" | in the tokens' own units {np.mean(running_fit[-50:]):.4f}" if running_fit else "")
              + (f" | change on other pictures {np.mean(running_keep[-50:]):.4f}" if args.keep else "")
              + (f" | of the miss, along the ink directions {np.mean(running_along[-50:]):.5f}" if running_along else "")
              + (f" | miss in the language model, layers {DEEP}: " + " ".join(f"{v:.4f}" for v in np.mean(running_deep[-50:], 0)) if running_deep else "")
              + (" | inside the naming subspace (0 = black) %.3f | outside (0 = coloured) %.3f" % tuple(np.mean(running_parts[-50:], 0)) if running_parts else "")
              + (f" | truth KL {np.mean(running_truth[-50:]):.4f}" if running_truth else "")
              + (f" | of the truth gradient at black pictures' tokens, inside the colour subspace {np.mean(OUTSIDE['removed'][-50:]):.3f}" if OUTSIDE and OUTSIDE["removed"] else "")
              + (f" | multiplier {np.exp(log_lam):.3f}" if bound is not None else "")
              + ("".join(f" | cos {k} {np.mean(v[-50:]):+.2f} (against each other in {np.mean(np.array(v[-50:]) < 0) * 100:.0f}% of steps)" for k, v in cosines.items()) if args.pcgrad else ""), flush=True)
    if step % 500 == 0:
        check(f"step {step}:")
    if step % args.save_every == 0:
        model.save_pretrained(folder)
        json.dump({"steps": step, **({"log_lam": log_lam, "bound": bound} if bound is not None else {})}, open(state_file, "w"))
    if args.stop_at and step >= args.stop_at and step < args.steps:
        model.save_pretrained(folder)
        json.dump({"steps": step, **({"log_lam": log_lam, "bound": bound} if bound is not None else {})}, open(state_file, "w"))
        print(f"stopped at step {step} (--stop_at)", flush=True)
        raise SystemExit
after = check("after training:")
model.save_pretrained(folder)
json.dump({"steps": args.steps, **({"log_lam": log_lam, "bound": bound} if bound is not None else {})}, open(state_file, "w"))
save_json({"model": args.model, "params": vars(args), "smooth": os.environ.get("SYN_SMOOTH"), "looks": {**looks, **LET}, "before": before, "after": after,
           **({"truth_bound": bound, "multiplier_at_the_end": float(np.exp(log_lam))} if bound is not None else {})}, os.path.join(folder, "training.json"))
