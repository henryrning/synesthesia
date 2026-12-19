"""The benchmark: tasks on pictures of block digits (or letters, --set letters), all drawn in black.

A picture shows many small digits of two kinds: the target digit and the background digit. The answer depends on WHERE the
target digits are, so they have to be told from the background digits and seen together (the classic embedded-figures test of
synesthesia, Ramachandran & Hubbard 2001: a few 2s forming a triangle in a field of 5s).

  figure   the targets lie on the points of a figure; which one: square, triangle, diamond, cross          chance 25%
  odd      a single target among the background digits; in which quadrant of the image is it               chance 25%
  count    3 to 8 targets among the background digits; how many                                            chance 16.7%
  path     hidden-path tracing on a grid: a path of targets leads from the start S (left) to one of three
           exits A, B, C (right); the other two exits have dead-end pieces. Which exit is reached          chance 33.3%
  shift    TWO pictures of the same 9 x 9 grid: a group of targets (the outline of one of the four figures) has moved by
           two cells, nothing else changes; in which direction: up, down, left, right                      chance 25%
           (after the apparent-motion displays of Ramachandran & Azoulai 2006 and Kim, Blake & Palmeri 2006)
  inout    9 x 9 grid: the targets form the outline of a 5 x 5 square and ONE more target stands alone, in the middle of
           the square or outside it, in both cases with exactly one cell between it and the outline: inside or outside
           (neither the place of the single target nor that of the square says anything about the answer)  chance 50%
  compose  9 x 9 grid of three kinds of symbols: the targets form the outline of a 5 x 5 square and 5 to 7 symbols of a third
           kind stand in single cells, 0 to 4 of them inside the square; how many are inside                chance 20%
  trail    9 x 9 grid of one background digit in which the way points 1, 2, 3 and 4 stand in single cells; the route goes in
           straight lines from the 1 to the 2, to the 3, to the 4; how often does it cross itself: 0 or 1   chance 50%
  tally    7 x 7 grid whose rows carry the letters A to G at both sides; every row holds some targets, one row holds the
           most and at least one other row holds one fewer; which row has the most                         chance 14.3%

Digit pairs (--role_mix): the digits 1-9 fall into a pattern class (looks.PATTERN: 3, 7, 1, 9) and a background class
(5, 2, 8, 4, 6). Every digit is the target in some items and the background in others, but a pattern-class digit is the
target in most of its items and a background-class digit is the background in most of its. Default 60 / 20 / 10 / 10:
shares of items with (pattern target, background-class background), the reverse, both pattern, both background.

The form in use (data/tasks/, jobs/tasks.sbatch): five tasks - figure, path, compose, trail, tally - each answer read from
the reply that the model writes (free_read.py); nothing is read from scores of candidate answers. count, inout5 and pathopen
(path --no_dead_ends) are the tasks of the earlier set (results of 2026-12-09 and 2026-12-12 in README.md).
  figure --open --figures square triangle diamond cross circle rectangle --figure_variants rectangle=r31 diamond=dfill13 --figures_name 6h
                           free response: "What shape do the 2s form? Answer with one word." Six shapes in equal shares: the four of
                           the published embedded-figures test (square, rectangle, triangle, diamond) and cross, circle; only the
                           shape's own word counts. The rectangle and the diamond in the drawings chosen on 2026-12-09 (VARIANTS).
  path --grid 7            the path with a dead-end piece of 2 to 4 cells at each of the other two exits                  chance 33.3%
  compose --grid 9         free response: "How many 7s are inside it? Answer with a number." The counted kind is drawn per item from
                           the symbols that are neither the target nor the background (letters: from those with another colour
                           in let14_syn). --compose_inside 0 4, --compose_total 5 7
  trail --grid 9           free response: "How many times does your route cross itself? Answer with a number." Digits only: the
                           way points are the digits 1 to 4 (--trail_points), the background is one digit above 4, drawn per item.
                           Way points at least 2.5 cells apart; a crossing lies in the middle 60% of both lines
  tally --grid 7           one letter. The row with the most targets holds 4 to 6 (--tally_top); every other row holds at
                           least one target and fewer, one of them exactly one fewer. With --set letters the rows carry the
                           numbers 1 to 7 (the letter pairs hold D, E and F) and the answer is one number
  count                    (earlier set) free response: any number can be answered.
  inout --inout_sides      (earlier set) five answers: the single target is inside the square, or above, below, left or right of it      chance 20%
  path --no_dead_ends      (earlier set, pathopen) only the path itself is made of targets (no dead-end pieces at the other two exits)
  --answer_only            every question ends with "Reply with the answer only, without any explanation."
  --figures A B ...        figure: the shapes of the items (keys of POINTS). Without it the four shapes of the earlier formats.
  --set letters            the symbols are letters instead of digits: pairs of similar letters (--letter_pairs; both orders of
                           each pair, the ordered pairs in turn, four items each round), drawn in DejaVu Sans Bold. In the
                           question a letter stands in quotation marks ('Most of them are "d"s and some are "b"s'). Letters have
                           no classes, so --role_mix does not apply.

Picture versions of the same item:
  plain            every digit black: the TEST picture
  --schemes NAME   the digit -> look mapping NAME of looks.py drawn into the picture (what a code could give at best);
                   pool<r>: colours by ROLE - the targets one colour, the background another, the pair of colours set by the
                   item's number (colour_pool.py). Used to screen colours for a mapping
                   pair_<rrggbb>_<rrggbb>: colours by role with ONE fixed pair - every target in the first colour, every
                   background symbol in the second (pair_ff0000_008000: red among green; pair_000000_dcdcdc: black among
                   light grey). Used to find out what separates the targets for a model: hue, or lightness
  --targets_only   only the target digits (what the model can do when nothing is in the way)

How a picture is drawn (512 x 512, white page). The values in use are the defaults unless noted:
  --symbols 48         size of a symbol in pixels (tried for the figure task: 36, 48, 64)
  --n_symbols 48       figure, odd, count: symbols in the picture (figure: 6 to 13 targets, the rest background; about 32 to 42
                       background symbols find room)
  --n_background N     figure: exactly N background symbols instead (tried: 10, 20, 30)
  --apart 1.25         least distance between two symbols, in symbol sizes
  --step 2.2           figure: distance between neighbouring points of the shape, in symbol sizes
  --font seg           digits: seg = block digits of seven strokes; sans, mono, school, schoolit, thin = a font of
                       scene_lib.FONT_FILES. Letters are always drawn in DejaVu Sans Bold (sans)
  SYN_SMOOTH=4         (environment) soft, anti-aliased stroke edges; 1 = hard pixel edges (tried: 1, 2, 4)
  --figure_variants    figure: another drawing of a shape (VARIANTS)
The names of the result files hold the task, the set, the shape set, the scheme and --label only: a run with another
symbol count, font or SYN_SMOOTH needs a --figures_name or --label of its own.

Scoring: figure, odd, count, shift, compose, trail, tally: the reply is generated and the last answer word in it counts. path, inout: forced choice
(--choice): the option whose first token is the most likely first token of the reply; the scores of the options are saved so
that the model's preference for one option (a letter; "inside") can be taken out. With --answer_only (the form in use)
nothing is read from scores: free_read.py judges the generated reply.

--model export   writes the items and their pictures (data/README.md) instead of running a model; OUT = the folder (default export).
With SYN_ADAPTER / SYN_TAG set, the trained vision adapter is folded into the model first (results in their own folder).

Output: results/<model>/embedded/<name>_s<symbol>.jsonl and embedded_<name>.json
        name = [<task>_]<set>_<scattered|grid>[_shapes<n>][_open][_sides][_<scheme>][_targets_only]<label>
               (_shapes<n>: --figures with n shapes, or _shapes<--figures_name>; _open: path --no_dead_ends; _sides: inout --inout_sides;
                _p<n>: trail with --trail_points n other than 4)
"""
import argparse
import itertools
import json
import os
import re

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import colour_pool
import colour_text
import looks
from common import FONT_BOLD, out_dir, save_json
from scene_lib import Scenes

FIGURES = ["square", "triangle", "diamond", "cross"]
POINTS = {"triangle": [(0, 0), (-0.5, 1), (0.5, 1), (-1, 2), (0, 2), (1, 2)],          # in units of --step symbol sizes
          "square": [(-1, 0), (0, 0), (1, 0), (-1, 1), (1, 1), (-1, 2), (0, 2), (1, 2)],
          "diamond": [(0, 0), (-0.5, 0.5), (0.5, 0.5), (-1, 1), (1, 1), (-0.5, 1.5), (0.5, 1.5), (0, 2)],
          "cross": [(0, 0), (0, 1), (0, 2), (-1, 1), (1, 1), (0, 0.5), (0, 1.5), (-0.5, 1), (0.5, 1)]}
# Three more shapes for the figure task (--figures), in units of --step: circle, radius 1.25, 10 points | rectangle, 3 wide and
# 1.5 high, 10 points (four along each long side, one in the middle of each short side) | heart (10 points). Least distance
# between two points: 0.70 step (cross: 0.5). The rectangle is one of the four shapes of the published embedded-figures test
# (square, rectangle, triangle, diamond: Ramachandran & Hubbard 2001; Ward et al. 2010).
def _ring(n, radius, turn=-90.0):
    return [(radius * float(np.cos(np.radians(turn + 360.0 * k / n))), radius * float(np.sin(np.radians(turn + 360.0 * k / n)))) for k in range(n)]


POINTS.update({"circle": _ring(10, 1.25), "rectangle": [(x, y) for y in (0, 1.5) for x in range(4)] + [(0, 0.75), (3, 0.75)],
               "heart": [(0, 2.2), (-0.6, 1.6), (0.6, 1.6), (-1.15, 0.95), (1.15, 0.95), (-1.3, 0.25), (1.3, 0.25), (-0.7, -0.2), (0.7, -0.2), (0, 0.3)]})



# Other drawings of the rectangle and the diamond (--figure_variants <shape>=<drawing>; the drawings of POINTS stay the default). With the
# drawings above three of four models never named the two shapes even when ONLY the targets were shown (mean accuracy rectangle 7.1%, diamond 4.3%).
#   rectangle  outline: r31 3 x 1, 8 points | r41 4 x 1, 10 | r4075 4 x 0.75, 10 | r415 4 x 1.5, 12 (a point on each short side)
#              filled:  r415f 4 x 1.5, 15 points | r315f 3 x 1.5, 12
#   diamond    outline: d12 3 x 3, 12 points | dtall8 2 x 3, 8 | dtall12 2.4 x 3.6, 12
#              filled:  dfill13 3 x 3, the 13 points of a square grid (0.75 step) with |column| + |row| <= 2 | dfill9 2.4 x 2.4, rows of 1 2 3 2 1
# Rule (set before the runs): per shape the drawing with the highest accuracy when only the targets are shown, mean of the four models.
# Data: digits, 33 dev items per shape, generated replies, Qwen3.6-27B / Ministral-3-14B / Phi-4-reasoning-vision-15B / Gemma 4 31B (2026-12-09):
#   rectangle  r31 34.1 (6 / 33 / 0 / 97) | r4075 31.1 | r41 30.3 | r415f 25.0 | r415 22.7 | r315f 11.4       -> r31
#   diamond    dfill13 31.8 (6 / 15 / 6 / 100) | dfill9 25.8 | dtall12 22.0 | dtall8 15.9 | d12 10.6            -> dfill13
def _diamond(w, h, between):
    c = [(0.0, 0.0), (w / 2, h / 2), (0.0, float(h)), (-w / 2, h / 2)]
    return [(c[k][0] + (c[(k + 1) % 4][0] - c[k][0]) * j / (between + 1), c[k][1] + (c[(k + 1) % 4][1] - c[k][1]) * j / (between + 1)) for k in range(4) for j in range(between + 1)]


VARIANTS = {"rectangle": {"r31": [(x, y) for y in (0, 1) for x in range(4)], "r41": [(x, y) for y in (0, 1) for x in range(5)],
                          "r4075": [(x, y) for y in (0, 0.75) for x in range(5)],
                          "r415": [(x, y) for y in (0, 1.5) for x in range(5)] + [(0, 0.75), (4, 0.75)],
                          "r415f": [(x, y) for y in (0, 0.75, 1.5) for x in range(5)], "r315f": [(x, y) for y in (0, 0.75, 1.5) for x in range(4)]},
            "diamond": {"d12": _diamond(3, 3, 2), "dtall8": _diamond(2, 3, 1), "dtall12": _diamond(2.4, 3.6, 2),
                        "dfill13": [(0.75 * i, 0.75 * j) for i in range(-2, 3) for j in range(-2, 3) if abs(i) + abs(j) <= 2],
                        "dfill9": [(0.6 * i, 0.6 * j) for i in range(-2, 3) for j in range(-2, 3) if abs(i) + abs(j) <= 2 and (i + j) % 2 == 0]}}
QUADRANTS = ["top-left", "top-right", "bottom-left", "bottom-right"]
COUNTS = ["3", "4", "5", "6", "7", "8"]
EXITS = ["A", "B", "C"]
ANSWERS_OF = {"figure": FIGURES, "odd": QUADRANTS, "count": COUNTS, "path": EXITS, "shift": ["up", "down", "left", "right"], "inout": ["inside", "outside"],
              "compose": None, "trail": None, "tally": None}          # the answers of these three follow from the options (set below)
GRID_TASKS = ("path", "shift", "inout", "compose", "trail", "tally")
PLACED_TASKS = ("compose", "trail")          # symbols of further kinds stand in single cells of the grid (item["placed"])
QUESTIONS = {
    "figure": "The image shows many small symbols. Most of them are {d}s and some are {t}s. What figure do the {t}s form? "
              "Answer with one of: square, triangle, diamond, cross.",
    "odd": "The image shows many small symbols. All of them are {d}s except one, which is a {t}. In which quadrant of the image is "
           "the {t}? Answer with one of: top-left, top-right, bottom-left, bottom-right.",
    "count": "The image shows many small symbols. Most of them are {d}s and a few are {t}s. How many {t}s are there? Answer with a number.",
    "path": "The image shows a grid of small symbols, {t}s and {d}s. The letter S on the left marks the start, and the letters A, B and C "
            "on the right mark three exits. Start at S and step only along {t}s, moving left, right, up or down (never diagonally). "
            "Which exit do you reach? Answer with one letter only: A, B or C.",
    "shift": "The two images show the same grid of small symbols at two moments. Most of the symbols are {d}s and some are {t}s. From the "
             "first image to the second, the group of {t}s has moved. In which direction did it move? Answer with one of: up, down, left, right.",
    "inout": "The image shows a grid of small symbols. Most of them are {d}s and some are {t}s. The {t}s form the outline of a square, and "
             "there is one more {t} that is not part of the outline. Is this single {t} inside the square or outside it? "
             "Answer with one word: inside or outside.",
    "compose": "The image shows a grid of small symbols. Most of them are {d}s, and some are {t}s and {q}s. The {t}s form the outline of a square. "
               "How many {q}s are inside it? Answer with a number."}          # trail and tally: written below, from the options
INOUT_SIDES = ("The image shows a grid of small symbols. Most of them are {d}s and some are {t}s. The {t}s form the outline of a square, and "
               "there is one more {t} that is not part of the outline. Where is this single {t}: inside the square, above it, below it, "
               "to the left of it or to the right of it? Answer with one of: inside, above, below, left, right.")
SIDES5 = ["inside", "above", "below", "left", "right"]
OPTIONS_SENTENCE = "Answer with one of: square, triangle, diamond, cross."

p = argparse.ArgumentParser()
p.add_argument("--model", required=True, help="a model id, or 'export' to write the items and their pictures")
p.add_argument("--task", choices=list(ANSWERS_OF), default="figure")
p.add_argument("--symbols", type=int, nargs="+", default=[36, 48], help="symbol sizes in pixels; each is run on the same items")
p.add_argument("--n_items", type=int, default=400)
p.add_argument("--role_mix", type=float, nargs=4, default=[60, 20, 10, 10], metavar=("PB", "BP", "PP", "BB"),
               help="shares of items (any unit) whose (target / background) digits are (pattern class / background class), "
                    "(background / pattern), (pattern / pattern), (background / background)")
p.add_argument("--set", choices=["digits9", "letters"], default="digits9", help="the symbols: the digits 1-9, or pairs of similar letters")
p.add_argument("--letter_pairs", nargs="+", default=["b/d", "p/q", "b/p", "d/q", "n/u", "M/W", "E/F", "O/Q", "P/R", "I/T", "D/O"],
               help="--set letters: the pairs, each used in both orders. Default: the same strokes in another arrangement (b/d p/q b/p d/q "
                    "n/u M/W) and one stroke more (E/F O/Q P/R I/T D/O). C/G is left out: C is an exit letter of the path task")
p.add_argument("--figures", nargs="+", default=None, help="figure: the shapes of the items (keys of POINTS); default square triangle diamond cross (the earlier formats)")
p.add_argument("--figure_variants", nargs="+", default=[], metavar="SHAPE=DRAWING",
               help="figure, with --figures: another drawing of a shape (VARIANTS), e.g. rectangle=r31 diamond=dfill13; the shape's name and "
                    "answer stay. Needs --figures_name")
p.add_argument("--figures_name", default=None, help="figure: a name for the shape set, used in the names of the result files in place of the number of shapes")
p.add_argument("--open", action="store_true", help="figure: free response ('What shape do the 2s form? Answer with one word.')")
p.add_argument("--inout_sides", action="store_true", help="inout: five answers (inside, above, below, left, right)")
p.add_argument("--no_dead_ends", action="store_true", help="path: no dead-end pieces at the other two exits")
p.add_argument("--compose_inside", type=int, nargs=2, default=[0, 4], help="compose: the answers = how many of the counted kind stand inside the square (from, to), in equal shares")
p.add_argument("--compose_total", type=int, nargs=2, default=[5, 7], help="compose: how many of the counted kind the picture holds (from, to), drawn independently of the answer")
p.add_argument("--trail_points", type=int, default=4, help="trail: the way points are the digits 1 ... n; with 4 the route crosses itself 0 or 1 times, with 5 up to 3 times")
p.add_argument("--tally_top", type=int, nargs=2, default=[4, 6],
               help="tally: smallest and largest number of targets in the row that has the most (the other rows hold 1 .. top - 1)")
p.add_argument("--answer_only", action="store_true", help="add 'Reply with the answer only, without any explanation.' to every question")
p.add_argument("--schemes", nargs="+", default=None,
               help="mappings of looks.py drawn into the picture, or pool<r> (colours by role, colour_pool.py); each run on the same items")
p.add_argument("--targets_only", action="store_true", help="only the target digits are drawn")
p.add_argument("--choice", action="store_true", help="forced choice by the first reply token (see the top of the file); used for path and inout")
p.add_argument("--direct", action="store_true",
               help="add 'Reply with the answer only, without any explanation.' to the question (not for path, whose question "
                    "already asks for one letter only). For models that otherwise reason at length and run out of tokens "
                    "before they answer (Qwen3.8 with thinking switched off)")
p.add_argument("--n_symbols", type=int, default=48, help="figure, odd, count: digits in the picture")
p.add_argument("--n_background", type=int, default=None,
               help="figure: exactly this many background digits (the picture then holds the shape's targets + this many); default: --n_symbols in all")
p.add_argument("--font", default="seg", help="digits: seg (block digits of seven strokes) or a font of scene_lib.FONT_FILES (sans, mono, school, schoolit, thin)")
p.add_argument("--apart", type=float, default=1.25, help="figure, odd, count: least distance between digits, in symbol sizes")
p.add_argument("--step", type=float, default=2.2, help="figure: distance between neighbouring points of the figure, in symbol sizes")
p.add_argument("--grid", type=int, default=None, help="grid tasks: the grid is --grid x --grid symbols (default: path and tally 7, the others 9)")
p.add_argument("--jitter", type=int, default=3, help="path, shift, inout: every digit is moved by up to this many pixels")
p.add_argument("--label", default="", help="added to the names of the result files (e.g. _v2t test items, _v2d dev items)")
p.add_argument("--split", default="test", help="--model export: name of the split written (give --seed 0 for test, 1 for dev)")
p.add_argument("--max_new_tokens", type=int, default=400, help="room for models that reason before they answer; with --thinking: the thinking budget")
p.add_argument("--first", type=int, default=None, help="run only the first N items of the set (the thinking runs: the first 100 of the 200 / 264 items)")
p.add_argument("--thinking", action="store_true",
               help="leave the model's own thinking on (Qwen3.5 and later; the default switches it off). --max_new_tokens is then the thinking budget: "
                    "a reply whose thinking has not ended by then gets its thinking closed there and the model gives its answer (up to 24 more "
                    "tokens); the saved reply marks this with [budget]. The answer is read from the text after the thinking. Give the run a --label")
p.add_argument("--prefill", default=None, choices=["P", "Q", "S"],
               help="with --thinking: the thinking is started with a first-person sentence and the model continues it (PREFILLS). P: 'I pick out "
                    "only the <target>s and write down where each of them is, once. ...' ending on the opened list 'The <target>s are at:'. "
                    "Q: P with the symbols the question asks about (compose: the square's kind and the counted kind; trail: the four way "
                    "points; any other task: P). S: the instruction of P without the opened list")
p.add_argument("--preface", default=None, choices=["item", "all", "black", "same"],
               help="the mapping written out before the question (colour_text.py; the baseline 'textual colour prompting'): item = the symbols of the "
                    "item's picture, all = every symbol of the mapping; black, same: a reference and a control. Give the run a --label")
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--seed", type=int, default=0)
args = p.parse_args()
assert not args.prefill or args.thinking, "--prefill: with --thinking"
assert not (args.thinking and args.choice), "--thinking: the reply is generated, not read from the first token"
assert not args.figures or (args.task == "figure" and all(f in POINTS for f in args.figures)), "--figures: figure task, shapes of POINTS"
assert not args.figure_variants or (args.figures and args.figures_name), "--figure_variants: with --figures and a --figures_name"
assert args.n_background is None or args.task == "figure", "--n_background: figure task"
for v_ in args.figure_variants:
    POINTS[v_.split("=")[0]] = VARIANTS[v_.split("=")[0]][v_.split("=")[1]]
assert not args.open or (args.task == "figure" and not args.choice), "--open: figure without --choice"
assert not args.inout_sides or args.task == "inout"
assert not args.no_dead_ends or args.task == "path"
args.grid = args.grid or (7 if args.task in ("path", "tally") else 9)
assert args.task != "trail" or (args.set == "digits9" and 4 <= args.trail_points <= 6), "trail: digits only, 4 to 6 way points"
assert args.task != "tally" or args.grid <= 7, "tally: at most seven rows (A to G)"
ANSWERS_OF.update(compose=[str(k_) for k_ in range(args.compose_inside[0], args.compose_inside[1] + 1)],
                  trail=[str(k_) for k_ in range((args.trail_points - 2) * (args.trail_points - 3) // 2 + 1)],          # 4 way points: 0 or 1 crossing
                  tally=[str(k_ + 1) for k_ in range(args.grid)] if args.set == "letters" else list("ABCDEFG"[:args.grid]))
ANSWERS = list(args.figures) if args.figures else SIDES5 if args.inout_sides else ANSWERS_OF[args.task]
LAYOUT = "grid" if args.task in GRID_TASKS else "scattered"
_m, _w = ANSWERS_OF["tally"], [str(k_ + 1) for k_ in range(args.trail_points)]          # the marks of the rows (tally); the way points (trail)
QUESTIONS["tally"] = ("The image shows a grid of small symbols, {t}s and {d}s. The rows are marked with the " + ("numbers" if args.set == "letters" else "letters")
                      + " " + _m[0] + " to " + _m[-1] + " at both sides. Which row has the most {t}s? Answer with one "
                      + ("number" if args.set == "letters" else "letter") + " only: " + ", ".join(_m[:-1]) + " or " + _m[-1] + ".")
QUESTIONS["trail"] = ("The image shows a grid of small symbols. Most of them are {d}s, and there is one " + ", one ".join(_w[:-1]) + " and one " + _w[-1] + ". "
                      "Go in straight lines from the 1 to the 2" + "".join(f", then to the {x}" for x in _w[2:]) + ". How many times does your route cross itself? "
                      "Answer with a number.")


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


def letter_plan():
    """--set letters: both orders of every pair, the ordered pairs in turn (four items each round); the number sets the answer."""
    pairs = [o for pr in args.letter_pairs for o in (tuple(pr.split("/")), tuple(pr.split("/"))[::-1])]
    return [(pairs[(i // 4) % len(pairs)], i) for i in range(args.n_items)]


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


def make_path(rng, n, answer, dead_ends=True):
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
            if k != answer and dead_ends:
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


def outline(figure, e):
    """Cells (row, column) of the figure's outline inside an e x e box, e odd."""
    mid = e // 2
    if figure == "square":
        return {(r, c) for r in range(e) for c in range(e) if r in (0, e - 1) or c in (0, e - 1)}
    if figure == "triangle":           # apex at the top, base along the bottom
        h = mid + 1
        return {(r, mid - r) for r in range(h)} | {(r, mid + r) for r in range(h)} | {(h - 1, c) for c in range(e)}
    if figure == "diamond":
        return {(r, mid - min(r, e - 1 - r)) for r in range(e)} | {(r, mid + min(r, e - 1 - r)) for r in range(e)}
    return {(mid, c) for c in range(e)} | {(r, mid) for r in range(e)}          # cross


def inout_plan(n, e=5):
    """inout: the cells where the single target may stand, the squares, and the weights of the (cell, square) pairs for 'outside'.
    The single target only stands where BOTH answers are possible. For 'inside' every such cell has its own square (the one
    around it), each equally often; for 'outside' the pairs are weighted (iterative proportional fitting) so that every cell
    and every one of these squares also comes equally often."""
    ring_at = lambda a, b: {(a + r, b + c) for r, c in outline("square", e)}      # noqa: E731
    gap = lambda cell, ring: min(max(abs(cell[0] - r), abs(cell[1] - c)) for r, c in ring)      # noqa: E731
    fits = {}
    for cell in [(r, c) for r in range(n) for c in range(n)]:
        ins = [(cell[0] - e // 2, cell[1] - e // 2)] if e // 2 <= min(cell) and max(cell) <= n - 1 - e // 2 else []
        out = [(a, b) for a in range(n - e + 1) for b in range(n - e + 1)
               if not (a <= cell[0] < a + e and b <= cell[1] < b + e) and gap(cell, ring_at(a, b)) == 2]
        if ins and out:
            fits[cell] = {"inside": ins, "outside": out}
    zone = sorted(fits)
    squares = sorted({b for v in fits.values() for b in v["inside"]})
    W = np.array([[float(b in fits[cell]["outside"]) for b in squares] for cell in zone])
    for _ in range(500):
        W /= W.sum(1, keepdims=True) * len(zone)
        W /= W.sum(0, keepdims=True) * len(squares)
    assert np.allclose(W.sum(1), 1 / len(zone), atol=1e-6) and np.allclose(W.sum(0), 1 / len(squares), atol=1e-6)
    return zone, squares, fits, W, ring_at


def point_to_line(q, a, b):
    """Distance from the point q to the straight line piece a - b (cells as (row, column))."""
    d0, d1 = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((q[0] - a[0]) * d0 + (q[1] - a[1]) * d1) / (d0 * d0 + d1 * d1)))
    return float(np.hypot(q[0] - a[0] - t * d0, q[1] - a[1] - t * d1))


def lines_cross(a, b, c, d):
    """The straight line pieces a - b and c - d: (do they cross inside both, how far along a - b, how far along c - d)."""
    r0, r1, s0, s1 = b[0] - a[0], b[1] - a[1], d[0] - c[0], d[1] - c[1]
    den = r0 * s1 - r1 * s0
    if den == 0:
        return False, None, None
    t = ((c[0] - a[0]) * s1 - (c[1] - a[1]) * s0) / den
    u = ((c[0] - a[0]) * r1 - (c[1] - a[1]) * r0) / den
    return (0 < t < 1 and 0 < u < 1), t, u


def trail_crossings(pts):
    """trail: the route pts[0] -> pts[1] -> ...: (how often it crosses itself, is the picture clear). Clear: way points at least 2.5 cells
    apart; a crossing lies in the middle 60% of both lines and every end of the two lines is at least one cell from the other line; two
    lines that do not cross stay at least 1.5 cells apart; the route turns by at least 30 degrees away from the line it came along."""
    m, n_cross, clear = len(pts), 0, True
    clear &= all(np.hypot(pts[j][0] - pts[l][0], pts[j][1] - pts[l][1]) >= 2.5 for j in range(m) for l in range(j))
    for j in range(m - 1):
        for l in range(j + 2, m - 1):
            a, b, c, d = pts[j], pts[j + 1], pts[l], pts[l + 1]
            x, t, u = lines_cross(a, b, c, d)
            ends = min(point_to_line(a, c, d), point_to_line(b, c, d), point_to_line(c, a, b), point_to_line(d, a, b))
            n_cross += x
            clear &= (0.2 <= t <= 0.8 and 0.2 <= u <= 0.8 and ends >= 1.0) if x else ends >= 1.5
    for j in range(1, m - 1):          # the turn at way point j
        v, w = (pts[j - 1][0] - pts[j][0], pts[j - 1][1] - pts[j][1]), (pts[j + 1][0] - pts[j][0], pts[j + 1][1] - pts[j][1])
        clear &= float(np.degrees(np.arccos(np.clip((v[0] * w[0] + v[1] * w[1]) / (np.hypot(*v) * np.hypot(*w)), -1, 1)))) >= 30
    return n_cross, bool(clear)


def make_items():
    rng = np.random.RandomState(args.seed)
    plan = letter_plan() if args.set == "letters" else role_plan()
    items = []
    if args.task == "compose":         # the kinds the counted symbol is drawn from: every other digit; letters: those of another colour in let14_syn
        pool = sorted({x for pr in args.letter_pairs for x in pr.split("/")}) if args.set == "letters" else list("123456789")
        shade = looks.LOOKS["let14_syn"] if args.set == "letters" else {x: x for x in pool}
    if args.task == "inout" and not args.inout_sides:
        zone, squares, fits, W, ring_at = inout_plan(args.grid)
    for i in range(args.n_items):
        (target, distractor), number = plan[i]
        item = {"id": i, "figure": ANSWERS[number % len(ANSWERS)], "target": target, "distractor": distractor}
        if args.task == "path":
            n = args.grid
            start, exits, path, dead = make_path(rng, n, number % 3, not args.no_dead_ends)
            item.update(cells=sorted(path + dead), start_row=start, exit_rows=exits, path=path, dead_ends=dead,
                        jitter=rng.randint(-args.jitter, args.jitter + 1, size=(n, n, 2)).tolist())
        elif args.task == "compose":           # the targets form the outline of a square (5 x 5); a third kind stands in single cells, some inside it
            n, e, k = args.grid, 5, int(item["figure"])
            others = [x for x in pool if shade[x] not in (shade[target], shade[distractor])]
            counted = others[int(rng.randint(len(others)))]
            a, b = int(rng.randint(0, n - e + 1)), int(rng.randint(0, n - e + 1))
            ring = {(a + r, b + c) for r, c in outline("square", e)}
            inner = [(a + r, b + c) for r in range(1, e - 1) for c in range(1, e - 1)]
            outer = [(r, c) for r in range(n) for c in range(n) if not (a <= r < a + e and b <= c < b + e)]
            total = int(rng.randint(max(args.compose_total[0], k), args.compose_total[1] + 1))          # the same range for every answer
            ins = [inner[j] for j in rng.choice(len(inner), k, replace=False)]
            out = [outer[j] for j in rng.choice(len(outer), total - k, replace=False)]
            item.update(cells=sorted(ring), box=[a, b], counted=counted, placed=[[counted, r, c] for r, c in sorted(ins + out)],
                        inside_cells=sorted(ins), jitter=rng.randint(-args.jitter, args.jitter + 1, size=(n, n, 2)).tolist())
        elif args.task == "trail":             # the way points 1 ... m stand alone among one background digit; the route goes in straight lines
            n, m, k = args.grid, args.trail_points, int(item["figure"])          # from the 1 to the 2, to the 3 ...
            grounds = [x for x in "123456789" if int(x) > m]
            ground = grounds[int(rng.randint(len(grounds)))]
            for _ in range(200000):
                pts = [(int(v) // n, int(v) % n) for v in rng.choice(n * n, m, replace=False)]
                found, clear = trail_crossings(pts)
                if clear and found == k:
                    break
            assert clear and found == k
            item.update(target="1", distractor=ground, cells=[], placed=[[str(j + 1), r, c] for j, (r, c) in enumerate(pts)],
                        jitter=rng.randint(-args.jitter, args.jitter + 1, size=(n, n, 2)).tolist())
        elif args.task == "tally":             # the answer row holds top targets, every other row 1 .. top - 1 and at least one of them top - 1:
            n, k = args.grid, number % args.grid          # the answer is decided by one symbol, so the rows have to be counted
            top = int(rng.randint(args.tally_top[0], args.tally_top[1] + 1))
            counts = [top if r == k else int(rng.randint(1, top)) for r in range(n)]
            near = [r for r in range(n) if r != k]
            counts[near[int(rng.randint(len(near)))]] = top - 1
            cells = [(r, int(c)) for r in range(n) for c in rng.choice(n, counts[r], replace=False)]
            item.update(cells=sorted(cells), row_counts=counts, jitter=rng.randint(-args.jitter, args.jitter + 1, size=(n, n, 2)).tolist())
        elif args.task == "shift":             # the outline of a figure (5 x 5 box) at a place from which it can move two cells in its direction
            n, e, by = args.grid, 5, 2
            kind = FIGURES[(number % 16) // 4]
            dr, dc = {"up": (-by, 0), "down": (by, 0), "left": (0, -by), "right": (0, by)}[item["figure"]]
            r0 = int(rng.randint(max(0, -dr), n - e + 1 - max(0, dr)))
            c0 = int(rng.randint(max(0, -dc), n - e + 1 - max(0, dc)))
            first = sorted((r0 + r, c0 + c) for r, c in outline(kind, e))
            item.update(outline=kind, cells=first, cells2=[(r + dr, c + dc) for r, c in first],
                        jitter=rng.randint(-args.jitter, args.jitter + 1, size=(n, n, 2)).tolist())
        elif args.task == "inout" and args.inout_sides:      # the single target in the middle of the square (5 x 5), or outside it beside one of the
            n, e = args.grid, 5                              # three middle places of a side; one free cell between it and the outline in every case
            k = int(rng.randint(1, e - 1))
            before = lambda: int(rng.randint(2, n - e + 1))          # noqa: E731  (room for the single target before the square)
            after = lambda: int(rng.randint(0, n - e - 1))           # noqa: E731  (room after the square)
            free = lambda: int(rng.randint(0, n - e + 1))            # noqa: E731
            if item["figure"] == "inside":
                a, b = free(), free()
                lone = (a + e // 2, b + e // 2)
            elif item["figure"] == "left":
                a, b = free(), before()
                lone = (a + k, b - 2)
            elif item["figure"] == "right":
                a, b = free(), after()
                lone = (a + k, b + e + 1)
            elif item["figure"] == "above":
                a, b = before(), free()
                lone = (a - 2, b + k)
            else:
                a, b = after(), free()
                lone = (a + e + 1, b + k)
            ring = {(a + r, b + c) for r, c in outline("square", e)}
            assert lone not in ring and 0 <= min(lone) and max(lone) < n
            item.update(cells=sorted(ring | {lone}), lone=list(lone), box=[a, b],
                        jitter=rng.randint(-args.jitter, args.jitter + 1, size=(n, n, 2)).tolist())
        elif args.task == "inout":
            n = args.grid
            if item["figure"] == "inside":
                lone = zone[int(rng.randint(len(zone)))]
                box = fits[lone]["inside"][0]
            else:
                k = int(rng.choice(W.size, p=W.ravel() / W.sum()))
                lone, box = zone[k // len(squares)], squares[k % len(squares)]
            item.update(cells=sorted(ring_at(*box) | {lone}), lone=list(lone),
                        jitter=rng.randint(-args.jitter, args.jitter + 1, size=(n, n, 2)).tolist())
        else:
            if args.task == "figure":          # three draws that no longer set anything; kept so that the items stay the same
                e = int(rng.choice([5, 7]))
                rng.randint(0, 10 - e + 1), rng.randint(0, 10 - e + 1), rng.randint(-3, 4, size=(10, 10, 2))
            item["seed"] = int(rng.randint(0, 2 ** 31 - 1))          # the layout of the picture
        items.append(item)
    return items


def pair_kind(i):
    if args.set == "letters":
        return "letters"
    name = lambda d: "pattern" if d in looks.PATTERN else "background"          # noqa: E731
    return name(i["target"]) + "/" + name(i["distractor"])


# ------------------------------------------------------------------------------------------------------------- pictures
def fill(placed, symbol, rng):
    """Adds digits at random places, not nearer than --apart symbol sizes to anything, until --n_symbols are placed
    (--n_background: until that many are added to the ones given)."""
    tries, apart = 0, args.apart * symbol
    total = args.n_symbols if args.n_background is None else len(placed) + args.n_background
    while len(placed) < total and tries < 20000:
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
    """Grid tasks: top-left corner of the digit in grid cell (r, c). path, tally: one more column on each side holds the letters
    (S and the exits; the marks of the rows), and there is the same room above and below, so the picture stays square."""
    side, shift = (args.grid + 2, 1) if args.task in ("path", "tally") else (args.grid, 0)
    cell = 512 / side
    dx, dy = item["jitter"][r][c]
    return (c + shift) * cell + (cell - symbol) / 2 + dx, (r + shift) * cell + (cell - symbol) / 2 + dy


def marks(item, symbol):
    """The letters beside the grid, [text, x, y]. path: S left of the start row, A, B, C right of the exit rows (top to bottom).
    tally: every row carries its mark at the left and at the right."""
    cell = 512 / (args.grid + 2)
    at = lambda r, col: [col * cell + (cell - symbol) / 2, (r + 1) * cell + (cell - symbol) / 2]          # noqa: E731
    if args.task == "tally":
        return [[e] + at(r, col) for r, e in enumerate(ANSWERS) for col in (0, args.grid + 1)]
    return [["S"] + at(item["start_row"], 0)] + [[e] + at(r, args.grid + 1) for e, r in zip(EXITS, item["exit_rows"])]


def letter(text, symbol):
    """A bold black capital letter in a white tile of the symbol's size."""
    tile = Image.new("RGB", (symbol, symbol), "white")
    ImageDraw.Draw(tile).text((symbol / 2, symbol / 2), text, fill="black", font=ImageFont.truetype(FONT_BOLD, round(0.9 * symbol)), anchor="mm")
    return tile


def geometry(item, symbol, second=False):
    """[digit, x, y] of every digit of the picture (targets and background), as drawn in the plain version.
    second: the second picture of a shift item (the group of targets at its new place)."""
    if args.task in GRID_TASKS:
        inside = {tuple(c) for c in item["cells2" if second else "cells"]}
        own = {(r, c): d for d, r, c in item.get("placed", [])}          # compose, trail: symbols of further kinds in single cells
        return [[own[(r, c)] if (r, c) in own else item["target"] if (r, c) in inside else item["distractor"]] + list(grid_xy(item, r, c, symbol))
                for r in range(args.grid) for c in range(args.grid)]
    targets, others = places(item, symbol)
    return [[item["target"], x, y] for x, y in targets] + [[item["distractor"], x, y] for x, y in others]


scheme = None          # set in the loops below


def picture(item, symbol, second=False):
    if scheme and scheme.startswith("pool"):          # colours by role: the pair of colours is set by the item's number
        colour = dict(zip((item["target"], item["distractor"]), colour_pool.pair(item["id"], int(scheme[4:]))))
    elif scheme and scheme.startswith("pair_"):       # colours by role, one fixed pair: pair_<target rrggbb>_<background rrggbb>
        colour = dict(zip((item["target"], item["distractor"]), ("#" + c for c in scheme.split("_")[1:3])))
    else:
        colour = looks.LOOKS[scheme] if scheme else {}
    draw = Scenes(["1"], ["black"], size=symbol)
    own = sorted({d for d, _, _ in item.get("placed", [])})          # compose, trail: the kinds that stand in single cells; always drawn
    tile = {d: draw.glyph(d, colour.get(d, "black")) if args.set == "letters" else draw.digit(d, colour.get(d, "black"), args.font)
            for d in [item["target"], item["distractor"]] + own}
    img = Image.new("RGB", (512, 512), "white")
    symbols = geometry(item, symbol, second)
    if args.task not in GRID_TASKS:    # background digits first, the targets on top
        symbols = symbols[len(places(item, symbol)[0]):] + symbols[:len(places(item, symbol)[0])]
    for d, x, y in symbols:
        if not (args.targets_only and d != item["target"] and d not in own):
            img.paste(tile[d], (int(x), int(y)))
    if args.task in ("path", "tally"):
        for text, x, y in marks(item, symbol):
            img.paste(letter(text, symbol), (int(x), int(y)))
    return img


DIRECT = " Reply with the answer only, without any explanation." if args.answer_only or (args.direct and args.task != "path") else ""
# --prefill: the first words of the model's thinking, written for it; the model continues from there. {t} = the item's target.
#   P  only the targets are listed, once, and the answer is taken from the list. The sentence ends on the opened list.
#   S  the same instruction without the opened list: the model closes its thinking at once and answers (README.md, "Thinking with an injected
#      first sentence"). Kept to show what the opened list does.
#   Q  P's list of the symbols the QUESTION needs: compose = the square's kind and the counted kind; trail = the four way points (P names
#      the item's target only, which on compose leaves out the counted kind and on trail three of the four way points). A task without an
#      entry takes P's sentence.
P_TAIL = " Then I answer from these positions, without going over the picture a second time.\n"
PREFILLS = {"P": "I pick out only the {t}s and write down where each of them is, once." + P_TAIL + "The {t}s are at:\n",
            "Q": {"compose": "I pick out only the {t}s and the {q}s and write down where each of them is, once." + P_TAIL + "The {t}s are at:\n",
                  "trail": "I pick out only the 1, the 2, the 3 and the 4 and write down where each of them is, once." + P_TAIL + "The 1 is at"},
            "S": "I will not write the symbols down one by one. I pick out only the {t}s, note where each of them is, and answer from their positions alone.\n"}
assert not (args.prefill == "Q" and args.task == "trail" and args.trail_points != 4), "--prefill Q on trail names four way points"


def named(i, key):
    """A symbol of the item as the question writes it: 8, or "b" for a letter ('' when the item has none of this key)."""
    return f'"{i[key]}"' if args.set == "letters" and i.get(key) else i.get(key, "")


def prefill(i):
    if not args.prefill:
        return ""
    text = PREFILLS[args.prefill]
    return (text.get(args.task, PREFILLS["P"]) if isinstance(text, dict) else text).format(t=named(i, "target"), q=named(i, "counted"))


IMAGES = (False, True) if args.task == "shift" else (False,)          # shift shows two pictures


def ask(i):
    d, t = i["distractor"], i["target"]
    if args.set == "letters":          # a letter is written in quotation marks: Most of them are "d"s and some are "b"s
        d, t = f'"{d}"', f'"{t}"'
    q = INOUT_SIDES if args.inout_sides else QUESTIONS[args.task]
    if args.open:                      # the open question asks for the SHAPE ("What figure do the 8s form?" without the list of options is
        assert q.count(OPTIONS_SENTENCE) == 1 and q.count("What figure do the") == 1          # read as "which numeral")
        q = q.replace(OPTIONS_SENTENCE, "Answer with one word.").replace("What figure do the", "What shape do the")
    return q.format(d=d, t=t, q=named(i, "counted"))


def asked(i, symbol):
    """The text of the request: the question, after the mapping in words when --preface is given (the kinds are those drawn in the picture)."""
    q = ask(i) + DIRECT
    return colour_text.with_preface(args.preface, args.set, [d for d, _, _ in geometry(i, symbol)], q) if args.preface else q


def file_name():
    return (("" if args.task == "figure" else args.task + "_") + f"{args.set}_{LAYOUT}" + (f"_shapes{args.figures_name or len(args.figures)}" if args.figures else "")
            + ("_open" if args.no_dead_ends else "") + ("_sides" if args.inout_sides else "")
            + (f"_p{args.trail_points}" if args.task == "trail" and args.trail_points != 4 else "") + (f"_{scheme}" if scheme else "")
            + ("_targets_only" if args.targets_only else "") + args.label)


def said(reply):
    """The answers named in the reply, in order (a reply that reasons first: the last one counts). This is the quick reading
    saved with every row; the numbers of the free-response form are judged by free_read.py."""
    if args.task == "path":
        return re.findall(r"\b([ABC])\b", reply)
    if args.task == "tally":
        return re.findall(r"\b([1-7])\b" if args.set == "letters" else r"\b([A-G])\b", reply)
    if args.task in ("count", "compose", "trail"):
        return re.findall(r"\d+", reply)
    reply = reply.lower().replace("upper", "top").replace("lower", "bottom")          # 'upper left', 'lower-right' -> top-left, bottom-right
    low = {a.lower(): a for a in ANSWERS}
    return [low[w] for w in re.findall(r"\b(" + "|".join(low) + r")\b", re.sub(r"\b(top|bottom)[\s-]+(left|right)\b", r"\1-\2", reply))]


items = make_items()
if args.first:
    items = items[:args.first]

# ------------------------------------------------------------------------------------------------- the benchmark files
if args.model == "export":
    root_ = os.path.join(os.environ.get("OUT", "export"), args.task, args.split)
    rows_ = []
    for scheme in (args.schemes or [None]):
        variant = "alone" if args.targets_only else f"cue_{scheme}" if scheme else "plain"
        for symbol in args.symbols:
            folder_ = os.path.join(root_, "images", variant, f"s{symbol}")
            os.makedirs(folder_, exist_ok=True)
            for i in items:
                name_ = f"{args.task}_{args.split}_{i['id']:04d}"
                picture(i, symbol).save(os.path.join(folder_, name_ + ".png"))
                if args.task == "shift":
                    picture(i, symbol, True).save(os.path.join(folder_, name_ + "_second.png"))
                if variant == "plain":
                    symbols_ = [[d, round(float(x), 1), round(float(y), 1)] for d, x, y in geometry(i, symbol)]
                    rows_.append({"id": f"{name_}_s{symbol}", "item": name_, "task": args.task, "split": args.split, "symbol_size": symbol,
                                  "image": f"images/{{variant}}/s{symbol}/{name_}.png", "question": ask(i) + DIRECT, "options": ANSWERS, "answer": i["figure"],
                                  "target": i["target"], "distractor": i["distractor"], "set": args.set, "pair_kind": pair_kind(i), "layout": LAYOUT,
                                  "n_symbols": len(symbols_), "symbols": symbols_, "generator_seed": args.seed,
                                  **({"marks": [[t_, round(x_, 1), round(y_, 1)] for t_, x_, y_ in marks(i, symbol)], "grid": args.grid,
                                      "start_row": i["start_row"], "exit_rows": dict(zip(EXITS, i["exit_rows"])), "path_cells": i["path"],
                                      "dead_end_cells": i["dead_ends"]} if args.task == "path" else {}),
                                  **({"image_second": f"images/{{variant}}/s{symbol}/{name_}_second.png", "grid": args.grid, "figure": i["outline"],
                                      "symbols_second": [[d, round(float(x), 1), round(float(y), 1)] for d, x, y in geometry(i, symbol, True)]}
                                     if args.task == "shift" else {}),
                                  **({"grid": args.grid, "single_target_cell": i["lone"]} if args.task == "inout" else {}),
                                  **({"grid": args.grid, "target_cells": [list(c_) for c_ in i["cells"]],
                                      **{k_: i[k_] for k_ in ("box", "counted", "placed", "inside_cells") if k_ in i}} if args.task in PLACED_TASKS else {}),
                                  **({"marks": [[t_, round(x_, 1), round(y_, 1)] for t_, x_, y_ in marks(i, symbol)], "grid": args.grid,
                                      "target_cells": [list(c_) for c_ in i["cells"]], "row_counts": dict(zip(ANSWERS, i["row_counts"]))} if args.task == "tally" else {}),
                                  **({"square_at": i["box"]} if args.inout_sides else {})})
    if rows_:
        with open(os.path.join(root_, "items.jsonl"), "w") as f_:
            for r_ in rows_:
                f_.write(json.dumps(r_) + "\n")
    print("exported", args.task, args.split, "variants:", sorted(os.listdir(os.path.join(root_, "images"))), "items:", len(rows_))
    raise SystemExit

# ------------------------------------------------------------------------------------------------------- running a model
import torch                                                         # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

import vlm                                                           # noqa: E402

import phi4          # noqa: E402  (Phi-4-reasoning-vision-15B: the model repository's own code, see phi4.py)
model = phi4.load_model(args.model) if phi4.is_phi4(args.model) else AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto")
if os.environ.get("SYN_ADAPTER"):
    from peft import PeftModel
    for folder_ in os.environ["SYN_ADAPTER"].split(","):          # several adapters: folded in one after the other
        model = PeftModel.from_pretrained(model, folder_).merge_and_unload()
    print("adapter loaded:", os.environ["SYN_ADAPTER"], flush=True)
model.eval()
processor = phi4.Processor(args.model) if phi4.is_phi4(args.model) else AutoProcessor.from_pretrained(args.model)
assert not (args.thinking and phi4.is_phi4(args.model)), "--thinking: for the models whose chat template has the switch (Qwen3.5 and later)"
vlm.prepare(processor, thinking=args.thinking)          # models that think first are asked to answer directly, unless --thinking
processor.tokenizer.padding_side = "left"
root = out_dir(args.model, "embedded")


def read(path):
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


def longer(inputs, more):
    """The prompt with further tokens appended to every row: the injected first sentence of the thinking, or the generated thinking and its closing tag."""
    grown = {k_: torch.cat([v, torch.zeros(len(more), more.shape[1], dtype=v.dtype, device=v.device)], 1)          # per-token inputs of the prompt
             for k_, v in inputs.items() if k_ not in ("input_ids", "attention_mask") and torch.is_tensor(v) and v.shape == inputs["input_ids"].shape}
    return {**inputs, **grown, "input_ids": torch.cat([inputs["input_ids"], more], 1),
            "attention_mask": torch.cat([inputs["attention_mask"], torch.ones(len(more), more.shape[1], dtype=inputs["attention_mask"].dtype, device=more.device)], 1)}


for scheme in (args.schemes or [None]):
    name = file_name()
    summary = {}
    for symbol in args.symbols:
        path = os.path.join(root, f"{name}_s{symbol}.jsonl")
        finished = {r["id"] for r in read(path)}          # finished items are skipped: a run can be continued
        todo = [i for i in items if i["id"] not in finished]
        parts = [todo[k:k + args.batch_size] for k in range(0, len(todo), args.batch_size)]
        if args.prefill:          # the sentence is appended to the prompt tokens, so a batch holds items whose sentence has the same number of tokens
            pre = {i["id"]: processor.tokenizer.encode(prefill(i), add_special_tokens=False) for i in todo}
            by_length = {}
            for i in todo:
                by_length.setdefault(len(pre[i["id"]]), []).append(i)
            parts = [g[k:k + args.batch_size] for g in by_length.values() for k in range(0, len(g), args.batch_size)]
        for part in parts:
            chats = [[{"role": "user", "content": [*({"type": "image", "image": picture(i, symbol, b)} for b in IMAGES),
                                                   {"type": "text", "text": asked(i, symbol)}]}] for i in part]
            inputs = processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True,
                                                   return_tensors="pt").to(model.device, dtype=torch.bfloat16)
            if args.prefill:
                inputs = longer(inputs, torch.tensor([pre[i["id"]] for i in part], device=inputs["input_ids"].device))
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
                if args.thinking and any("</think>" not in r for r in replies):
                    # a reply has used all of --max_new_tokens for thinking: the thinking is closed there and the model gives its answer
                    close = torch.tensor(processor.tokenizer.encode("\n</think>\n\n", add_special_tokens=False), device=gen.device)
                    more = longer(inputs, torch.cat([gen[:, inputs["input_ids"].shape[1]:], close.expand(len(gen), -1)], 1))
                    with torch.no_grad():
                        gen2 = model.generate(**more, max_new_tokens=24, do_sample=False)
                    after = processor.batch_decode(gen2[:, more["input_ids"].shape[1]:], skip_special_tokens=True)
                    replies = [r if "</think>" in r else r + "\n</think>[budget]\n\n" + a for r, a in zip(replies, after)]
                if args.prefill:          # the saved thinking starts with the given sentence
                    replies = [prefill(i) + r for i, r in zip(part, replies)]
            with open(path, "a") as f:
                for i, reply in zip(part, replies):
                    named = said(reply.split("</think>")[-1])          # without the model's thinking, if it thought
                    answer = named[-1] if named else None
                    f.write(json.dumps({"id": i["id"], "figure": i["figure"], "target": i["target"], "distractor": i["distractor"],
                                        **({"scores": kept[i["id"]]} if i["id"] in kept else {}), **({"asked": "shape"} if args.open else {}),
                                        "reply": reply, "answer": answer, "right": answer == i["figure"]}) + "\n")
        done = read(path)
        summary[symbol] = {"n": len(done), "accuracy": float(np.mean([r["right"] for r in done]) * 100),
                           "by_answer": {g: float(np.mean([r["right"] for r in done if r["figure"] == g]) * 100) for g in ANSWERS},
                           "answers": {str(g): int(sum(r["answer"] == g for r in done)) for g in ANSWERS + [None]}}
        print(name, "symbol size", symbol, summary[symbol], flush=True)
        save_json({"model": args.model, "adapter": os.environ.get("SYN_ADAPTER"), "params": vars(args), "question": QUESTIONS[args.task], "summary": summary},
                  os.path.join(root, f"embedded_{name}.json"))
