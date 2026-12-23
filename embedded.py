"""Embedded figures: a new task from the classic test of synesthesia (Ramachandran & Hubbard 2001: a field of 5s in which
a few 2s form a triangle; people for whom 2 and 5 have different colours see the figure more easily).

A picture shows many small symbols, all in the same colour. Most are of one kind (the distractor); the symbols of a
second kind (the target) are placed so that together they form a figure. The model is asked which figure the targets
form. Nothing in a single symbol gives the answer: the targets have to be told from the distractors and seen together.

  --set digits      the classic: block 2s among block 5s (mirror images of each other), and 5s among 2s
  --set digits9     all digits 1-9 in a block (calculator) script: every ordered pair as (target, distractor), 288 items
  --set shapes      every ordered pair of --shapes (the generator's shapes) as (target, distractor)
  --layout scattered  as in the classic picture: targets on the points of the figure, distractors at random places
                      around them (--n_symbols in all, at least --apart pixels between symbols)
  --layout grid       a regular --grid x --grid field; the targets lie on the figure's outline
  --coloured        the picture as a synesthete is said to see it: targets red, distractors green (what the code could
                    give at best when drawn into the picture)
  --task gap        the second task: on a regular grid the targets form the outline of a square, 5 or 7 symbols wide,
                    with one symbol of one side missing (a distractor stands there); the model is asked which side is
                    broken: top, bottom, left or right (chance 25%). The answer needs the outline to be followed side by side.
  --targets_only    only the targets are drawn (what the model can do when nothing is in the way)
  figures   triangle, square, diamond, cross
  question  "The image shows many small symbols. Most of them are <distractor>s and some are <target>s. What figure do
            the <target>s form? Answer with one of: square, triangle, diamond, cross."
  score     share of pictures answered with the right figure (chance 25%); also per figure. The answer is the last of
            the offered words in the reply (some models reason first)
--symbols is the symbol size in pixels (the knob for difficulty). Items are fixed by --seed and shared by all models.
With SYN_ADAPTER / SYN_TAG set, the adapter is folded into the model first (results go to its own folder).

Output: results/<model>/embedded/<set>_<layout>[_coloured]_s<symbol>.jsonl and embedded_<set>_<layout>[_coloured].json
"""
import argparse
import itertools
import json
import os
import re

import numpy as np
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from common import font_file, out_dir, save_json
import colour_text          # (12-21) the association in words before the question (--preface): colour_text.py of the branch claude/preface-baseline, commit 7456b76, unchanged
from scene_lib import Scenes

FIGURES = ["square", "triangle", "diamond", "cross"]
POINTS = {"triangle": [(0, 0), (-0.5, 1), (0.5, 1), (-1, 2), (0, 2), (1, 2)],
          "square": [(-1, 0), (0, 0), (1, 0), (-1, 1), (1, 1), (-1, 2), (0, 2), (1, 2)],
          "diamond": [(0, 0), (-0.5, 0.5), (0.5, 0.5), (-1, 1), (1, 1), (-0.5, 1.5), (0.5, 1.5), (0, 2)],
          "cross": [(0, 0), (0, 1), (0, 2), (-1, 1), (1, 1), (0, 0.5), (0, 1.5), (-0.5, 1), (0.5, 1)]}
_u = 1.6 / 2.2          # the line task: six targets 1.6 symbol sizes apart (POINTS are in units of --step = 2.2 symbol sizes)
POINTS.update({"horizontal": [(i * _u, 0) for i in range(6)], "vertical": [(0, i * _u) for i in range(6)],
               "rising": [(i * _u, -i * _u) for i in range(6)], "falling": [(i * _u, i * _u) for i in range(6)]})
_arm = [0.6 * k for k in (1, 2, 3)]          # the arrow task: a tip and two arms of three targets (spacing about 1.9 symbol sizes)
POINTS.update({"up": [(0, 0)] + [(-a, a) for a in _arm] + [(a, a) for a in _arm], "down": [(0, 0)] + [(-a, -a) for a in _arm] + [(a, -a) for a in _arm],
               "left": [(0, 0)] + [(a, -a) for a in _arm] + [(a, a) for a in _arm], "right": [(0, 0)] + [(-a, -a) for a in _arm] + [(-a, a) for a in _arm]})
_v = 2 / 3               # the glyph task: a large capital letter, neighbouring targets about 1.5 symbol sizes apart
POINTS.update({"T": [(k * _v, 0) for k in range(4)] + [(1, k * _v) for k in (1, 2, 3)],
               "L": [(0, k * _v) for k in range(4)] + [(k * _v, 2) for k in (1, 2, 3)],
               "H": [(0, k * _v) for k in range(4)] + [(2, k * _v) for k in range(4)] + [(_v, 1), (2 * _v, 1)],
               "X": [(k / 2, k / 2) for k in range(5)] + [(2 - k / 2, k / 2) for k in (0, 1, 3, 4)]})
# (12-08) more shapes for the figure task (--figures): a horizontal line of six targets, an arrow pointing right (shaft, tip, two arms)
POINTS.update({"line": POINTS["horizontal"], "arrow": [(0, 1), (2 / 3, 1), (4 / 3, 1), (2, 1), (1.5, 0.5), (1.5, 1.5), (1, 0), (1, 2)]})
# (12-08, second round of figure candidates) closed outlines, in steps:
# rectangle 3 x 1.5 (10 points) | circle, radius 1.25, 10 points | star, 5 tips at 1.5 and 5 inner corners at 0.6 | heart (10 points) |
# pentagon, radius 1.35, corners + side middles | hexagon, radius 1.4, corners + side middles. Least distance between two points 0.70 step (cross: 0.5).
def _ring(n, radius, turn=-90.0): return [(radius * float(np.cos(np.radians(turn + 360.0 * k / n))), radius * float(np.sin(np.radians(turn + 360.0 * k / n)))) for k in range(n)]
def _polygon(n, radius):
    c = _ring(n, radius); return c + [((c[k][0] + c[(k + 1) % n][0]) / 2, (c[k][1] + c[(k + 1) % n][1]) / 2) for k in range(n)]
POINTS.update({"rectangle": [(x, y) for y in (0, 1.5) for x in range(4)] + [(0, 0.75), (3, 0.75)], "circle": _ring(10, 1.25),
               "star": _ring(5, 1.5) + _ring(5, 0.6, -90.0 + 36.0),
               "heart": [(0, 2.2), (-0.6, 1.6), (0.6, 1.6), (-1.15, 0.95), (1.15, 0.95), (-1.3, 0.25), (1.3, 0.25), (-0.7, -0.2), (0.7, -0.2), (0, 0.3)],
               "pentagon": _polygon(5, 1.35), "hexagon": _polygon(6, 1.4)})
# (12-09 17:00) Candidate drawings of the rectangle and the diamond, the two shapes of the published test that no model
# names even with the targets ALONE (digits, shapes7r, 28 / 29 items: the rectangle above is called "square" by Qwen3.6 17, Ministral 13, Phi-4 28,
# Gemma 4 28; the diamond above "circle" by Qwen3.6 29 and Gemma 4 23, "star" by Phi-4 21, "cross" by Ministral 18). In steps, width x height
# between the outer symbols' centres (a symbol is 1 / 2.2 step, so the drawn outline is that much wider and higher):
#   rectangle  (above: 3 x 1.5, 10 points)   r31: 3 x 1, 8 points  |  r41: 4 x 1, 10 points  |  r4075: 4 x 0.75, 10 points      (two rows, no point between them)
#                                            |  r415: 4 x 1.5, 12 points (one point between the rows on each short side)
#   diamond    (above: 2 x 2, 8 points)      d12: 3 x 3, 12 points (two between the corners of each side)  |  dtall8: 2 x 3, 8 points (one between)
#                                            |  dtall12: 2.4 x 3.6, 12 points (two between)                 least distance between two points 0.70 step
# Rule (set before the run): per shape the drawing with the highest accuracy with the targets alone, mean of the four models; a tie goes to the
# larger change black -> colours drawn. Chosen with --figure_variants; the drawings above stay the default.
def _diamond(w, h, between):
    c = [(0.0, 0.0), (w / 2, h / 2), (0.0, float(h)), (-w / 2, h / 2)]
    return [(c[k][0] + (c[(k + 1) % 4][0] - c[k][0]) * j / (between + 1), c[k][1] + (c[(k + 1) % 4][1] - c[k][1]) * j / (between + 1)) for k in range(4) for j in range(between + 1)]
VARIANTS = {"rectangle": {"r31": [(x, y) for y in (0, 1) for x in range(4)], "r41": [(x, y) for y in (0, 1) for x in range(5)],
                          "r4075": [(x, y) for y in (0, 0.75) for x in range(5)],
                          "r415": [(x, y) for y in (0, 1.5) for x in range(5)] + [(0, 0.75), (4, 0.75)]},          # 4 x 1.5, 12 points: the drawing above made longer (a point on each short side)
            "diamond": {"d12": _diamond(3, 3, 2), "dtall8": _diamond(2, 3, 1), "dtall12": _diamond(2.4, 3.6, 2)}}
# (12-09 17:40) Round 1, targets alone, 33 items per shape, mean of Qwen3.6 / Ministral / Phi-4 / Gemma 4 (logs/figset_read.py 6a 6b 6c 6d):
#   rectangle  r31 34.1 (6 / 33 / 0 / 97) | r41 30.3 (6 / 24 / 3 / 88) | r4075 31.1 (0 / 27 / 0 / 97) | r415 22.7 (67 / 0 / 0 / 24)     before: 7.1
#   diamond    d12 10.6 (0 / 0 / 0 / 42) | dtall8 15.9 (0 / 0 / 3 / 61) | dtall12 22.0 (0 / 6 / 9 / 73)                                 before: 4.3
# By the rule r31 and dtall12; only Gemma 4 names them (an outline of separate symbols is "square" / "circle" to the others). Round 2: the
# shape FILLED with targets, same rule:
#   rectangle  r415f: 4 x 1.5, 5 x 3 = 15 points  |  r315f: 3 x 1.5, 4 x 3 = 12 points
#   diamond    dfill13: 3 x 3, the 13 points of a square grid (0.75 step) with |column| + |row| <= 2  |  dfill9: 2.4 x 2.4, rows of 1 2 3 2 1 (the 9 points of that grid, 0.6 step, with column + row even)
VARIANTS["rectangle"].update({"r415f": [(x, y) for y in (0, 0.75, 1.5) for x in range(5)], "r315f": [(x, y) for y in (0, 0.75, 1.5) for x in range(4)]})
VARIANTS["diamond"].update({"dfill13": [(0.75 * i, 0.75 * j) for i in range(-2, 3) for j in range(-2, 3) if abs(i) + abs(j) <= 2],
                            "dfill9": [(0.6 * i, 0.6 * j) for i in range(-2, 3) for j in range(-2, 3) if abs(i) + abs(j) <= 2 and (i + j) % 2 == 0]})
QUESTION = ("The image shows many small symbols. Most of them are {d}s and some are {t}s. What figure do the {t}s form? "
            "Answer with one of: square, triangle, diamond, cross.")

QUADRANTS = ["top-left", "top-right", "bottom-left", "bottom-right"]
ODD = ("The image shows many small symbols. All of them are {d}s except one, which is a {t}. In which quadrant of the image is "
       "the {t}? Answer with one of: top-left, top-right, bottom-left, bottom-right.")
LINES = ["horizontal", "vertical", "rising", "falling"]          # asked as (A) (B) (C) (D)
LETTERS = ["T", "L", "H", "X"]
DIRECTIONS = ["up", "down", "left", "right"]
HALVES = ["left", "right", "top", "bottom"]
COUNTS = ["3", "4", "5", "6", "7", "8"]
HOW = "(A) horizontally (B) vertically (C) diagonally, rising from left to right (D) diagonally, falling from left to right. Answer with the letter."
QUESTIONS = {
    "line": "The image shows many small symbols. Most of them are {d}s and some are {t}s. The {t}s lie on one straight line. How does this line run? " + HOW,
    "boundary": "The image shows a field of small symbols that is divided into two regions: one region contains only {t}s, the other only {d}s. "
                "How does the border between the two regions run? " + HOW,
    "letter": "The image shows a grid of small symbols. Most of them are {d}s and some are {t}s. The {t}s together form a large capital letter. "
              "Which letter is it? Answer with one of: T, L, H, X.",
    "glyph": "The image shows many small symbols. Most of them are {d}s and some are {t}s. The {t}s together form a large capital letter. "
             "Which letter is it? Answer with one of: T, L, H, X.",
    "rows": "The image shows a grid of small symbols, {t}s and {d}s. Are the {t}s arranged in horizontal rows or in vertical columns? "
            "Answer with one word: rows or columns.",
    "cluster": "The image shows many small symbols. Most of them are {d}s. A few {t}s sit close together in one group. In which quadrant of the "
               "image is this group? Answer with one of: top-left, top-right, bottom-left, bottom-right.",
    "count": "The image shows many small symbols. Most of them are {d}s and a few are {t}s. How many {t}s are there? Answer with a number.",
    "arrow": "The image shows many small symbols. Most of them are {d}s and some are {t}s. The {t}s form an arrowhead (a V shape). "
             "In which direction does the arrowhead point? Answer with one of: up, down, left, right.",
    "which": "The image shows many small symbols. All of them are {d}s except one. Which digit is the odd one: {o}? Answer with the digit.",
    "side": "The image shows many small symbols. Most of them are {d}s and some are {t}s. All the {t}s lie in one half of the image. "
            "Which half? Answer with one of: left, right, top, bottom."}
SIDES = ["top", "bottom", "left", "right"]
EXITS = ["A", "B", "C"]
QUESTIONS["path"] = ("The image shows a grid of small symbols, {t}s and {d}s. The letter S on the left marks the start, and the letters A, B and C "
                     "on the right mark three exits. Start at S and step only along {t}s, moving left, right, up or down (never diagonally). "
                     "Which exit do you reach? Answer with one letter only: A, B or C.")
GAP = ("The image shows a grid of small symbols. Most of them are {d}s and some are {t}s. The {t}s form the outline of a square, "
       "but the outline is broken: on one of its four sides a {t} is missing. Which side is broken? Answer with one of: top, bottom, left, right.")
GAP_BY_COLOUR = ("The image shows a grid of small symbols. Most of them are green and some are red. The red symbols form the outline of a "
                 "square, but the outline is broken: on one of its four sides a red symbol is missing. Which side is broken? "
                 "Answer with one of: top, bottom, left, right.")
BY_COLOUR = ("The image shows many small symbols. Most of them are green and some are red. What figure do the red symbols form? "
             "Answer with one of: square, triangle, diamond, cross.")

p = argparse.ArgumentParser()
p.add_argument("--model", required=True)
p.add_argument("--shapes", nargs="+", default=["triangle", "heart", "star", "circle"])
p.add_argument("--symbols", type=int, nargs="+", default=[36], help="symbol sizes in pixels; each is run on the same items")
p.add_argument("--groups_range", type=int, nargs=2, default=[2, 6], help="groups (12-12): the answers = numbers of separate groups of targets (from, to), in equal shares")
p.add_argument("--groups_cells", type=int, nargs=2, default=[12, 16], help="groups: the number of targets in the picture (from, to), drawn independently of the number of groups")
p.add_argument("--groups_min", type=int, default=2, help="groups: the smallest group (2: no target stands alone, so 'group' is not in doubt)")
p.add_argument("--compose_inside", type=int, nargs=2, default=[0, 4], help="compose (12-12): the answers = how many of the counted digit stand inside the square (from, to), in equal shares")
p.add_argument("--compose_total", type=int, nargs=2, default=[5, 7], help="compose: how many of the counted digit the picture holds (from, to), drawn independently of the answer")
p.add_argument("--trail_way", nargs="+", default=None,
               help="(12-14) trail, digits: the way points in the order of the route in place of 1 ... --trail_points (e.g. 2 3 5 6); "
                    "the background is one of the other digits. Without it nothing changes.")
p.add_argument("--min_ink", type=float, default=None,
               help="(12-14; no pairs that are told apart at a glance, such as 1 and 8) released test split: two kinds of symbols stand in one "
                    "picture only if the ink of the one with less ink is at least this share of the other's (ink per symbol: --ink_table, dark pixels "
                    "of the black 48-px tile). Holds for target / background, further background kinds (--kinds), compose's counted symbol and "
                    "trail's way points; a (target, background) pair is used only where the further kinds its picture holds can stand with it "
                    "(digits: 1/7 and 4/7 only in pictures of two kinds). Without it nothing changes.")
p.add_argument("--ink_table", default="data/ink_s48.json", help="--min_ink: {symbol: ink pixels}, written from the test pictures (12-14)")
p.add_argument("--trail_ask", choices=["crossings", "moves"], default="crossings",
               help="(12-19 14:40) trail: how often the route crosses itself (as before), or moves: the "
                    "pictures of 'crossings', the question 'Go from the b to the d, then ... Move one symbol at a time, left, right, up or down, by the shortest way. How many moves do you "
                    "make in all?' (answer: the sum of the row and column distances between way points that follow each other). Why: the crossing number is the same from "
                    "inexact places (logs/trail_copy_read.py); the number of moves needs every place exactly. Files: ..._moves")
p.add_argument("--path_ask", choices=["exit", "steps"], default="exit",
               help="(12-19 14:30) path: which exit is reached (as before), or steps: the pictures of 'exit', "
                    "the question 'How many <t>s do you step on before you reach an exit?' (answer: the number of cells of the path, dead ends not counted). Files: ..._steps")
p.add_argument("--long_answer", type=int, default=0, help="(12-20) with N > 0: the answer after the thinking ends at the model's own end token or N tokens after the thinking closed (not at its first line), and a row closed at the budget gets N tokens for its answer; for real benchmarks whose answers are whole transcriptions or JSON (TextHalu-Bench, KIE-HVQA)")
p.add_argument("--real_items", default=None, help="(12-20; spec logs/real_tables_spec_1220.md) items on real pictures from a JSONL file (logs/real_tables_items.py): id, figure (answer), target, distractor, extent, question (without the direct-answer sentence), image (path; the picture as it is, no resizing). The task's own items, pictures and questions are replaced; result files real_<folder of the file><label>")
p.add_argument("--tally_ask", choices=["most", "fewest", "mix", "count", "both"], default="most",          # (12-20) both: the pictures of "most", the question "Which row has the most <t>s, and how many <t>s are in that row?"; right only when the row and the count are both right; files ..._both
                         # (12-19 14:00) count: the pictures of "most", the question "How many <t>s are in row X?" (X: the row whose number of targets was asked least often so far; letters only). Files: ..._cnt
              
               help="(12-19) tally: which row has the MOST targets (as before), the FEWEST, or "
                    "one of the two per item (mix: half of the items each, at random). A fewest item is the mirror of a most item: its answer row holds "
                    "columns - top targets (7 columns: 1-3), every other row more (up to columns - 1), one of them just one more. Files: ..._few / _mostfew")
p.add_argument("--compose_ask", choices=["inside", "outside", "mix"], default="inside",
               help="(12-19) compose: how many of the counted symbol are INSIDE the square (as before), "
                    "OUTSIDE it, or one of the two per item (mix). An outside item: the answers --compose_outside are the numbers outside, in equal shares; "
                    "the number inside is drawn from --compose_inside, independently of the answer. Files: ..._out / _inout")
p.add_argument("--compose_out_share", type=float, default=0.5,
               help="(12-19) --compose_ask mix: the share of the items that ask OUTSIDE (0.5 = as before). Other values: "
                    "round(share x items) items ask outside, drawn apart from the items' own numbers, and the answers are in equal shares inside each form. Files: ..._inout<share in %>")
p.add_argument("--compose_lures", action="store_true",
               help="(12-19) an INSIDE item: the number of counted symbols outside the square is its own draw from --compose_outside "
                    "(as the number inside of an outside item is drawn from --compose_inside), not --compose_total minus the answer: one kind of picture for "
                    "both forms. Files: ..._lures")
p.add_argument("--compose_square", type=int, default=5,
               help="(12-19) compose: the side of the square in cells (5 = as before: 3 x 3 cells inside; 6: 4 x 4 inside, 13 cells outside on the 7 x 7 grid). Files: ..._sq<side>")
p.add_argument("--compose_outside", type=int, nargs=2, default=[3, 8],
               help="(12-19) --compose_ask outside / mix: the answers of an outside item (from, to), in equal shares. "
                    "Default 3-8: six answers, all above the middle of the inside range; 8 of the 24 cells outside a 5 x 5 square on the 7 x 7 grid is a third "
                    "of them (inside: up to 4 of 9)")
p.add_argument("--trail_points", type=int, default=4, help="trail (12-12): the way points are the digits 1 ... n; with 4 the route crosses itself 0 or 1 times, with 5 up to 3 times")
p.add_argument("--task", choices=["figure", "gap", "odd", "line", "boundary", "letter", "cluster", "count", "arrow", "side", "which", "glyph", "rows", "path", "chart", "inside", "relation", "enclosed", "inout", "shift", "groups", "compose", "trail", "tally"], default="figure",
               help="figure: which figure do the targets form; gap: the targets form a square outline with one symbol missing on one "
                    "side (its place is taken by a distractor), which side is broken (grid layout); odd: odd-one search, a single "
                    "target among the distractors (scattered), in which quadrant of the image is it; line: the targets lie on one "
                    "straight line, how does it run; boundary: one region of targets and one of distractors (grid), how does the "
                    "border run; letter: the targets form a large capital letter (grid); cluster: a small group of targets, in "
                    "which quadrant; count: how many targets (3-8); arrow: seven targets form an arrowhead, which way does it "
                    "point; side: eight targets all lie in one half of the image (at the density of the rest), which half; "
                    "path: hidden-path tracing, a grid in which a path of targets leads from the start S on the left to one of three "
                    "exits A, B, C on the right (the other two exits have dead-end pieces), which exit is reached")
p.add_argument("--whole_symbols", action="store_true",
               help="(12-13 17:35) scattered pictures of the released test split: the small random shift of the targets (0.08 symbol sizes) is drawn again "
                    "until every target's tile lies on the page and no two target tiles overlap; a background symbol is not placed where its tile would overlap another tile (17:36: 60 px apart still lets two tiles share a corner). Without it (all dev runs) a target at the edge can reach "
                    "up to 3.8 px beyond the page, and two neighbours of the cross (half a step = 1.1 symbol sizes apart) can come within 45 px: of 300 "
                    "test items 11 had a tile beyond the page, 24 crosses had overlapping tiles (one with two digits merged, two with a W clipped).")
p.add_argument("--even_pairs", action="store_true",
               help="(12-13 17:00; full test set, 300 items a task, 'every pair equally often') the plan of the released test split: every ordered "
                    "(target, background) pair equally often to within one, the answers in equal shares over all items (to within one) and, inside a pair, "
                    "as evenly as its items allow; see even_plan(). Not with --role_mix.")
p.add_argument("--role_mix", type=float, nargs=4, default=None, metavar=("PB", "BP", "PP", "BB"),
               help="digits9: the share of items (any unit) whose (target / background) digits are (pattern class / background class), "
                    "(background / pattern), (pattern / pattern), (background / background); classes of looks.GREY_ORDER. Every "
                    "digit is target in some items and background in others, but each has a majority role. Default (not "
                    "given): every ordered pair equally often")
p.add_argument("--mixed", action="store_true",
               help="scattered layouts: the background is made of two different digits (the second one from the same class of "
                    "looks.GREY_ORDER as the first), instead of one")
p.add_argument("--kinds", type=int, choices=[2, 3, 4], default=2,
               help="(12-09) kinds of symbols in a picture: 2 = the target and one background kind (default, as before); 3 / 4 = the background "
                    "is made of two / three kinds: the pair's own distractor and one / two more, drawn per item from the other symbols of the set "
                    "(letters: only letters whose colour in let14_syn differs from the colours already in the picture). Every background place takes "
                    "one of the kinds at random, each kind at least once. All tasks and layouts; --set digits9 or letters. Files: ..._kinds<k>")
p.add_argument("--inout_sides", action="store_true",
               help="inout (12-07): five answers instead of two - the single target is inside the square, or above / below / left / right of it "
                    "(beside one of the three middle places of that side, one free cell between it and the outline, as inside). Files are named inout_..._sides")
p.add_argument("--gap_letters", action="store_true",
               help="gap (12-07): the letters A-D stand inside the square, one next to the middle of each side (in the place of a background digit, in every "
                    "kind of picture; which letter stands at which side changes from item to item), and the question asks for the letter next to the "
                    "broken side: no side has to be named. The right letter cycles A, B, C, D. Files are named gap_..._lettered")
p.add_argument("--gap_width", type=int, default=1, choices=[1, 2, 3],
               help="gap (12-07): how many neighbouring targets are missing on the broken side (never a corner; at least one target stays between "
                    "the corners, so width 3 uses squares of side 7 only). 1 = the task as it was. Files of width 2 / 3 are named gap_..._gapw2 / _gapw3")
p.add_argument("--no_dead_ends", action="store_true",
               help="path (12-07): only the path itself is made of targets, the other two exits have no dead-end pieces: the exit can be read off "
                    "where the line of targets ends, without following it step by step. Files are named path_..._open")
p.add_argument("--targets_only", action="store_true", help="leave the distractors out (can the model do it when nothing is in the way?)")
p.add_argument("--letter_pairs", nargs="+", default=["b/d", "p/q", "b/p", "d/q", "n/u", "M/W", "E/F", "O/Q", "P/R", "I/T", "D/O"],
               help="(12-08) --set letters: the pairs of letters, each used in both orders as (target, distractor). Default: the same strokes in "
                    "another arrangement (mirror image or turned: b/d p/q b/p d/q n/u M/W) and one stroke more (E/F O/Q P/R I/T D/O)")
p.add_argument("--letter_font", default="sans", help="--set letters: the font of the letters (scene_lib.FONT_FILES; sans = DejaVu Sans Bold)")
p.add_argument("--set", choices=["digits", "digits9", "shapes", "letters"], default="digits",
               help="digits: 2 and 5 only; digits9: every ordered pair of the digits 1-9 as (target, distractor), 72 pairs; shapes: pairs of --shapes")
p.add_argument("--layout", choices=["scattered", "grid"], default="scattered")
p.add_argument("--trail_scatter", action="store_true",
               help="(12-18 22:30) trail without a grid: the way points keep the places of their cells (where the crossings were "
                    "checked), the background symbols stand at random places as in the figure task (--n_symbols, --apart; no tile over another). File names: trail_<set>_scattered...")
p.add_argument("--trail_mix", action="store_true",
               help="(12-18 22:55) trail: every item draws its own symbols - a set of way points + 1 background from "
                    "one class (letters: the lower-case letters b d n p q u, or the capitals of the pairs; digits: one class), every pair of the set allowed by "
                    "--min_ink and at least --trail_mix_gap apart in the colours of the mapping; the background and the order of the way points at random. "
                    "Without the flag: the fixed way points (--trail_way) and one of two backgrounds, as before.")
p.add_argument("--trail_mix_gap", type=float, default=33.0,
               help="--trail_mix: least CIELAB distance between the mapping colours of any two symbols of a picture. 33 = just under the closest pair the "
                    "fixed trail pictures already hold (d brown / n orange, 34.0); it leaves out E/P (12), T/W (30) and the digits 5/8 (28).")
p.add_argument("--tally_top", type=int, nargs=2, default=[4, 6],
               help="tally: smallest and largest number of targets in the row that has the most (7 columns: a row holds 0-7; the other rows hold 1 .. top - 1)")
p.add_argument("--frame", default=None, choices=["nomarks", "filled", "ring", "letters", "rows"],          # letters (12-13 04:50): ring + the letters S, A, B, C beside rows drawn per item (other tasks than path; the question does not speak of them)
               help="(12-13; why the unchanged model cannot copy the path pictures) picture variants, one difference each: nomarks = path without the "
                    "letters S, A, B, C; filled = path with the empty cells around the grid filled with the background symbol (the letters stay); "
                    "ring = another grid task drawn like the path grid, one empty cell on every side; rows (12-14) = another grid task (compose, trail) with "
                    "tally's row marks: one empty cell on every side and every row's mark (A-G; letter pictures 1-7) at its left and its right; the "
                    "question says so in tally's words, after the sentence that names the symbols. Use with --grid 7.")
p.add_argument("--coloured", action="store_true")
p.add_argument("--schemes", nargs="+", default=None,
               help="other ways of giving the two kinds different colours, each run on the same items (model loaded once): "
                    + ", ".join(f"{k} = target {t}, distractor {d}" for k, (t, d) in {
                        "red_black": ("red", "black"), "red_grey100": ("red", "grey 100"), "red_grey170": ("red", "grey 170"),
                        "red_grey220": ("red", "grey 220"), "black_grey170": ("black", "grey 170"), "black_grey220": ("black", "grey 220")}.items()))
p.add_argument("--ask_colour", action="store_true",
               help="with --coloured: ask for the figure formed by the red symbols instead of naming the kind of symbol")
p.add_argument("--label", default="", help="added to the names of the result files")
p.add_argument("--split", default="test", help="--model export: name of the split written (give --seed 1 for dev, 0 for test)")
p.add_argument("--n_symbols", type=int, default=48, help="scattered layout: symbols in the picture")
p.add_argument("--n_background", type=int, default=None,
               help="scattered layout, figure task: the number of DISTRACTORS (the picture then holds the figure's targets + this many); "
                    "default: --n_symbols symbols in all (48: 35 to 42 distractors with the 6 to 13 targets of the shapes). 12-09: 10 / 20 / 30 "
                    "tried against the default; use with a --figures_name of its own")
p.add_argument("--apart", type=float, default=1.25, help="scattered layout: least distance between symbols, in symbol sizes")
p.add_argument("--step", type=float, default=2.2, help="scattered layout: distance between neighbouring points of the figure, in symbol sizes")
p.add_argument("--grid", type=int, default=10)
p.add_argument("--jitter", type=int, default=3)
p.add_argument("--n_items", type=int, default=None, help="default 240; 288 for digits9 (every ordered pair with every figure or side once)")
p.add_argument("--colour", default="black")
p.add_argument("--max_new_tokens", type=int, default=400, help="room for models that reason before they answer")
p.add_argument("--batch_size", type=int, default=8)
p.add_argument("--rows_cap", type=int, default=0,
               help="(12-17 23:15) the most rows of a batch, whatever --batch_size says (0: no cap). The lanes of logs/n14_step2.sh put --batch_size last on the "
                    "command line, so a cell line cannot lower it; this option can. For the Mistral models: their cells that ran as one batch of 100 rows on an H200 card fell (log entry 615).")
p.add_argument("--answer_only", action="store_true",
               help="(12-08) every task and every model: the question ends with 'Reply with the answer only, without any explanation.' (as --direct, "
                    "which leaves path out). For replies that are judged as written: without it Ministral starts to explain and the reply is cut off")
p.add_argument("--open", action="store_true",
               help="figure, free response (12-08): the options are not listed; the question ends with 'Answer with one word.' Use without "
                    "--choice and with a label of its own (the rows keep the model's reply; free_read.py judges it)")
p.add_argument("--listed", action="store_true",
               help="with --open (12-09): the question is the open one ('What shape do the <target>s form?') but ends with the list of the shapes "
                    "in use ('Answer with one of: square, triangle, ...') instead of 'Answer with one word.'; the reply is generated and judged "
                    "from its text as with --open. Use a label of its own")
p.add_argument("--locate", action="store_true",
               help="with --open (12-09): the model is asked to say where the targets are before it names the shape: 'First describe "
                    "where the <target>s are in the image. Then name the shape the <target>s form. End your reply with \"Shape: <one word>\".' "
                    "Use without --answer_only and --listed, with enough --max_new_tokens and a label of its own; logs/figloc_read.py reads the "
                    "word after the last 'Shape:'")
p.add_argument("--figure_variants", nargs="+", default=[],
               help="with --figures: <shape>=<drawing> ..., another drawing of a shape (VARIANTS: rectangle r31 r41 r4075 r415 r415f r315f, diamond d12 dtall8 "
                    "dtall12 dfill13 dfill9); the shape's name and answer stay. Use with a --figures_name of its own")
p.add_argument("--figures_name", default=None,
               help="with --figures: the name of this set of shapes in the result files (_shapes<name>); default = the number of shapes. "
                    "12-09: 7r = square triangle diamond cross circle rectangle heart (the star leaves, the rectangle comes), kept apart "
                    "from the files of the 12-08 set with the star (_shapes7)")
p.add_argument("--choice", action="store_true",
               help="forced choice: the answer is the option whose first token is the most likely first token of the reply (one "
                    "forward pass, nothing is generated). For tasks where the models otherwise narrate a long walk and never "
                    "answer (path)")
p.add_argument("--variant", default=None, choices=["where", "check", "named", "asked", "hint", "most", "asgroups"],
               help="path and gap: another wording of the question (VARIANTS), to find out whether the wording keeps the models from "
                    "solving the task. where: the places of the answers are spelled out; check: the model is told to check each "
                    "number on the path / on each side before it answers (use without --choice and with more --max_new_tokens)")
p.add_argument("--inner", type=int, nargs=2, default=[1, 3],
               help="enclosed: smallest and largest side (in cells) of the room inside the hidden rectangle")
p.add_argument("--one_image", action="store_true",
               help="shift: the two pictures are shown side by side in ONE image (first on the left, second on the right, on a white "
                    "square of twice the side) instead of as two images, for models that do not compare two images")
p.add_argument("--direct", action="store_true",
               help="add 'Reply with the answer only, without any explanation.' to the question (not for path, whose question "
                    "already asks for one letter only). For models that otherwise reason at length and run out of tokens "
                    "before they answer (Qwen3.8 with thinking switched off)")
p.add_argument("--stroke", type=float, default=1.0, help="thickness of the digits' strokes, as a multiple of the usual one (a heavier colour signal)")
p.add_argument("--blob", action="store_true",
               help="every symbol is a filled disc of its colour instead of a digit: a display of coloured dots, the colour "
                    "signal at its strongest. A probe of whether the model can read a figure from colour at all")
p.add_argument("--page", default="white", help="colour of the page (default white), e.g. a mid grey on which dark AND light digits are clearly visible")
p.add_argument("--scale", type=float, default=1.0,
               help="the picture is shrunk to this share of its side before the model gets it (0.5: 256 x 256). A probe: does "
                    "the model read a figure from colour when the fine detail of the digits is gone? (models with a fixed "
                    "input size enlarge it again, so for them it is a blur)")
p.add_argument("--draw_scale", type=float, default=1.0,
               help="scattered layout: the scene is DRAWN at this share of its size around the middle of the page (digits of "
                    "symbol x share pixels with crisp strokes at the scaled places), not shrunk by resampling: the twin of "
                    "--scale 0.5 --canvas without its smoothing")
p.add_argument("--smooth", type=int, default=1,
               help="scattered layout: the picture is drawn at this many times its size and brought down to 512 x 512 by resampling, "
                    "so that the strokes have soft (anti-aliased) edges at the usual digit size; 1 = hard pixel edges as before")
p.add_argument("--canvas", action="store_true",
               help="with --scale: the shrunk picture is put in the middle of a white page of the original size. For models with a "
                    "fixed input size (Gemma 3: always 256 image tokens): the digits then get smaller against the image tokens")
p.add_argument("--first", type=int, default=None,
               help="run only the first N items of the set (the items are in a fixed random order, so this is a random part of the same items; for costly runs such as a model that thinks before it answers)")
p.add_argument("--attn_from", default=None,
               help="(12-12) with SYN_THINK=1 and SYN_EAGER=1: no reply is generated. The recorded reply of that label (thinking and answer) is given back to the "
                    "model after the item's prompt, and for every token of the reply the share of attention on the IMAGE tokens is read (per layer, mean over "
                    "heads; the position that wrote the token). Written to results/<model>/diag/think_attn_<file>.npz / .json. Give --prefill as the recorded run had it.")
p.add_argument("--preface", default=None, choices=["item", "all", "black", "same"],          # (12-21) from the branch claude/preface-baseline (commit 7456b76)
               help="the mapping written out before the question (colour_text.py; the baseline 'textual colour prompting'): item = the symbols of the "
                    "item's picture, all = every symbol of the mapping; black, same: a reference and a control. Give the run a --label")
p.add_argument("--prefill", default=None,
               help="(12-12) with SYN_THINK=1: the model's thinking is started with a first-person sentence (a key of PREFILLS) and the model continues it. "
                    "The form of 'Thinking Intervention' (Wu et al., NeurIPS 2025 workshop paper): an instruction placed inside the thinking is followed where the same "
                    "instruction in the user's turn is not. The saved reply starts with the sentence. A label of its own.")
p.add_argument("--place", default="think", choices=["think", "prompt"],
               help="(12-13) where the sentence of --prefill goes: think = the model's thinking starts with it (as before); prompt = the same sentence is put "
                    "into the user's turn, between the question and the answer-only sentence ('Start your thinking with these words and go on from "
                    "them: ...'), and the thinking starts by itself. A label of its own.")
p.add_argument("--grow", type=int, default=0,
               help="(12-14) the thinking up to a high cap (--max_new_tokens) in pieces of this many new tokens: after every piece the tokens of the unfinished "
                    "rows are saved (<result file>.grow.json), so a later job goes on where this one stopped. 0 = off")
p.add_argument("--grow_caps", type=int, nargs="+", default=[8192, 16384, 32768],
               help="with --grow: the lengths at which the share of thinkings that the model closed itself is checked (multiples of --grow)")
p.add_argument("--grow_stop", type=float, default=0.95,
               help="with --grow: at the first of --grow_caps where at least this share of the rows was closed by the model, the rows still open are closed "
                    "there (the budget close) and the cell ends: that cap is the smallest one the rule accepts")
p.add_argument("--only", type=int, default=0, help="(12-14) use only the first N of the selected items (after --skip / --first); 0 = all")
p.add_argument("--sample", action="store_true",
               help="(12-14) with --grow: decode with the sampling settings that the model ships (its generation_config.json; the values of its card "
                    "where it ships none) and seed --seed, in place of greedy decoding")
p.add_argument("--sample_set", type=float, nargs=4, default=None, metavar=("TEMPERATURE", "TOP_P", "TOP_K", "PRESENCE"),
               help="with --sample: these values in place of the shipped ones (dry runs with a model that is not in the table)")
p.add_argument("--loop_fill", action="store_true",
               help="with --grow (12-17, InternVL3.5): after every piece, a row whose last tokens repeat exactly (at least 4 periods and at "
                    "least 512 tokens) is not generated further: its tokens are filled with the repeated part up to the last cap and it gets the budget close like "
                    "every row open at the cap. Greedy decoding only. Detected rows: <result file>.loops.jsonl (length at detection, period)")
p.add_argument("--grow_from", default=None,
               help="with --grow: the label of a finished cell with a lower cap. Its rows that the model ended are taken over, and its rows closed at its cap "
                    "go on from their kept tokens (<its result file>.grow.kept.json), so a higher cap does not generate the first part again")
p.add_argument("--cuts", type=int, nargs="+", default=None,
               help="(12-12) with --cut_from <label> and SYN_THINK=1: the answer at earlier thinking budgets, from the recorded thinking of that label (no new thinking is "
                    "generated). One result file per cut, label <cut_from>c<cut>. A cut larger than the recorded budget copies the rows and counts their thinking tokens.")
p.add_argument("--cut_from", default=None, help="the label of the recorded thinking run that --cuts reads")
p.add_argument("--answer_again", default=None,
               help="(12-16) GLM-4.1V with SYN_THINK=1: no new thinking. Every row of the finished --grow cell with this label is given back to the model (the "
                    "prompt, then the recorded thinking and its closing tag; a row closed at the budget: its kept tokens and the budget close) and the ANSWER "
                    "is generated again up to the model's own end token, at most --ans_tokens tokens. Reason: the answer of a --grow row ends with its first "
                    "line, at the latest 24 tokens after the thinking (ans_stop_, made for InternVL 3.5); GLM-4.1V often begins its answer with a sentence of "
                    "explanation and was cut before the answer itself (dev, black: 36%% of the path rows, 31%% trail, 18%% compose, 14%% tally). The rows keep "
                    "their recorded fields and get answer_tokens, answer_ended and boxed (the text between the model's box marks: its own marking of the "
                    "final answer). A label of its own.")
p.add_argument("--ans_tokens", type=int, default=1024,
               help="with --answer_again: the most tokens an answer gets (a cap for an answer that does not end; such rows carry answer_ended false)")
p.add_argument("--skip", type=int, default=0,
               help="(12-11) leave out the first N items of the set (with --first M: items N .. N+M-1); for choosing a setting on items that are not the reported ones")
p.add_argument("--hint", default=None, choices=["A", "B", "C", "D"],
               help="(12-11) a sentence between the question and the answer-only sentence that tells the model how to "
                    "think: take the targets out as one group by their colour, then solve the task on the group. A: colour grouping stated plainly; B: the same "
                    "procedure as a grapheme-colour synesthete's. For runs with the model's thinking on (SYN_THINK=1); a label of its own.")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--figures", nargs="+", default=None,
               help="(12-08) figure task, scattered layout: the shapes of the set, in equal shares (default: square triangle diamond cross); "
                    "any key of POINTS, e.g. L T X H line arrow. The file names get _shapes<number of shapes>.")
args = p.parse_args()
if args.rows_cap:
    args.batch_size = min(args.batch_size, args.rows_cap)
if "mistral" in args.model.lower():
    # (12-18 01:25) Mistral models: at most 45 pictures of 512 px in a batch. Their vision encoder (transformers models/pixtral/modeling_pixtral.py) joins the
    # patches of ALL pictures of a batch into one sequence and builds an attention mask of (patches of the batch)^2 elements. A 512-px picture is resized to
    # 532 px = 38 x 38 = 1,444 patches (patch 14, merged 2 x 2); with 46 pictures the mask passes 2^32 elements and the rows behind element 2^32 are computed
    # wrongly: of B pictures the first 2^32 / (1444^2 * B) stay right (100 pictures: 20.6; 55: 37.4; 46: 44.8). Seen in the replies: the 100-row cells agree
    # with their 45-row repeats on items 0-19 and differ from item 20 on; in six 55-row cells rows 38-54 are right far less often (log entry 618).
    args.batch_size = min(args.batch_size, 45)
assert not (args.sample or args.sample_set) or (args.grow and args.sample), "--sample needs --grow; --sample_set needs --sample"
assert not args.preface or not (args.real_items or args.ask_colour), "--preface: the generated items and their own question only"
INK = json.load(open(args.ink_table)) if args.min_ink else None


def together(a, b):
    """--min_ink: may these two kinds of symbols stand in one picture (always, without the flag)."""
    return INK is None or min(INK[a], INK[b]) >= args.min_ink * max(INK[a], INK[b])


PLACED = args.prefill if args.place == "prompt" else None          # (12-13) --place prompt: the sentence is given in the user's turn, not as a prefill
if PLACED:
    args.prefill = None
if args.gap_width > 1:          # the question names the number of missing targets
    assert "a {t} is missing" in GAP
    GAP = GAP.replace("a {t} is missing", {2: "two", 3: "three"}[args.gap_width] + " neighbouring {t}s are missing")
if args.gap_letters:          # the answer is a letter printed in the picture
    assert args.task == "gap" and "Which side is broken? Answer with one of: top, bottom, left, right." in GAP
    GAP = GAP.replace("Which side is broken? Answer with one of: top, bottom, left, right.",
                      "Inside the square there are four letters, A, B, C and D, one next to the middle of each side. Which letter is next to the "
                      "broken side? Answer with one letter only: A, B, C or D.")
args.n_items = args.n_items or (288 if args.set == "digits9" else 240)
if args.task in ("gap", "boundary", "letter", "rows", "path", "chart", "inside", "relation", "enclosed", "inout", "shift", "groups", "compose", "trail", "tally"):
    args.layout = "scattered" if args.task == "trail" and args.trail_scatter else "grid"
if args.figures:
    assert args.task == "figure" and args.layout == "scattered" and all(f in POINTS for f in args.figures), args.figures
    FIGURES = list(args.figures)
    for v_ in args.figure_variants:
        POINTS[v_.split("=")[0]] = VARIANTS[v_.split("=")[0]][v_.split("=")[1]]
    assert not args.figure_variants or args.figures_name, "--figure_variants: give the set a --figures_name"
ANSWERS = {"gap": SIDES, "odd": QUADRANTS, "cluster": QUADRANTS, "line": LINES, "boundary": LINES, "letter": LETTERS, "count": COUNTS,
           "arrow": DIRECTIONS, "side": HALVES, "which": list("123456789"), "glyph": LETTERS, "rows": ["rows", "columns"], "path": EXITS,
           "chart": ["left", "middle", "right"], "inside": ["inside", "above", "below", "left", "right"],
           "relation": ["inside", "above", "below", "left", "right"], "enclosed": EXITS, "inout": ["inside", "outside"],
           "shift": ["up", "down", "left", "right"],
           "groups": [str(k_) for k_ in range(args.groups_range[0], args.groups_range[1] + 1)],
           "compose": [str(k_) for k_ in sorted(set(list(range(args.compose_inside[0], args.compose_inside[1] + 1)) * (args.compose_ask != "outside") + list(range(args.compose_outside[0], args.compose_outside[1] + 1)) * (args.compose_ask != "inside")))],
           "trail": [str(k_) for k_ in range((args.trail_points - 2) * (args.trail_points - 3) // 2 + 1)],
           # (12-13 14:55) letter pictures: the rows are marked 1-7 (the letter pairs hold D, E and F, so A-G cannot mark the rows)
           "tally": [str(k_ + 1) for k_ in range(args.grid)] if args.set == "letters" else list("ABCDEFG"[:args.grid])}.get(args.task, FIGURES)
if args.gap_letters:
    ANSWERS = list("ABCD")
if args.inout_sides:
    assert args.task == "inout"
    ANSWERS = ["inside", "above", "below", "left", "right"]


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


def role_plan():
    """--role_mix: for every item its (target, background) pair and a number that sets its answer (number % answers).
    Inside each kind of pair the ordered pairs are used in turn (each round in a new order); the answers come in equal
    shares over all items and, to within one, inside each kind."""
    import looks as lk
    P, B = lk.GREY_ORDER[:4], lk.GREY_ORDER[4:]
    groups = [[(t, d) for t in P for d in B], [(t, d) for t in B for d in P], list(itertools.permutations(P, 2)), list(itertools.permutations(B, 2))]
    exact = np.array(args.role_mix) / sum(args.role_mix) * args.n_items
    counts = np.floor(exact).astype(int)
    for k in np.argsort(-(exact - counts))[:args.n_items - counts.sum()]:          # largest remainders get the items left over
        counts[k] += 1
    r = np.random.RandomState(args.seed + 101)
    plan = []
    for prs, n_k in zip(groups, counts):
        order = [prs[k] for _ in range(-(-n_k // len(prs))) for k in r.permutation(len(prs))][:n_k]          # every round of the pairs in a new order
        plan += [(pair, len(plan) + j) for j, pair in enumerate(order)]          # the running number over all items: equal shares of the answers
    return [plan[k] for k in r.permutation(len(plan))]


def even_plan(pairs):
    """--even_pairs: for every item its (target, background) pair and a number that sets its answer (number % answers).
    Every ordered pair gets n_items // pairs items; the items left over go to as many different pairs, drawn so that no symbol is
    the target (or the background) of more than ceil(left over / symbols) of them. The items of a pair take consecutive numbers,
    so a pair's answers differ as far as the answers reach and all answers come in equal shares (to within one) over the set.
    The order of the items is a random permutation."""
    from collections import Counter
    assert not args.role_mix
    r = np.random.RandomState(args.seed + 211)
    P, left = len(pairs), args.n_items % len(pairs)
    more = []
    if left:
        cap = -(-left // len({s_ for p_ in pairs for s_ in p_}))
        found_ = False
        # (12-14 01:40) with --min_ink the pairs are not all pairs of the symbols (1 is a target only against 7), so the cap may have no draw: the
        # smallest cap that has one is taken. Without --min_ink one cap and the same draws as before.
        for cap_ in ([cap] if not args.min_ink else range(cap, left + 1)):
            for _ in range(200000):
                more = [pairs[k] for k in r.permutation(P)[:left]]
                if max(Counter(t for t, _ in more).values()) <= cap_ and max(Counter(d for _, d in more).values()) <= cap_:
                    found_ = True
                    break
            if found_:
                break
        if not found_:
            raise SystemExit("even_plan: no draw of the left-over pairs within the cap")
    plan = []
    for k in r.permutation(P):
        plan += [(pairs[k], len(plan) + j) for j in range(args.n_items // P + (pairs[k] in more))]
    assert len(plan) == args.n_items
    return [plan[k] for k in r.permutation(len(plan))]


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


def components(cells, diagonal=False):
    """The number of groups of cells joined side by side (diagonal: or corner to corner)."""
    cells, n = set(map(tuple, cells)), 0
    steps = ((1, 0), (-1, 0), (0, 1), (0, -1)) + (((1, 1), (1, -1), (-1, 1), (-1, -1)) if diagonal else ())
    while cells:
        n += 1
        stack = [cells.pop()]
        while stack:
            r, c = stack.pop()
            for dr, dc in steps:
                if (r + dr, c + dc) in cells:
                    cells.remove((r + dr, c + dc)); stack.append((r + dr, c + dc))
    return n


def point_to_line(p_, a, b):
    """Distance from the point p_ to the straight line piece a - b (cells as (row, column))."""
    d0, d1 = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p_[0] - a[0]) * d0 + (p_[1] - a[1]) * d1) / (d0 * d0 + d1 * d1)))
    return float(np.hypot(p_[0] - a[0] - t * d0, p_[1] - a[1] - t * d1))


def lines_cross(a, b, c, d):
    """The straight line pieces a - b and c - d: (do they cross inside both, how far along a - b, how far along c - d)."""
    r0, r1, s0, s1 = b[0] - a[0], b[1] - a[1], d[0] - c[0], d[1] - c[1]
    den = r0 * s1 - r1 * s0
    if den == 0:
        return False, None, None
    t = ((c[0] - a[0]) * s1 - (c[1] - a[1]) * s0) / den
    u = ((c[0] - a[0]) * r1 - (c[1] - a[1]) * r0) / den
    return (0 < t < 1 and 0 < u < 1), t, u


def colour_gap(h1, h2):
    """CIELAB distance (D65) of two colours given as #rrggbb."""
    def lab(h):
        v = np.array([int(h[k_:k_ + 2], 16) for k_ in (1, 3, 5)]) / 255
        v = np.where(v > 0.04045, ((v + 0.055) / 1.055) ** 2.4, v / 12.92)
        x = v @ np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]]).T / np.array([0.95047, 1, 1.08883])
        f = np.where(x > 0.008856, np.cbrt(x), 7.787 * x + 16 / 116)
        return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])
    return float(np.linalg.norm(lab(h1) - lab(h2)))


def trail_crossings(pts):
    """The route pts[0] -> pts[1] -> ...: (how often it crosses itself, is the picture clear). Clear: way points at least 2.5 cells apart; a
    crossing lies in the middle 60% of both lines and every end of the two lines is at least one cell from the other line; two lines that do
    not cross stay at least 1.5 cells apart; the route turns by at least 30 degrees away from the line it came along."""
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
    pairs = ([("2", "5"), ("5", "2")] if args.set == "digits" else list(itertools.permutations("123456789", 2)) if args.set == "digits9"
             else [o for p_ in args.letter_pairs for o in (tuple(p_.split("/")), tuple(p_.split("/"))[::-1])] if args.set == "letters"          # (12-08) letters as the symbols
             else list(itertools.permutations(args.shapes, 2)))
    if args.min_ink:          # (12-14) only pairs that may stand together and leave room for the further kinds this picture holds (need_)
        assert args.set in ("digits9", "letters")
        import looks as lk0_
        pool0_ = sorted({x for p_ in args.letter_pairs for x in p_.split("/")}) if args.set == "letters" else list("123456789")
        col0_ = lk0_.LOOKS["let14_syn"] if args.set == "letters" else {x: x for x in pool0_}

        # (12-14 02:00) a pair is used wherever its picture can be filled: 1/7 and 4/7 pass the line but no third kind
        # may stand with them, so they come only where the picture holds two kinds (figure, path, tally on the easy level: 4 of 44 ordered pairs)
        need_ = args.kinds - 2 + (args.task == "compose")

        def roomy(t, d):
            c = [x for x in pool0_ if col0_[x] not in (col0_[t], col0_[d]) and together(x, t) and together(x, d)]
            return need_ == 0 or (len(c) > 0 if need_ == 1 else any(col0_[x] != col0_[y] and together(x, y) for x, y in itertools.combinations(c, 2)))
        pairs = [q for q in pairs if together(*q) and roomy(*q)]
    plan = role_plan() if args.role_mix else even_plan(pairs) if args.even_pairs else None
    pair_at = (lambda i: plan[i][0]) if plan else (lambda i: pairs[(i // 4) % len(pairs)])
    ans_at = (lambda i, n: plan[i][1] % n) if plan else (lambda i, n: i % n)
    items = []
    jit = lambda n_: rng.randint(-args.jitter, args.jitter + 1, size=(n_, n_, 2)).tolist()      # noqa: E731
    if args.task == "chart":           # a hidden chart on the grid: three bars on the bottom row, or a line from the left to the right edge
        n = args.grid
        for i in range(args.n_items):
            (target, distractor), k = pair_at(i), ans_at(i, 6)
            answer, kind = k % 3, ("bars", "line")[k // 3]
            if kind == "bars":         # the tallest bar stands in the left, middle or right third; the other two are at least two cells shorter
                third = n // 3
                cols = [int(rng.randint(j * third, (j + 1) * third - (1 if j < 2 else 0))) for j in range(3)]      # never side by side
                top = int(rng.randint(4, n))
                low = rng.choice(np.arange(1, top - 1), 2, replace=False).tolist()
                heights = [top if j == answer else int(low.pop()) for j in range(3)]
                cells = [(n - 1 - h, c) for c, hgt in zip(cols, heights) for h in range(hgt)]
            else:                      # one target per column; the line rises to its highest point (in the left, middle or right third) and falls again
                lo, hi = [(0, 2), (n // 2 - 1, n // 2 + 2), (n - 2, n)][answer]          # two columns lie between the places that count as left, middle and right
                peak, top = int(rng.randint(lo, hi)), int(rng.randint(n - 3, n))
                cells = [(n - 1 - max(top - abs(c - peak), 0), c) for c in range(n)]
            items.append({"id": i, "figure": ANSWERS[answer], "chart": kind, "target": target, "distractor": distractor, "extent": 0,
                          "cells": sorted(cells), "jitter": jit(n), "seed": 0})
        return items
    if args.task == "inside":          # a closed outline of targets (square or diamond, 5 x 5) and one black dot: inside it, or on one of its four sides
        n, e = args.grid, 5
        for i in range(args.n_items):
            (target, distractor), k = pair_at(i), ans_at(i, 10)
            answer, kind = ANSWERS[k % 5], ("square", "diamond")[k // 5]
            r0, c0 = int(rng.randint(1, n - e)), int(rng.randint(1, n - e))          # at least one free row and column on every side
            ring = {(r0 + r, c0 + c) for r, c in outline(kind, e)}
            if answer == "inside":
                room = [(r0 + 2 + dr, c0 + 2 + dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if kind == "square" or abs(dr) + abs(dc) <= 1]
            else:
                rows_ = {"above": range(0, r0), "below": range(r0 + e, n)}.get(answer, range(r0, r0 + e))
                cols_ = {"left": range(0, c0), "right": range(c0 + e, n)}.get(answer, range(c0, c0 + e))
                room = [(r, c) for r in rows_ for c in cols_]
            dot = room[int(rng.randint(len(room)))]
            assert dot not in ring
            items.append({"id": i, "figure": answer, "outline": kind, "target": target, "distractor": distractor, "extent": e,
                          "cells": sorted(ring), "dot": list(dot), "jitter": jit(n), "seed": 0})
        return items
    if args.task == "relation":        # as inside, but the place of the dot says nothing: the dot lies in the middle 3 x 3 cells and the
        n, e = args.grid, 3            # outline (a 3 x 3 square) is put around it or on one of its sides; every answer is possible for every dot
        for i in range(args.n_items):
            (target, distractor), answer = pair_at(i), ANSWERS[ans_at(i, 5)]
            dr_, dc_ = int(rng.randint(n // 2 - 1, n // 2 + 2)), int(rng.randint(n // 2 - 1, n // 2 + 2))
            near = lambda v: int(rng.randint(max(0, v - e + 1), min(n - e, v) + 1))      # noqa: E731  a start so that the outline spans v
            if answer == "inside":
                r0, c0 = dr_ - 1, dc_ - 1
            elif answer == "above":    # the dot is above the figure: the figure lies below the dot
                r0, c0 = int(rng.randint(dr_ + 1, n - e + 1)), near(dc_)
            elif answer == "below":
                r0, c0 = int(rng.randint(0, dr_ - e + 1)), near(dc_)
            elif answer == "left":
                r0, c0 = near(dr_), int(rng.randint(dc_ + 1, n - e + 1))
            else:
                r0, c0 = near(dr_), int(rng.randint(0, dc_ - e + 1))
            ring = {(r0 + r, c0 + c) for r, c in outline("square", e)}
            assert (dr_, dc_) not in ring and all(0 <= r < n and 0 <= c < n for r, c in ring)
            items.append({"id": i, "figure": answer, "outline": "square", "target": target, "distractor": distractor, "extent": e,
                          "cells": sorted(ring), "dot": [dr_, dc_], "jitter": jit(n), "seed": 0})
        return items
    if args.task == "inout" and args.inout_sides:          # five answers: the single target in the middle of the square (5 x 5), or outside it beside one of
        n, e = args.grid, 5                                # the three middle places of a side; one free cell between it and the outline in every case
        for i in range(args.n_items):
            (target, distractor), answer = pair_at(i), ANSWERS[ans_at(i, 5)]
            k = int(rng.randint(1, e - 1))
            lo = lambda: int(rng.randint(2, n - e + 1))          # noqa: E731  (room for the single target before the square)
            hi = lambda: int(rng.randint(0, n - e - 1))          # noqa: E731  (room after the square)
            any_ = lambda: int(rng.randint(0, n - e + 1))        # noqa: E731
            if answer == "inside":
                a_, b_ = any_(), any_(); lone = (a_ + e // 2, b_ + e // 2)
            elif answer == "left":
                a_, b_ = any_(), lo(); lone = (a_ + k, b_ - 2)
            elif answer == "right":
                a_, b_ = any_(), hi(); lone = (a_ + k, b_ + e + 1)
            elif answer == "above":
                a_, b_ = lo(), any_(); lone = (a_ - 2, b_ + k)
            else:
                a_, b_ = hi(), any_(); lone = (a_ + e + 1, b_ + k)
            ring = {(a_ + r, b_ + c) for r, c in outline("square", e)}
            assert lone not in ring and 0 <= min(lone) and max(lone) < n
            items.append({"id": i, "figure": answer, "target": target, "distractor": distractor, "extent": e,
                          "cells": sorted(ring | {lone}), "lone": list(lone), "box": [a_, b_], "jitter": jit(n), "seed": 0})
        return items
    if args.task == "inout":           # nothing but digits: the targets form the outline of a square (5 x 5) and ONE more target stands alone,
        n, e = args.grid, 5            # in the middle of the square or outside it; in both cases exactly one cell lies between it and the outline
        ring_at = lambda a_, b_: {(a_ + r, b_ + c) for r, c in outline("square", e)}      # noqa: E731
        gap = lambda cell, ring: min(max(abs(cell[0] - r), abs(cell[1] - c)) for r, c in ring)      # noqa: E731
        fits = {}                      # for every cell: the squares it can be the middle of, and the squares it can stand beside
        for cell in [(r, c) for r in range(n) for c in range(n)]:
            ins = [(cell[0] - e // 2, cell[1] - e // 2)] if e // 2 <= min(cell) and max(cell) <= n - 1 - e // 2 else []
            out = [(a_, b_) for a_ in range(n - e + 1) for b_ in range(n - e + 1)
                   if not (a_ <= cell[0] < a_ + e and b_ <= cell[1] < b_ + e) and gap(cell, ring_at(a_, b_)) == 2]
            if ins and out:            # only cells where both answers are possible: the place of the single target says nothing
                fits[cell] = {"inside": ins, "outside": out}
        zone = sorted(fits)
        squares = sorted({b_ for v in fits.values() for b_ in v["inside"]})      # inside: every cell of the zone has its own square, each equally often
        # outside: (cell, square) pairs with weights such that every cell AND every one of these squares comes equally often, as it
        # does for inside (iterative proportional fitting) - so neither the place of the single target nor that of the square says anything
        W = np.array([[float(b_ in fits[cell]["outside"]) for b_ in squares] for cell in zone])
        for _ in range(500):
            W /= W.sum(1, keepdims=True) * len(zone)
            W /= W.sum(0, keepdims=True) * len(squares)
        assert np.allclose(W.sum(1), 1 / len(zone), atol=1e-6) and np.allclose(W.sum(0), 1 / len(squares), atol=1e-6)
        for i in range(args.n_items):
            (target, distractor), answer = pair_at(i), ANSWERS[ans_at(i, 2)]
            if answer == "inside":
                lone = zone[int(rng.randint(len(zone)))]
                box = fits[lone]["inside"][0]
            else:
                k = int(rng.choice(W.size, p=W.ravel() / W.sum()))
                lone, box = zone[k // len(squares)], squares[k % len(squares)]
            ring = ring_at(*box)
            assert lone not in ring and gap(lone, ring) == 2
            items.append({"id": i, "figure": answer, "target": target, "distractor": distractor, "extent": e,
                          "cells": sorted(ring | {lone}), "lone": list(lone), "jitter": jit(n), "seed": 0})
        return items
    if args.task == "enclosed":        # no conspicuous mark: three black letters A, B, C stand in cells of the middle of the grid (in place of
        n, (lo, hi) = args.grid, args.inner      # the digits there); the targets form the outline of a rectangle around exactly one of them
        zone = [(r, c) for r in range(2, n - 2) for c in range(2, n - 2)]
        apart = lambda a_, b_: max(abs(a_[0] - b_[0]), abs(a_[1] - b_[1]))      # noqa: E731
        for i in range(args.n_items):
            (target, distractor), answer = pair_at(i), ans_at(i, 3)
            while True:                # the letters never touch, so a rectangle around any one of them alone always exists: their places say nothing
                spots = [zone[k] for k in rng.choice(len(zone), 3, replace=False)]
                if all(apart(a_, b_) >= 2 for a_, b_ in itertools.combinations(spots, 2)):
                    break
            r_, c_ = spots[answer]
            while True:                # the size of the room first (so that the sizes come in similar shares), then one of its places
                h, w = int(rng.randint(lo, hi + 1)), int(rng.randint(lo, hi + 1))
                boxes = [(a_, c0) for a_ in range(max(1, r_ - h + 1), min(r_, n - 1 - h) + 1) for c0 in range(max(1, c_ - w + 1), min(c_, n - 1 - w) + 1)
                         if not any(a_ - 1 <= r <= a_ + h and c0 - 1 <= c <= c0 + w for k, (r, c) in enumerate(spots) if k != answer)]
                if boxes:
                    break
            a_, c0 = boxes[int(rng.randint(len(boxes)))]
            ring = {(r, c) for r in range(a_ - 1, a_ + h + 1) for c in range(c0 - 1, c0 + w + 1) if r in (a_ - 1, a_ + h) or c in (c0 - 1, c0 + w)}
            assert all(0 <= r < n and 0 <= c < n for r, c in ring) and not ring & set(spots)
            items.append({"id": i, "figure": EXITS[answer], "target": target, "distractor": distractor, "extent": max(h, w),
                          "cells": sorted(ring), "letters": [[e_, int(r), int(c)] for e_, (r, c) in zip(EXITS, spots)], "room": [h, w],
                          "jitter": jit(n), "seed": 0})
        return items
    if args.task == "shift":           # two pictures: a group of targets (one of the four figures, 5 x 5) has moved by two cells; nothing else changes
        n, e, by = args.grid, 5, 2
        for i in range(args.n_items):
            (target, distractor), k = pair_at(i), ans_at(i, 16)
            answer, kind = ANSWERS[k % 4], FIGURES[k // 4]
            dr, dc = {"up": (-by, 0), "down": (by, 0), "left": (0, -by), "right": (0, by)}[answer]
            r0 = int(rng.randint(max(0, -dr), n - e + 1 - max(0, dr)))
            c0 = int(rng.randint(max(0, -dc), n - e + 1 - max(0, dc)))
            first = sorted((r0 + r, c0 + c) for r, c in outline(kind, e))
            items.append({"id": i, "figure": answer, "outline": kind, "target": target, "distractor": distractor, "extent": e,
                          "cells": first, "cells2": [(r + dr, c + dc) for r, c in first], "jitter": jit(n), "seed": 0})
        return items
    if args.task == "groups":          # (12-12, task A) the targets stand in several separate groups (joined side by side); how many groups.
        n, near = args.grid, lambda q_, cells_: any(max(abs(q_[0] - r2), abs(q_[1] - c2)) <= 1 for r2, c2 in cells_)      # noqa: E731
        assert args.groups_cells[0] >= args.groups_range[1] * args.groups_min, "the number of targets must not depend on the number of groups"
        for i in range(args.n_items):          # two groups never touch, not even corner to corner: the answer is the same with either reading of "touch"
            (target, distractor), g = pair_at(i), int(ANSWERS[ans_at(i, len(ANSWERS))])
            for _ in range(20000):
                total = int(rng.randint(args.groups_cells[0], args.groups_cells[1] + 1))
                sizes = (args.groups_min + np.bincount(rng.randint(0, g, size=total - g * args.groups_min), minlength=g)).tolist()
                cells, fits = set(), True
                for s_ in sizes:
                    free = [(r, c) for r in range(n) for c in range(n) if not near((r, c), cells)]
                    if not free:
                        fits = False; break
                    grp = [free[int(rng.randint(len(free)))]]
                    while len(grp) < s_:
                        front = sorted({(r + dr, c + dc) for r, c in grp for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1))} - set(grp))
                        front = [q_ for q_ in front if 0 <= min(q_) and max(q_) < n and not near(q_, cells)]
                        if not front:
                            break
                        grp.append(front[int(rng.randint(len(front)))])
                    if len(grp) < s_:
                        fits = False; break
                    cells |= set(grp)
                if fits:
                    break
            assert fits and components(cells) == g == components(cells, True) and len(cells) == total
            items.append({"id": i, "figure": str(g), "target": target, "distractor": distractor, "extent": 0, "cells": sorted(cells), "sizes": sizes,
                          "jitter": jit(n), "seed": 0})
        return items
    def asked_(a_, b_, how_):          # (12-19) the form item i asks: a_ (as before), b_, or mix = half of the items each, drawn apart from the items' own numbers
        half_ = np.random.RandomState(args.seed + 7919).permutation(args.n_items)
        half_ = half_ % 2 if args.task != "compose" or args.compose_out_share == 0.5 else (half_ < round(args.compose_out_share * args.n_items)).astype(int)
        return [a_ if how_ == a_ else b_ if how_ == b_ else (a_, b_)[int(half_[i_])] for i_ in range(args.n_items)]
    if args.task == "compose":         # (12-12, task B) the targets form the outline of a square (5 x 5); a third digit stands in some cells
        n, e = args.grid, args.compose_square            # inside the square and in some outside it; how many of them are inside.
        assert args.set in ("digits9", "letters")
        # (12-12 17:05) letters: the counted letter is one whose colour in let14_syn differs from the target's and the background's (as --kinds does);
        # digits: every other digit, as before (the items of the digits set do not change)
        if args.set == "letters":
            import looks as lk_
            pool_, col_ = sorted({x for p_ in args.letter_pairs for x in p_.split("/")}), lk_.LOOKS["let14_syn"]
        else:
            pool_, col_ = list("123456789"), {x: x for x in "123456789"}
        asks_ = asked_("inside", "outside", args.compose_ask)
        for i in range(args.n_items):
            range_ = args.compose_inside if asks_[i] == "inside" else args.compose_outside          # (12-19) the answers of the form the item asks
            (target, distractor), k = pair_at(i), range_[0] + ans_at(i, range_[1] - range_[0] + 1)
            if args.compose_ask == "mix" and args.compose_out_share != 0.5:          # (12-19) equal shares inside each form: the item's place among the items of its form
                k = range_[0] + asks_[:i].count(asks_[i]) % (range_[1] - range_[0] + 1)
            others = [x for x in pool_ if col_[x] not in (col_[target], col_[distractor])]
            if args.min_ink:          # (12-14) the counted kind may stand with the target and the background; on the hard level a further kind must still find room
                others = [x for x in others if together(x, target) and together(x, distractor)]
                if args.kinds > 2:
                    others = [x for x in others if any(col_[y] not in (col_[target], col_[distractor], col_[x]) and all(together(y, z) for z in (target, distractor, x)) for y in pool_)]
            counted = others[int(rng.randint(len(others)))]
            a_, b_ = int(rng.randint(0, n - e + 1)), int(rng.randint(0, n - e + 1))
            ring = {(a_ + r, b_ + c) for r, c in outline("square", e)}
            inner = [(a_ + r, b_ + c) for r in range(1, e - 1) for c in range(1, e - 1)]
            outer = [(r, c) for r in range(n) for c in range(n) if not (a_ <= r < a_ + e and b_ <= c < b_ + e)]
            if asks_[i] == "inside":
                if args.compose_lures:          # (12-19) the number outside is its own draw
                    n_in, n_out = k, int(rng.randint(args.compose_outside[0], args.compose_outside[1] + 1))
                else:
                    total = int(rng.randint(max(args.compose_total[0], k), args.compose_total[1] + 1))          # the same range for every answer
                    n_in, n_out = k, total - k
            else:          # (12-19) outside: the answer is the number outside the square; the number inside is its own draw
                n_in, n_out = int(rng.randint(args.compose_inside[0], args.compose_inside[1] + 1)), k
            assert n_in <= len(inner) and n_out <= len(outer), (n_in, len(inner), n_out, len(outer))
            ins = [inner[j] for j in rng.choice(len(inner), n_in, replace=False)]
            out = [outer[j] for j in rng.choice(len(outer), n_out, replace=False)]
            items.append({"id": i, "figure": str(k), "ask": asks_[i], "target": target, "distractor": distractor, "extent": e, "cells": sorted(ring), "box": [a_, b_],
                          "counted": counted, "placed": [[counted, r, c] for r, c in sorted(ins + out)], "inside_cells": sorted(ins), "jitter": jit(n), "seed": 0})
        return items
    if args.task == "trail":           # (12-12, task C) the way points 1 ... m stand alone among one background digit; the route goes in straight
        n, m = args.grid, args.trail_points          # lines from the 1 to the 2, to the 3 ...; how often does it cross itself.
        assert args.set in ("digits9", "letters") and 4 <= m <= 6
        mix_sets = None
        if args.trail_mix:          # (12-18) every item its own way points and background: all sets of m + 1 symbols of one class that may stand together
            import looks as lk_
            assert args.min_ink and not args.trail_way and not args.hint, "--trail_mix: with --min_ink, without --trail_way / --hint"
            if args.set == "letters":
                colm_ = lk_.LOOKS["let14_syn"]; pool_ = sorted({x for p_ in args.letter_pairs for x in p_.split("/")})
                classes_ = [[x for x in pool_ if x.islower()], [x for x in pool_ if x.isupper()]]
            else:
                colm_ = lk_.LOOKS["id9_basic"]; classes_ = [list("123456789")]
            mix_sets = [[s_ for s_ in itertools.combinations(c_, m + 1)
                         if all(together(a_, b_) and colour_gap(colm_[a_], colm_[b_]) >= args.trail_mix_gap for a_, b_ in itertools.combinations(s_, 2))] for c_ in classes_]
            mix_sets = [x for x in mix_sets if x]
            if not mix_sets:
                raise SystemExit(f"--trail_mix: no set of {m + 1} symbols may stand together")
            print("--trail_mix: symbol sets per class", [len(x) for x in mix_sets], flush=True)
            grounds = None
        elif args.set == "letters":          # (12-13 19:20) the way points b, d, p, q; the background from the letters of another colour
            import looks as lk_
            assert m == len(WAY) or args.trail_mix          # (12-18 13:42) five way points: --trail_points 5 --trail_way b d n p q (four: b d p q as before)
            col_ = lk_.LOOKS["let14_syn"]
            grounds = [x for x in sorted({x for p_ in args.letter_pairs for x in p_.split("/")}) if col_[x] not in {col_[w_] for w_ in WAY}]
        else:
            grounds = [x for x in "123456789" if (x not in WAY if args.trail_way else int(x) > m)]
        if args.min_ink and not args.trail_mix:          # (12-14) the background may stand with every way point
            grounds = [x for x in grounds if all(together(x, w_) for w_ in WAY)]
            if not grounds:
                raise SystemExit("--min_ink: no background symbol may stand with the way points " + " ".join(WAY))
        for i in range(args.n_items):
            k = int(ANSWERS[ans_at(i, len(ANSWERS))])
            if mix_sets:          # the class in turn (letters: lower case, capitals), one of its sets, then a random order: the first is the background, the others the route
                cl_ = mix_sets[i % len(mix_sets)]
                set_i = cl_[int(rng.randint(len(cl_)))]
                way_i = [str(set_i[j_]) for j_ in rng.permutation(m + 1)]
                assert len(set(way_i)) == m + 1
            # (12-13 18:15) --even_pairs: every background digit equally often and with every answer equally often (the plan's running number: answer = number % answers,
            # background = the next digit of it); without the flag the draw of the dev items is unchanged
            # (19:25) an even number of backgrounds (letters: ten): the second answer starts half-way round the list, so that with 75 items per answer every
            # background still stands in 15 items (7 and 8 per answer); with five backgrounds (digits) nothing changes
            if not mix_sets:
                half_ = (len(grounds) // 2) * (plan[i][1] % len(ANSWERS)) if args.even_pairs and len(grounds) % 2 == 0 else 0
                distractor = grounds[(plan[i][1] // len(ANSWERS) + half_) % len(grounds)] if args.even_pairs else grounds[int(rng.randint(len(grounds)))]
            # (12-14 01:45) --min_ink leaves nine backgrounds for the letters (I is out): 75 items per answer are not a multiple of nine, and the line above
            # gives 18 / 16 items per background. Nine is odd, so answer = number % 2 and background = number % 9 run through all 18 combinations in
            # turn: 16 or 17 items per background, 8 or 9 per answer. Only where the line above is uneven (digits with three backgrounds: unchanged).
            if not mix_sets and args.even_pairs and args.min_ink and len(grounds) % 2 == 1 and (args.n_items // len(ANSWERS)) % len(grounds) != 0:
                distractor = grounds[plan[i][1] % len(grounds)]
            way_ = way_i[1:] if mix_sets else WAY
            if mix_sets:
                distractor = way_i[0]
            for _ in range(200000):
                pts = [(int(v) // n, int(v) % n) for v in rng.choice(n * n, m, replace=False)]
                found, clear = trail_crossings(pts)
                if clear and found == k:
                    break
            assert clear and found == k
            items.append({"id": i, "figure": str(k), "target": way_[0], "distractor": distractor, "extent": 0, "cells": [],
                          "placed": [[way_[j], r, c] for j, (r, c) in enumerate(pts)], "jitter": jit(n), "seed": 0})
            if args.trail_ask == "moves":          # (12-19) the same picture; asked: the moves along rows and columns from way point to way point
                items[-1].update({"figure": str(sum(abs(a_[0] - b_[0]) + abs(a_[1] - b_[1]) for a_, b_ in zip(pts[:-1], pts[1:]))), "ask": "moves", "crossings": str(k)})
        return items
    if args.task == "tally":           # (12-13 11:10) the rows carry the letters A, B, ... at both sides (drawn by
        n = args.grid                  # marks(), as the path picture's S, A, B, C); every row holds some targets among the background digit; which
        assert args.set in ("digits9", "letters") and n <= (9 if args.set == "letters" else 7)          # row has the most. The answer row holds top targets, every other row 1 .. top - 1, and at
        asks_ = ["most"] * args.n_items if args.tally_ask in ("count", "both") else asked_("most", "fewest", args.tally_ask)
        rng_c, used_c = np.random.RandomState(args.seed + 7927), {}          # (12-19) count: the asked row, drawn apart from the pictures's own numbers
        for i in range(args.n_items):                    # least one of them top - 1: the answer is decided by one symbol, so the rows have to be counted
            (target, distractor), k = pair_at(i), ans_at(i, n)
            top = int(rng.randint(args.tally_top[0], args.tally_top[1] + 1))
            if asks_[i] == "most":
                counts = [top if r == k else int(rng.randint(1, top)) for r in range(n)]
                near = [r for r in range(n) if r != k]; counts[near[int(rng.randint(len(near)))]] = top - 1
            else:          # (12-19) fewest: the mirror picture - the answer row holds low = n - top targets, the others low + 1 .. n - 1, one of them low + 1
                low = n - top
                counts = [low if r == k else int(rng.randint(low + 1, n)) for r in range(n)]
                near = [r for r in range(n) if r != k]; counts[near[int(rng.randint(len(near)))]] = low + 1
                assert min(counts) == low >= 1 and counts.count(low) == 1 and max(counts) <= n - 1
            cells = [(r, int(c)) for r in range(n) for c in rng.choice(n, counts[r], replace=False)]
            items.append({"id": i, "figure": ANSWERS[k], "ask": asks_[i], "target": target, "distractor": distractor, "extent": 0, "cells": sorted(cells),
                          "row_counts": counts, "jitter": jit(n), "seed": 0})
            if args.tally_ask == "count":          # (12-19) the same picture; asked: the number of targets in one row, the numbers in equal shares as far as the pictures allow
                least_ = min(used_c.get(v_, 0) for v_ in set(counts)); vals_ = sorted(v_ for v_ in set(counts) if used_c.get(v_, 0) == least_)
                v_ = vals_[int(rng_c.randint(len(vals_)))]; rows_c = [r for r in range(n) if counts[r] == v_]; x_ = rows_c[int(rng_c.randint(len(rows_c)))]
                used_c[v_] = used_c.get(v_, 0) + 1
                items[-1].update({"figure": str(v_), "ask": "count", "ask_row": ANSWERS[x_], "most_row": ANSWERS[k]})          # digit pictures: the rows are A-G, the answer is a number
            if args.tally_ask == "both":          # (12-20) the same picture; the answer "<row>,<count>" (no draw from rng: the pictures stay those of "most")
                items[-1].update({"figure": f"{ANSWERS[k]},{counts[k]}", "ask": "both", "most_row": ANSWERS[k], "most_count": str(counts[k])})
        return items
    if args.task == "path":
        n = args.grid
        for i in range(args.n_items):
            target, distractor = pair_at(i)
            k = ans_at(i, 3)
            start, exits, path, dead = make_path(rng, n, k, not args.no_dead_ends)
            items.append({"id": i, "figure": EXITS[k], "target": target, "distractor": distractor, "extent": 0, "cells": sorted(path + dead),
                          "start_row": start, "exit_rows": exits, "path": path, "dead_ends": dead,
                          "jitter": rng.randint(-args.jitter, args.jitter + 1, size=(n, n, 2)).tolist(), "seed": 0})
            if args.path_ask == "steps":          # (12-19) the same picture; asked: the number of targets on the way from S to the exit
                items[-1].update({"figure": str(len(path)), "ask": "steps", "exit": EXITS[k]})
        return items
    if args.task == "rows":            # grid; every second row (or column) is made of targets, the first or the second one starts
        n = args.grid
        for i in range(args.n_items):
            target, distractor = pair_at(i)
            answer, o = ANSWERS[i % 2], (i // 2) % 2
            cells = sorted((r, c) for r in range(n) for c in range(n) if (r if answer == "rows" else c) % 2 == o)
            items.append({"id": i, "figure": answer, "target": target, "distractor": distractor, "extent": 0, "cells": cells,
                          "jitter": rng.randint(-args.jitter, args.jitter + 1, size=(n, n, 2)).tolist(), "seed": 0})
        return items
    if args.task in ("line", "cluster", "count", "arrow", "side", "glyph"):       # scattered; the answer cycles, every ordered pair four times
        for i in range(args.n_items):
            target, distractor = pair_at(i)
            items.append({"id": i, "figure": ANSWERS[ans_at(i, len(ANSWERS))], "target": target, "distractor": distractor, "extent": 0, "cells": [],
                          "jitter": [], "seed": int(rng.randint(0, 2 ** 31 - 1))})
        return items
    if args.task in ("boundary", "letter"):             # grid
        n = args.grid
        for i in range(args.n_items):
            target, distractor = pair_at(i)
            answer = ANSWERS[i % 4]
            if args.task == "letter":
                e = int(rng.choice([5, 7]))
                r0, c0, mid = int(rng.randint(0, n - e + 1)), int(rng.randint(0, n - e + 1)), e // 2
                shape = {"T": {(0, c) for c in range(e)} | {(r, mid) for r in range(e)},
                         "L": {(r, 0) for r in range(e)} | {(e - 1, c) for c in range(e)},
                         "H": {(r, 0) for r in range(e)} | {(r, e - 1) for r in range(e)} | {(mid, c) for c in range(e)},
                         "X": {(r, r) for r in range(e)} | {(r, e - 1 - r) for r in range(e)}}[answer]
                cells = sorted((r0 + r, c0 + c) for r, c in shape)
            else:                                       # the border is a little off the middle; either side can be the targets'
                e, o, flip = 0, int(rng.choice([-1, 0, 1])), bool(rng.randint(0, 2))
                side = {"horizontal": lambda r, c: r < n // 2 + (o > 0), "vertical": lambda r, c: c < n // 2 + (o > 0),
                        "falling": lambda r, c: c - r > min(o, 0), "rising": lambda r, c: c + r < n - 1 + max(o, 0)}[answer]
                cells = sorted((r, c) for r in range(n) for c in range(n) if side(r, c) != flip)
            items.append({"id": i, "figure": answer, "target": target, "distractor": distractor, "extent": e, "cells": cells,
                          "jitter": rng.randint(-args.jitter, args.jitter + 1, size=(n, n, 2)).tolist(), "seed": 0})
        return items
    if args.task == "which":           # as odd; the answer is the target digit, offered among four digits (never the background digit)
        for i in range(args.n_items):
            target, distractor = pair_at(i)
            others_ = [d for d in "123456789" if d not in (target, distractor)]
            options = [target] + [others_[k] for k in rng.permutation(len(others_))[:3]]
            items.append({"id": i, "figure": target, "quadrant": QUADRANTS[i % 4], "options": [options[k] for k in rng.permutation(4)],
                          "target": target, "distractor": distractor, "extent": 0, "cells": [], "jitter": [], "seed": int(rng.randint(0, 2 ** 31 - 1))})
        return items
    if args.task == "odd":             # every ordered pair in every quadrant once (digits9: 72 x 4 = 288)
        for i in range(args.n_items):
            target, distractor = pair_at(i)
            items.append({"id": i, "figure": QUADRANTS[ans_at(i, 4)], "target": target, "distractor": distractor, "extent": 0, "cells": [],
                          "jitter": [], "seed": int(rng.randint(0, 2 ** 31 - 1))})
        return items
    if args.task == "gap":
        for i in range(args.n_items):
            side, (target, distractor), e = SIDES[i % 4], pair_at(i), int(rng.choice([5, 7]))
            w = args.gap_width
            if w == 1:
                r0, c0, k = int(rng.randint(0, args.grid - e + 1)), int(rng.randint(0, args.grid - e + 1)), int(rng.randint(1, e - 1))
            else:          # w neighbouring places between the corners; one target at least stays between the corners (side 5: w <= 2)
                e = e if e - 2 > w else 7
                r0, c0, k = int(rng.randint(0, args.grid - e + 1)), int(rng.randint(0, args.grid - e + 1)), int(rng.randint(1, e - w))
            hole = {{"top": (0, q), "bottom": (e - 1, q), "left": (q, 0), "right": (q, e - 1)}[side] for q in range(k, k + w)}
            items.append({"id": i, "figure": side, "target": target, "distractor": distractor, "extent": e,
                          "cells": sorted((r0 + r, c0 + c) for r, c in outline("square", e) if (r, c) not in hole),
                          "jitter": rng.randint(-args.jitter, args.jitter + 1, size=(args.grid, args.grid, 2)).tolist(), "seed": 0})
            if args.gap_letters:          # (its own random numbers: squares and holes are those of the unlettered items)
                rng_l = np.random.RandomState(args.seed * 1000 + 11 + i)
                right_ = "ABCD"[(i // 4) % 4]
                rest_ = [x for x in "ABCD" if x != right_]
                rng_l.shuffle(rest_)
                at_ = dict(zip([side] + [x for x in SIDES if x != side], [right_] + rest_))
                mid = e // 2
                spot_ = {"top": (r0 + 1, c0 + mid), "bottom": (r0 + e - 2, c0 + mid), "left": (r0 + mid, c0 + 1), "right": (r0 + mid, c0 + e - 2)}
                items[-1].update({"figure": right_, "side": side, "letters": [[at_[x], int(spot_[x][0]), int(spot_[x][1])] for x in SIDES]})
        return items
    for i in range(args.n_items):
        figure, (target, distractor), e = FIGURES[ans_at(i, len(FIGURES))], pair_at(i), int(rng.choice([5, 7]))
        r0, c0 = (int(rng.randint(0, args.grid - e + 1)) for _ in range(2))
        items.append({"id": i, "figure": figure, "target": target, "distractor": distractor, "extent": e,
                      "cells": sorted((r0 + r, c0 + c) for r, c in outline(figure, e)),
                      "jitter": rng.randint(-args.jitter, args.jitter + 1, size=(args.grid, args.grid, 2)).tolist(),
                      "seed": int(rng.randint(0, 2 ** 31 - 1))})
    return items


def scattered(item, symbol):
    """Top-left corners of the targets (on the figure's points) and of the distractors (random, not too near anything)."""
    rng = np.random.RandomState(item["seed"])
    step, apart = args.step * symbol, args.apart * symbol
    pts = np.array(POINTS[item["figure"]]) * step
    room = 512 - symbol - (pts.max(0) - pts.min(0))
    origin = np.array([rng.uniform(0, max(room[0], 1)), rng.uniform(0, max(room[1], 1))]) - pts.min(0)
    for _ in range(100000 if args.whole_symbols else 1):
        t_ = pts + origin + rng.uniform(-0.08, 0.08, pts.shape) * symbol
        d_ = np.abs(t_[:, None] - t_[None]).max(-1) + np.eye(len(t_)) * 1e9          # two tiles overlap when they are less than a symbol size apart in x and in y
        if not args.whole_symbols or (t_.min() >= 0 and t_.max() <= 512 - symbol and d_.min() >= symbol):
            break
    else:
        raise SystemExit("--whole_symbols: no shift of the targets found")
    targets = [tuple(p) for p in t_]
    placed, tries = list(targets), 0
    total = args.n_symbols if args.n_background is None else len(targets) + args.n_background
    while len(placed) < total and tries < 20000:
        tries += 1
        q = rng.uniform(0, 512 - symbol, 2)
        if all(np.hypot(q[0] - x, q[1] - y) >= apart and (not args.whole_symbols or max(abs(q[0] - x), abs(q[1] - y)) >= symbol) for x, y in placed):          # --whole_symbols: nor a tile over another tile's corner
            placed.append(tuple(q))
    return targets, placed[len(targets):]


def odd_places(item, symbol, margin=14):
    """Odd-one search: the single target somewhere inside its quadrant (not nearer than `margin` pixels to the middle lines or
    the border), the distractors at random, not too near anything."""
    rng = np.random.RandomState(item["seed"])
    where_ = item.get("quadrant", item["figure"])
    right, bottom = where_.endswith("right"), where_.startswith("bottom")
    lo, hi = margin, 256 - symbol - margin
    target = (rng.uniform(lo, hi) + 256 * right, rng.uniform(lo, hi) + 256 * bottom)
    placed, tries, apart = [target], 0, args.apart * symbol
    while len(placed) < args.n_symbols and tries < 20000:
        tries += 1
        q = rng.uniform(0, 512 - symbol, 2)
        if all(np.hypot(q[0] - x, q[1] - y) >= apart for x, y in placed):
            placed.append(tuple(q))
    return [target], placed[1:]


def cluster_places(item, symbol, margin=8):
    """A group of seven targets (one in the middle, six around it at 1.3 symbol sizes) inside its quadrant; distractors elsewhere."""
    rng = np.random.RandomState(item["seed"])
    right, bottom = item["figure"].endswith("right"), item["figure"].startswith("bottom")
    lo, hi = margin + 1.3 * symbol, 256 - margin - 2.3 * symbol
    cx, cy = rng.uniform(lo, hi) + 256 * right, rng.uniform(lo, hi) + 256 * bottom
    targets = [(cx, cy)] + [(cx + 1.3 * symbol * np.cos(a), cy + 1.3 * symbol * np.sin(a)) for a in np.arange(6) * np.pi / 3 + rng.uniform(0, np.pi / 3)]
    placed, tries, apart = list(targets), 0, args.apart * symbol
    while len(placed) < args.n_symbols and tries < 20000:
        tries += 1
        q = rng.uniform(0, 512 - symbol, 2)
        if all(np.hypot(q[0] - x, q[1] - y) >= apart for x, y in placed):
            placed.append(tuple(q))
    return targets, placed[len(targets):]


def trail_places(item, symbol):
    """--trail_scatter: the way points at the places of their cells (grid of args.grid cells over the whole page, with the item's small shifts), the
    background symbols at random places, at least --apart symbol sizes from every other symbol and no tile over another tile."""
    rng = np.random.RandomState(1000 + item["id"])
    cell, apart = 512 / args.grid, args.apart * symbol
    targets = [(c * cell + (cell - symbol) / 2 + item["jitter"][r][c][0], r * cell + (cell - symbol) / 2 + item["jitter"][r][c][1]) for _, r, c in item["placed"]]
    placed, tries = list(targets), 0
    while len(placed) < args.n_symbols and tries < 20000:
        tries += 1
        q = rng.uniform(0, 512 - symbol, 2)
        if all(np.hypot(q[0] - x, q[1] - y) >= apart and max(abs(q[0] - x), abs(q[1] - y)) >= symbol for x, y in placed):
            placed.append(tuple(q))
    return targets, placed[len(targets):]


def count_places(item, symbol):
    """All symbols at random places; the first int(answer) of them are the targets."""
    rng = np.random.RandomState(item["seed"])
    placed, tries, apart = [], 0, args.apart * symbol
    while len(placed) < args.n_symbols and tries < 20000:
        tries += 1
        q = rng.uniform(0, 512 - symbol, 2)
        if all(np.hypot(q[0] - x, q[1] - y) >= apart for x, y in placed):
            placed.append(tuple(q))
    n = int(item["figure"])
    return placed[:n], placed[n:]


def side_places(item, symbol, n_targets=8, margin=10):
    """All symbols at random places (one density everywhere); eight of those lying wholly inside the answer half are the targets."""
    rng = np.random.RandomState(item["seed"])
    placed, tries, apart = [], 0, args.apart * symbol
    while len(placed) < args.n_symbols and tries < 20000:
        tries += 1
        q = rng.uniform(0, 512 - symbol, 2)
        if all(np.hypot(q[0] - x, q[1] - y) >= apart for x, y in placed):
            placed.append(tuple(q))
    inside = {"left": lambda x, y: x + symbol <= 256 - margin, "right": lambda x, y: x >= 256 + margin,
              "top": lambda x, y: y + symbol <= 256 - margin, "bottom": lambda x, y: y >= 256 + margin}[item["figure"]]
    there = [k for k, (x, y) in enumerate(placed) if inside(x, y)]
    chosen = set(rng.permutation(there)[:n_targets].tolist())
    return [p_ for k, p_ in enumerate(placed) if k in chosen], [p_ for k, p_ in enumerate(placed) if k not in chosen]


# >>> tally_both (12-20; read again by logs/tally2_read.py, which takes this function's text from here)
def tally_both(text, letters):
    """'<row>,<count>' named in the answer of the two-part tally question, or None. The answer asked for is "row, count" ("3, 5"; digit pictures
    "C, 5"). A row named as "row X" counts first; else the row is the first row mark named (letters: the first number 1-7). The count: the last
    number that is not the row's own mention (digit pictures: numbers written as symbols, "7s" / "the 7", are left out)."""
    t = re.sub(r"[*_`$]", "", text).strip()
    rp = r"[1-7]" if letters else r"[A-G]"
    m = re.fullmatch(r"\W*(?:row\s*)?(" + rp + r")\s*[,;:/]\s*(\d+)\W*", t, flags=re.I if letters else 0)
    if m:
        return f"{m.group(1).upper()},{m.group(2)}"
    named = re.findall(r"\b[Rr]ow\s+(" + rp + r")\b", t)
    rest = re.sub(r"\b[Rr]ow\s+" + rp + r"\b", " ", t)
    if not letters:
        rest = re.sub(r"\b\d['’]?s\b|\b(?:the|a|of) \d\b", " ", rest)
    nums = re.findall(r"(?<!\d\.)\b(\d+)\b(?!\.\d)", rest)          # (a number with a decimal point is not a count; a full stop after it is fine)
    if named:
        row = named[-1]
    elif letters:
        rows_ = [x for x in nums if re.fullmatch(rp, x)]
        if not rows_:
            return None
        row = rows_[0]; nums = nums[nums.index(row) + 1:]
    else:
        rows_ = re.findall(r"(?<![A-Za-z])(" + rp + r")(?![A-Za-z])", rest)
        if not rows_:
            return None
        row = rows_[0]
    return f"{row.upper()},{nums[-1]}" if nums else None
# <<< tally_both


def said(reply):
    """The answers named in the reply, in order (a reply that reasons first: the last one counts)."""
    if args.task in ("line", "boundary"):
        letters = re.findall(r"\b([ABCD])\b", reply)
        return [LINES["ABCD".index(x)] for x in letters] or re.findall(r"\b(" + "|".join(LINES) + r")\b", reply.lower())
    if args.task in ("letter", "glyph"):
        return re.findall(r"\b([TLHX])\b", reply)
    if args.task == "path":
        return re.findall(r"\b(\d+)\b", reply) if args.path_ask == "steps" else re.findall(r"\b([ABC])\b", reply)
    if args.task == "tally":
        if args.tally_ask == "both":
            b_ = tally_both(reply, args.set == "letters"); return [b_] if b_ else []
        return re.findall(r"\b(\d+)\b", reply) if args.tally_ask == "count" else re.findall(r"\b([1-7])\b" if args.set == "letters" else r"\b([A-G])\b", reply)
    if args.gap_letters:
        return re.findall(r"\b([ABCD])\b", reply)
    if args.task == "rows":
        return [x + "s" for x in re.findall(r"\b(row|column)s?\b", reply.lower())]
    if args.task in ("groups", "compose", "trail"):          # (12-12) a number; the reported judge is free_read.py
        return re.findall(r"\d+", reply)
    if args.task in ("count", "which"):
        return re.findall(r"\d+", reply) if args.task == "count" else re.findall(r"\d", reply)
    return re.findall(r"\b(" + "|".join(ANSWERS) + r")\b", tidy(reply))


def tidy(reply):
    """Lower case; 'upper left', 'top left', 'lower-right' ... written as top-left, bottom-right."""
    reply = reply.lower().replace("upper", "top").replace("lower", "bottom")
    return re.sub(r"\b(top|bottom)[\s-]+(left|right)\b", r"\1-\2", reply)


SCHEMES = {"red_black": ("red", "black"), "red_grey100": ("red", "#646464"), "red_grey170": ("red", "#aaaaaa"), "red_grey220": ("red", "#dcdcdc"),
           "black_grey170": ("black", "#aaaaaa"), "black_grey220": ("black", "#dcdcdc")}
for _s in (args.schemes or []) + [v.rsplit(":", 1)[-1] for v in (os.environ.get("SYN_SPLIT"), os.environ.get("SYN_INJECT")) if v]:          # pair_<rrggbb>_<rrggbb>: every target in the first colour, every background digit in the second
    if _s.startswith("pair_"):            # (by role within the picture: a screening of colour pairs, not a mapping by identity)
        SCHEMES[_s] = tuple("#" + c for c in _s.split("_")[1:3])
# colours fixed by what the symbol IS (2 always one colour, 5 always the other), whichever of them is the target:
# this is the form a synesthesia-like association has; the schemes above colour by role (target / distractor)
BY_IDENTITY = {"id_red_green": {"2": "red", "5": "green"}, "id_black_light": {"2": "black", "5": "#dcdcdc"},
               "id_red_light": {"2": "red", "5": "#dcdcdc"}, "id_light_black": {"2": "#dcdcdc", "5": "black"}}
# every digit 1-9 with its own fixed look (the mapping of a synesthesia-like association):
#   id9_grey  a fixed grey level per digit, from black to light grey in nine steps (digits in a fixed arbitrary order)
#   id9_hue   a fixed hue per digit, all about equally dark
GREY_ORDER = ["3", "7", "1", "9", "5", "2", "8", "4", "6"]               # darkest first
GREY_LEVEL = {d: 28 * k for k, d in enumerate(GREY_ORDER)}              # 0, 28, ..., 224
BY_IDENTITY["id9_grey"] = {d: "#%02x%02x%02x" % ((v,) * 3) for d, v in GREY_LEVEL.items()}
#   id9_two   two looks only: the four darkest digits of GREY_ORDER black, the other five light grey
BY_IDENTITY["id9_two"] = {d: ("black" if k < 4 else "#dcdcdc") for k, d in enumerate(GREY_ORDER)}
#   id9_two235 / 245 / 250: as id9_two with a lighter light class (how far can the light digits fade?)
for _v in (235, 245, 250):
    BY_IDENTITY[f"id9_two{_v}"] = {d: ("black" if k < 4 else "#%02x%02x%02x" % ((_v,) * 3)) for k, d in enumerate(GREY_ORDER)}
#   rev9_two245: the classes the other way round (5, 2, 8, 4, 6 black; 3, 7, 1, 9 light 245): does the gain follow the mapping?
BY_IDENTITY["rev9_two245"] = {d: ("#f5f5f5" if k < 4 else "black") for k, d in enumerate(GREY_ORDER)}
#   colour instead of lightness (same two classes as id9_two): id9_rg = 3, 7, 1, 9 red and 5, 2, 8, 4, 6 green;
#   id9_pastel = 3, 7, 1, 9 red and 5, 2, 8, 4, 6 a pale green about as light as grey 245
#   two colours that also differ in lightness (the design: pattern class dark, background class pale; same classes):
#   id9_navy_yellow = navy / pale yellow, id9_dred_green = dark red / pale green,
#   id9_nine = every digit its own colour: 3 navy, 7 dark red, 1 dark green, 9 indigo; 5 pale yellow, 2 pale green, 8 pale blue, 4 pale pink, 6 pale orange
BY_IDENTITY["id9_navy_yellow"] = {d: ("#000080" if k < 4 else "#fff8d0") for k, d in enumerate(GREY_ORDER)}
BY_IDENTITY["id9_dred_green"] = {d: ("#800000" if k < 4 else "#e8f8e8") for k, d in enumerate(GREY_ORDER)}
BY_IDENTITY["id9_nine"] = dict(zip(GREY_ORDER, ["#000080", "#800000", "#004d00", "#4b0082", "#fff8d0", "#e8f8e8", "#e0f0ff", "#ffe8f0", "#ffeedd"]))
BY_IDENTITY["id9_rg"] = {d: ("red" if k < 4 else "green") for k, d in enumerate(GREY_ORDER)}
BY_IDENTITY["id9_pastel"] = {d: ("red" if k < 4 else "#e8f8e8") for k, d in enumerate(GREY_ORDER)}
BY_IDENTITY["id9_hue"] = dict(zip("123456789", ["red", "darkorange", "olive", "green", "teal", "blue", "purple", "magenta", "saddlebrown"]))
import looks as _looks                       # noqa: E402  (mappings defined once, in looks.py)
BY_IDENTITY.update(_looks.LOOKS)
for _s in (args.schemes or []) + [v.rsplit(":", 1)[-1] for v in (os.environ.get("SYN_SPLIT"), os.environ.get("SYN_INJECT")) if v]:          # bg_<rrggbb>: id9_role with ONE colour for the whole background class (screening of background colours)
    if _s.startswith("bg_"):
        BY_IDENTITY[_s] = {d: (c if k < 4 else "#" + _s[3:]) for k, (d, c) in enumerate(_looks.LOOKS["id9_role"].items())}
scheme = None          # set in the loop below


def background(item, n):
    """The digit of each of the n background symbols (--mixed: the two background digits at random, each at least once)."""
    if item.get("extra"):          # --kinds 3 / 4: every background kind at least once, the other places at random with equal chances
        r = np.random.RandomState((item["seed"] + 7919 * item["id"]) % (2 ** 31 - 2) + 3)
        ks = [item["distractor"]] + item["extra"]
        kinds_ = ks + [ks[r.randint(len(ks))] for _ in range(max(n - len(ks), 0))]
        return [kinds_[k] for k in r.permutation(len(kinds_))][:n]
    if not item.get("distractor2"):
        return [item["distractor"]] * n
    r = np.random.RandomState(item["seed"] % (2 ** 31 - 2) + 1)
    kinds_ = [item["distractor"], item["distractor2"]] + [item["distractor"] if r.rand() < 0.5 else item["distractor2"] for _ in range(max(n - 2, 0))]
    return [kinds_[k] for k in r.permutation(len(kinds_))][:n]


def own_tile(d, colour, symbol):
    """A symbol drawn here instead of by scene_lib: the digit as scene_lib.Scenes.digit draws it, with --stroke times the stroke
    width, on a tile of the page's colour (--page); or, with --blob, a filled disc of the symbol's colour."""
    from PIL import ImageDraw
    from scene_lib import STROKES
    n = symbol
    img = Image.new("RGB", (n, n), args.page)
    draw = ImageDraw.Draw(img)
    if args.blob:
        draw.ellipse([0.14 * n, 0.14 * n, 0.86 * n, 0.86 * n], fill=colour)
        return img
    L, R, T, M, B = round(0.26 * n), round(0.74 * n), round(0.12 * n), round(0.5 * n), round(0.88 * n)
    w = max(2, round(n / 9 * args.stroke))
    stroke = {"a": ((L, T), (R, T)), "b": ((R, T), (R, M)), "c": ((R, M), (R, B)), "d": ((L, B), (R, B)),
              "e": ((L, M), (L, B)), "f": ((L, T), (L, M)), "g": ((L, M), (R, M))}
    for k in STROKES[d]:
        draw.line(stroke[k], fill=colour, width=w)
    return img


def dot_tile(symbol):
    """A filled black dot on a white tile of the symbol's size (inside task)."""
    from PIL import ImageDraw
    tile = Image.new("RGB", (symbol, symbol), "white")
    ImageDraw.Draw(tile).ellipse([0.2 * symbol, 0.2 * symbol, 0.8 * symbol, 0.8 * symbol], fill="black")
    return tile


def side_by_side(item, symbol):
    """shift --one_image: both pictures on one white square of side 1024, the first on the left and the second on the right."""
    img = Image.new("RGB", (1024, 1024), "white")
    img.paste(picture(item, symbol), (0, 256))
    img.paste(picture(item, symbol, True), (512, 256))
    return img


def picture(item, symbol, second=False):
    """second: the second picture of a shift item (the targets at their new places)."""
    if args.real_items:          # (12-20) the real picture of the item, as it is
        return Image.open(item["image"]).convert("RGB")
    if os.environ.get("SYN_SCENES"):          # the item as a rendered 3D scene (render3d.py; the dev items = --seed 1, black or a mapping drawn)
        assert args.seed == 1 and not args.targets_only and not second
        return Image.open(os.path.join(os.environ["SYN_SCENES"], args.task, f"cue_{scheme}" if scheme else "plain",
                                       f"{args.task}_dev_{item['id']:04d}_s{symbol}.png")).convert("RGB")
    if scheme in BY_IDENTITY:
        colour = BY_IDENTITY[scheme]
    elif scheme and scheme.startswith("pool"):          # (12-08) pool<r>: colours by ROLE from the candidate pool, the pair set by the item's number (colour_pool.py)
        import colour_pool
        colour = dict(zip((item["target"], item["distractor"]), colour_pool.pair(item["id"], int(scheme[4:]))))
    elif scheme:
        colour = dict(zip((item["target"], item["distractor"]), SCHEMES[scheme]))
    else:
        colour = {item["target"]: "red", item["distractor"]: "green"} if args.coloured else {item["target"]: args.colour, item["distractor"]: args.colour}
    kinds = [item["target"], item["distractor"]] + ([item["distractor2"]] if item.get("distractor2") else []) + item.get("extra", [])
    placed_ = {(r_, c_): d_ for d_, r_, c_ in item.get("placed", [])}          # (12-12) compose / trail: digits of their own in single cells
    if placed_:
        kinds = list(dict.fromkeys(kinds + sorted(placed_.values())))
    colour = {**{k_: args.colour for k_ in kinds}, **colour}
    S = Scenes(kinds[:4], [args.colour], size=symbol)          # (12-12) Scenes takes at most four kinds; with objects = "coloured" a tile is drawn from the digit and its colour alone
    S.objects = "coloured"
    tiles = {s: (S.digit(s, colour[s], font=args.letter_font) if args.set == "letters" else S.tile({"shape": s, "color": colour[s]}, "plain")) for s in kinds}
    ds, up = args.draw_scale, args.smooth
    if (os.environ.get("SYN_FONT") or "").startswith("mnist"):          # handwritten digits: every digit of the picture is another sample
        class _PerPlace(dict):
            def __missing__(self, k_):
                return S.digit(k_[0], colour[k_[0]], key=k_[1])
        tiles_at = _PerPlace()
        tile_of = lambda s_, xy: tiles_at[(s_, tuple(int(v) for v in xy))]          # noqa: E731
    else:
        tile_of = lambda s_, xy: tiles[s_]          # noqa: E731
    if args.stroke != 1.0 or args.blob or args.page != "white" or ds != 1.0 or up != 1:
        tiles = {s: own_tile(s, colour[s], round(symbol * ds * up)) for s in kinds}
    img = Image.new("RGB", (512 * up, 512 * up), args.page)
    if args.layout == "scattered":
        targets, others = {"odd": odd_places, "which": odd_places, "cluster": cluster_places, "count": count_places, "side": side_places, "trail": trail_places}.get(args.task, scattered)(item, symbol)
        others = [] if args.targets_only else others
        kinds_ = background(item, len(others))
        own_ = [w_ for w_, _, _ in item["placed"]] if args.task == "trail" else [item["target"]] * len(targets)          # trail: every way point is a symbol of its own
        for kind_, (x, y) in list(zip(kinds_, others)) + list(zip(own_, targets)):
            img.paste(tile_of(kind_, (x, y)), (int((x * ds + 256 * (1 - ds)) * up), int((y * ds + 256 * (1 - ds)) * up)))
        return img if up == 1 else img.resize((512, 512), Image.LANCZOS)
    inside = {tuple(c) for c in item["cells2" if second else "cells"]}
    dot = tuple(item["dot"]) if item.get("dot") else None
    lettered = {(r, c): e_ for e_, r, c in item.get("letters", [])}
    bg_ = background(item, args.grid * args.grid) if item.get("extra") else None          # --kinds 3 / 4: the background kind of every cell
    k_ = ds * up                           # --draw_scale: the scene smaller around the middle; --smooth: everything drawn up times larger
    at = lambda r, c: tuple(int((v * ds + 256 * (1 - ds)) * up) for v in grid_xy(item, r, c, symbol))      # noqa: E731
    for r in range(args.grid):
        for c in range(args.grid):
            if (r, c) in lettered:     # a letter takes the place of the symbol of its cell, in every kind of picture
                img.paste(letter(lettered[(r, c)], round(symbol * k_)), at(r, c))
                continue
            if (r, c) == dot:          # the dot takes the place of the symbol of its cell, in every kind of picture
                img.paste(dot_tile(round(symbol * k_)), at(r, c))
                continue
            if (r, c) in placed_:
                img.paste(tile_of(placed_[(r, c)], at(r, c)), at(r, c))
                continue
            if args.targets_only and (r, c) not in inside:
                continue
            img.paste(tile_of(item["target"] if (r, c) in inside else bg_[r * args.grid + c] if bg_ else item["distractor"], at(r, c)), at(r, c))
    if args.frame == "filled" and args.task == "path" and not args.targets_only:          # the cells around the grid hold the background symbol, except the four letters
        cell_ = 512 / (args.grid + 2); taken_ = {(item["start_row"], -1)} | {(r_, args.grid) for r_ in item["exit_rows"]}
        for r in range(-1, args.grid + 1):
            for c in range(-1, args.grid + 1):
                if (r in (-1, args.grid) or c in (-1, args.grid)) and (r, c) not in taken_:
                    xy_ = tuple(int((v * ds + 256 * (1 - ds)) * up) for v in ((c + 1) * cell_ + (cell_ - symbol) / 2, (r + 1) * cell_ + (cell_ - symbol) / 2))
                    img.paste(tile_of(item["distractor"], xy_), xy_)
    for text, x, y in marks(item, symbol):
        img.paste(letter(text, round(symbol * k_)), (int((x * ds + 256 * (1 - ds)) * up), int((y * ds + 256 * (1 - ds)) * up)))
    return img if up == 1 else img.resize((512, 512), Image.LANCZOS)


def grid_xy(item, r, c, symbol):
    """Top-left corner of the symbol in grid cell (r, c). The path task has one more column on each side (for S and the exit
    letters) and the same room above and below, so the picture stays square."""
    side, shift = (args.grid + 2, 1) if args.task in ("path", "tally") or args.frame in ("ring", "letters", "rows") else (args.grid, 0)
    cell = 512 / side
    dx, dy = item["jitter"][r][c]
    return (c + shift) * cell + (cell - symbol) / 2 + dx, (r + shift) * cell + (cell - symbol) / 2 + dy


def marks(item, symbol):
    """Path task: the letters beside the grid, [text, x, y]: S left of the start row, A, B, C right of the exit rows (top to bottom)."""
    cell = 512 / (args.grid + 2)
    at = lambda r, col: [col * cell + (cell - symbol) / 2, (r + 1) * cell + (cell - symbol) / 2]          # noqa: E731
    if args.task == "tally":          # (12-13 11:10) every row carries its letter at the left and at the right
        return [[e_] + at(r_, col_) for r_, e_ in enumerate(ANSWERS) for col_ in (0, args.grid + 1)]
    if args.frame == "rows":          # (12-14) tally's marks beside another task's grid
        assert args.task in ("compose", "trail") and args.grid <= 7
        return [[e_] + at(r_, col_) for r_, e_ in enumerate(_m) for col_ in (0, args.grid + 1)]
    if args.task != "path" and args.frame == "letters" and os.environ.get("SYN_MARKS"):          # (12-13 10:52) example pictures of variants in which the letters
        m_ = json.load(open(os.environ["SYN_MARKS"]))[str(item["id"])]          # have a role in the question: the rows come from a file, {id: {"S": row or null, "exits": [rows]}}
        if m_.get("marks"):          # (12-13 11:00) any letters: [text, row, side], side 0 = left of the grid, 1 = right
            return [[t_] + at(r_, 0 if side_ == 0 else args.grid + 1) for t_, r_, side_ in m_["marks"]]
        return ([["S"] + at(m_["S"], 0)] if m_.get("S") is not None else []) + [[e] + at(r, args.grid + 1) for e, r in zip(EXITS, m_["exits"])]
    if args.task != "path" and args.frame == "letters":          # (12-13) the path picture's letters beside another task's grid: rows drawn per item
        rs_ = np.random.RandomState(1000 + item["id"]); s_ = int(rs_.randint(args.grid)); e_ = sorted(int(v_) for v_ in rs_.choice(args.grid, 3, replace=False))
        return [["S"] + at(s_, 0)] + [[e] + at(r, args.grid + 1) for e, r in zip(EXITS, e_)]
    if args.task != "path" or args.frame == "nomarks":
        return []
    return [["S"] + at(item["start_row"], 0)] + [[e] + at(r, args.grid + 1) for e, r in zip(EXITS, item["exit_rows"])]


def letter(text, symbol):
    """A bold black capital letter in a white tile of the symbol's size."""
    from PIL import ImageDraw, ImageFont
    tile = Image.new("RGB", (symbol, symbol), "white")
    font = ImageFont.truetype(font_file("DejaVuSans-Bold.ttf"), round(0.9 * symbol))
    ImageDraw.Draw(tile).text((symbol / 2, symbol / 2), text, fill="black", font=font, anchor="mm")
    return tile


def pair_kind(i):
    """pattern/background, background/pattern, pattern/pattern or background/background: the classes of the target and the background digit."""
    import looks as lk
    name = lambda d: "pattern" if d in lk.GREY_ORDER[:4] else "background"          # noqa: E731
    return name(i["target"]) + "/" + name(i["distractor"])


GRID_HEAD = "The image shows a grid of small symbols. Most of them are {d}s and some are {t}s. "
NEW = {
    "chart": GRID_HEAD + "The {t}s form a bar chart: three bars that stand on the bottom row. Which bar is the tallest? Answer with one of: left, middle, right.",
    "chart line": GRID_HEAD + "The {t}s form a line chart: a line that runs from the left edge to the right edge. Where is its highest point? "
                  "Answer with one of: left, middle, right.",
    "inside": "The image shows a grid of small symbols and one black dot. Most of the symbols are {d}s and some are {t}s. The {t}s form the "
              "outline of a closed figure. Where is the black dot: inside the figure, above it, below it, to the left of it or to the right "
              "of it? Answer with one of: inside, above, below, left, right.",
    "relation": "The image shows a grid of small symbols and one black dot. Most of the symbols are {d}s and some are {t}s. The {t}s form the "
                "outline of a small square. Where is the black dot: inside the square, above it, below it, to the left of it or to the right "
                "of it? Answer with one of: inside, above, below, left, right.",
    "inout": GRID_HEAD + "The {t}s form the outline of a square, and there is one more {t} that is not part of the outline. "
             "Is this single {t} inside the square or outside it? Answer with one word: inside or outside.",
    "enclosed": "The image shows a grid of small symbols and the letters A, B and C. Most of the symbols are {d}s and some are {t}s. The {t}s "
                "form the outline of a rectangle. Exactly one of the letters lies inside the rectangle. Which one? "
                "Answer with one letter only: A, B or C.",
    "shift one": "The image shows the same grid of small symbols at two moments: the first on the left, the second on the right. Most of the "
                 "symbols are {d}s and some are {t}s. From the first moment to the second, the group of {t}s has moved. In which direction "
                 "did it move? Answer with one of: up, down, left, right.",
    "shift": "The two images show the same grid of small symbols at two moments. Most of the symbols are {d}s and some are {t}s. From the "
             "first image to the second, the group of {t}s has moved. In which direction did it move? Answer with one of: up, down, left, right.",
}
if args.inout_sides:
    NEW["inout"] = (GRID_HEAD + "The {t}s form the outline of a square, and there is one more {t} that is not part of the outline. "
                    "Where is this single {t}: inside the square, above it, below it, to the left of it or to the right of it? "
                    "Answer with one of: inside, above, below, left, right.")
NEW["groups"] = GRID_HEAD + "How many separate groups do the {t}s form? {t}s that touch side by side belong to one group. Answer with a number."
NEW["compose"] = ("The image shows a grid of small symbols. Most of them are {d}s, and some are {t}s and {q}s. The {t}s form the outline of a square. "
                  "How many {q}s are inside it? Answer with a number.")
_m = [str(k_ + 1) for k_ in range(min(args.grid, 9 if args.task == "tally" else 7))] if args.set == "letters" else list("ABCDEFG"[:min(args.grid, 7)])          # the marks of the rows (tally)
# (12-14 02:05) --frame rows. On a clean grid the unchanged Qwen3.6-27B already places
# the four digit way points right (360 of 360 written rows; logs/trail_where.py), so trail has nothing for the adapter to add (75 | 73, 93 | 89); with
# letters beside the grid the unchanged model loses the grid (12-13, logs/frame_read.py: trail 7 x 7 + S A B C 51 | 96, compose 28 | 83), as on path
# and tally. Those letters had no role; tally's row marks are the same disturbance in a form the question names.
# (12-18 17:48) tally on the 9 x 9 grid: letter pictures only (rows marked 1-9; the digit pictures' marks A-G end at seven rows).
# Path and tally keep one empty cell on every side for their marks: 11 cells a side, 46.5 px a cell, so their 9 x 9 pictures take 36-px symbols.
ROWS_AFTER = "The image shows a grid of small symbols. "
ROWS_SENTENCE = "The rows are marked with the " + ("numbers" if args.set == "letters" else "letters") + " " + _m[0] + " to " + _m[-1] + " at both sides. "
NEW["tally"] = ("The image shows a grid of small symbols, {t}s and {d}s. The rows are marked with the " + ("numbers" if args.set == "letters" else "letters") + " " + _m[0] + " to " + _m[-1] +
                " at both sides. Which row has the most {t}s? Answer with one " + ("number" if args.set == "letters" else "letter") + " only: " + ", ".join(_m[:-1]) + " or " + _m[-1] + ".")
# (12-13 19:20) letters: the way points are b, d, p, q, in this order (the alphabet's). Why these four: they are the
# four letters of the set that are one shape turned over (b/d, p/q, b/p, d/q are four of the eleven pairs), so the route can only be followed by telling
# them apart; the other choice, four letters drawn at random per item, gives way points that mostly look unlike one another, as the digits 1-4 do.
# One fixed set for every item, as the digits 1-4. The background is one of the ten other letters (n u M W E F O R I T; not D, P, Q: the colours of d, p, q).
# (12-14 01:55) --trail_way also for the letters (an order of b, d, p, q). Checked and NOT the reason for trail's small gain: a route crosses itself
# when the line 1st-2nd crosses the line 3rd-4th, so taking the 1st for the 2nd leaves the answer as it is; but the unchanged model does not swap
# way points (1 of 100 thinkings, logs/trail_where.py), it writes them at wrong cells (letters: row right 58%, column right 59%; adapter 99%), and
# the answer survives that (72% right when not all four are placed right). Digits: the look-alikes 2 5 6 9 (2/5 mirror images, 6/9 turned over).
# (12-18 13:42 - two answers, half right by guessing) FIVE way points: --trail_points 5, the route has four
# lines and crosses itself 0, 1, 2 or 3 times (four answers in equal shares, a quarter right by guessing). Clear pictures among 200,000 random draws on
# the 7 x 7 grid: 630 / 281 / 44 / 11 for 0 / 1 / 2 / 3 crossings (six way points: 39 clear pictures in all, not used). Letters: the fifth way point is n
# (--trail_way b d n p q, the alphabet's order as before); n and u are the only letters the ink rule lets stand with b d p q, so u is the background.
# Files are named ..._p5. The pictures and items of four way points do not change.
WAY = (args.trail_way or list("bdpq")) if args.set == "letters" else (args.trail_way or [str(k_ + 1) for k_ in range(args.trail_points)])
assert not args.trail_way or (len(args.trail_way) == args.trail_points == len(set(args.trail_way)) and ((set(args.trail_way) == set("bdpq") or (args.trail_points > 4 and set("bdpq") < set(args.trail_way) <= {x_ for p_ in args.letter_pairs for x_ in p_.split("/")})) if args.set == "letters" else args.set == "digits9" and set(args.trail_way) <= set("123456789")))
WAY_Q = [f'"{x_}"' for x_ in WAY] if args.set == "letters" else WAY          # as a question names them: a letter in quotation marks
_w = WAY_Q
def way_text(w_):
    """The part of the trail question that names the way points and their order."""
    return ("there is one " + ", one ".join(w_[:-1]) + " and one " + w_[-1] + ". " + f"Go in straight lines from the {w_[0]} to the {w_[1]}" + "".join(f", then to the {x}" for x in w_[2:]) + ". ")


NEW["trail"] = (("The image shows many small symbols. " if args.layout == "scattered" else "The image shows a grid of small symbols. ") + "Most of them are {d}s, and " + way_text(_w)
                + "How many times does your route cross itself? Answer with a number.")
PATH_HEAD = ("The image shows a grid of small symbols, {t}s and {d}s. The letter S on the left marks the start, and the letters A, B and C "
             "on the right mark three exits. ")
GAP_HEAD = ("The image shows a grid of small symbols. Most of them are {d}s and some are {t}s. The {t}s form the outline of a square, "
            "but the outline is broken: on one of its four sides a {t} is missing. ")
VARIANTS = {
    # (12-12 17:10) most: the path question with the first sentence of the other grid tasks ("Most of them are 5s and some are 8s" in place of
    # "8s and 5s"). Why: the unchanged model writes the map of the groups pictures exactly on 92% of the items and of the path pictures on none
    # (same symbol pairs, size and pitch); the wording is one of the two differences (the other: 7 x 7 with margins and the letters S, A, B, C).
    ("path", "most"): "The image shows a grid of small symbols. Most of them are {d}s and some are {t}s. The letter S on the left marks the start, "
                      "and the letters A, B and C on the right mark three exits. Start at S and step only along {t}s, moving left, right, up or down "
                      "(never diagonally). Which exit do you reach? Answer with one letter only: A, B or C.",
    # (12-13) asgroups: the path PICTURE (used with --frame nomarks) under the question of the groups task, to tell the picture from the question
    ("path", "asgroups"): "The image shows a grid of small symbols. Most of them are {d}s and some are {t}s. How many separate groups do the {t}s form? "
                          "{t}s that touch side by side belong to one group. Answer with a number.",
    ("path", "where"): "The image shows a grid of small symbols, {t}s and {d}s. The letter S on the left marks the start. On the right there are "
                       "three exits: A is the top one, B the middle one and C the bottom one. A line of {t}s leads from S to exactly one exit; "
                       "it can be followed by stepping left, right, up or down (never diagonally). Which exit does it lead to? "
                       "Answer with one letter only: A, B or C.",
    ("path", "check"): PATH_HEAD + "Start at S and step only along {t}s, moving left, right, up or down (never diagonally). Check each number "
                       "on the path, then answer which exit you reach: A, B or C.",
    ("gap", "where"): "The image shows a grid of small symbols. Most of them are {d}s and some are {t}s. The {t}s are arranged as the outline of "
                      "a square: a top row, a bottom row, a left column and a right column. Exactly one {t} is missing from this outline. "
                      "Is the missing {t} in the top row, the bottom row, the left column or the right column? "
                      "Answer with one of: top, bottom, left, right.",
    ("gap", "check"): GAP_HEAD + "Check each number on each side, then answer which side is broken: top, bottom, left or right.",
    # figure, with the colours of a colour pair (pair_<target>_<background>) put into words:
    #   named  the colours of the two kinds are told and the question is asked by colour
    #   asked  the digits are not mentioned at all, only the colours
    #   hint   the usual question plus the remark that the two kinds differ in colour
    ("figure", "named"): "The image shows many small symbols. Most of them are {d}s, drawn in {dc}, and some are {t}s, drawn in {tc}. "
                         "What figure do the {tc} symbols form? Answer with one of: square, triangle, diamond, cross.",
    ("figure", "asked"): "The image shows many small symbols. Most of them are {dc} and some are {tc}. "
                         "What figure do the {tc} symbols form? Answer with one of: square, triangle, diamond, cross.",
    ("figure", "hint"): "The image shows many small symbols. Most of them are {d}s and some are {t}s. The {t}s have a different colour "
                        "from the {d}s. What figure do the {t}s form? Answer with one of: square, triangle, diamond, cross.",
}
PAIR_NAMES = {"000000": "black", "ffffff": "white", "000080": "dark blue", **{v: k for k, v in json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "pair_names.json"))).items()}}


OPTIONS_SENTENCE = "Answer with one of: square, triangle, diamond, cross."


def ask(i):
    """The question of an item; with --open (figure) the sentence that lists the options is replaced by 'Answer with one word.' and the question asks 'What shape do the <target>s form?'"""
    if args.real_items:          # (12-20) the item's own question (the direct-answer sentence is added by the caller)
        return i["question"]
    q = ask_listed(i)
    if i.get("ask") in ("fewest", "outside"):          # (12-19) the item asks the other form: one word of the question changes
        a_, b_ = ("has the most ", "has the fewest ") if i["ask"] == "fewest" else (" are inside it?", " are outside it?")
        assert q.count(a_) == 1 and not args.prefill and not args.hint, "--tally_ask / --compose_ask: the model's own thinking only"
        q = q.replace(a_, b_)
    if i.get("ask") == "moves":          # (12-19) trail: the number of moves along rows and columns
        a_, b_ = "Go in straight lines from the ", "How many times does your route cross itself? Answer with a number."
        assert q.count(a_) == 1 and q.count(b_) == 1 and not args.prefill and not args.hint, "--trail_ask moves: the model's own thinking only"
        q = q.replace(a_, "Go from the ").replace(b_, "Move one symbol at a time, left, right, up or down (never diagonally), and take the shortest way each time. How many moves do you make in all? Answer with a number.")
    if i.get("ask") == "steps":          # (12-19) path: the number of targets on the way
        a_ = "Which exit do you reach? Answer with one letter only: A, B or C."
        assert q.count(a_) == 1 and not args.prefill and not args.hint, "--path_ask steps: the model's own thinking only"
        q = q.replace(a_, f"How many {i['target'] if args.set != 'letters' else chr(34) + i['target'] + chr(34)}s do you step on before you reach an exit? Answer with a number.")
    if i.get("ask") == "count":          # (12-19) tally: the number of targets in one row
        m_ = re.search(r"Which row has the most (.+?s)\? Answer with one (?:number|letter) only: .*?\.", q)
        assert m_ and not args.prefill and not args.hint, "--tally_ask count: the model's own thinking only"
        q = q[:m_.start()] + f"How many {m_.group(1)} are in row {i['ask_row']}? Answer with a number." + q[m_.end():]
    if i.get("ask") == "both":          # (12-20) tally: the row with the most targets and its number of targets
        m_ = re.search(r"Which row has the most (.+?s)\? Answer with one (number|letter) only: .*?\.", q)
        assert m_ and not args.prefill and not args.hint, "--tally_ask both: the model's own thinking only"
        q = q[:m_.start()] + f"Which row has the most {m_.group(1)}, and how many {m_.group(1)} are in that row? Answer with the row {m_.group(2)} and then the count, separated by a comma." + q[m_.end():]
    if args.task == "trail" and args.trail_mix:          # (12-18) the item's own way points, in its own order
        w_ = [(f'"{x_}"' if args.set == "letters" else x_) for x_, _, _ in i["placed"]]
        assert q.count(way_text(WAY_Q)) == 1
        q = q.replace(way_text(WAY_Q), way_text(w_))
    if args.frame == "rows":          # (12-14) the row marks are named in tally's words, after the first sentence
        k_ = q.index(". ", len(ROWS_AFTER)) + 2          # after the sentence that names the symbols ("Most of them are ..."), so that "them" stays the symbols
        assert q.startswith(ROWS_AFTER) and q[len(ROWS_AFTER):].startswith("Most of them are")
        q = q[:k_] + ROWS_SENTENCE + q[k_:]
    if i.get("extra") and args.task in ("path", "tally"):          # "a grid of small symbols, 8s, 5s, 4s and 1s" (the plain form reads "8s and 5s, 4s and 1s")
        assert q.startswith("The image shows a grid of small symbols, ") and "s and " in q
        q = q.replace("s and ", "s, ", 1)
    if args.open:
        assert args.task == "figure" and not args.choice and q.count(OPTIONS_SENTENCE) == 1, "--open: figure without --choice"
        q = q.replace(OPTIONS_SENTENCE, ("Answer with one of: " + ", ".join(FIGURES) + ".") if args.listed else "Answer with one word.")
        # (12-08 03:25) "What figure do the 8s form?" without the option list is read as "which numeral": Qwen3.6 answers the target digit on 88% of
        # the items. The open question asks for the SHAPE; rows written with it carry "asked": "shape" (free_read.py accepts only those).
        assert q.count("What figure do the") == 1, q
        q = q.replace("What figure do the", "What shape do the")
        if args.locate:
            assert not args.listed and not args.answer_only and not args.direct, "--locate: without --listed, --answer_only, --direct"
            import re as _re
            q, _n = _re.subn(r"What shape do the (.+?) form\? Answer with one word\.",
                             r"First describe where the \1 are in the image. Then name the shape the \1 form. End your reply with 'Shape: <one word>'.", q)
            assert _n == 1, q
    return q


def ask_listed(i):
    """The question of an item (--mixed: both background digits are named; which: the four digits offered)."""
    d = i["distractor"] + (f"s and {i['distractor2']}" if i.get("distractor2") else "")
    t_ = i["target"]
    if args.set == "letters":          # (12-08) a letter is written in quotation marks: Most of them are "b"s and some are "d"s
        assert not i.get("distractor2")
        d, t_ = f'"{d}"', f'"{t_}"'
    if i.get("extra"):          # --kinds 3 / 4: every background kind is named: Most of them are 5s, 2s and 8s
        q_ = (lambda x: f'"{x}"') if args.set == "letters" else (lambda x: x)
        ds_ = [i["distractor"]] + i["extra"]
        d = "s, ".join(q_(x) for x in ds_[:-1]) + "s and " + q_(ds_[-1])
    if args.variant:
        tc, dc = [PAIR_NAMES.get(c, c) for c in scheme.split("_")[1:3]] if scheme and scheme.startswith("pair_") else ("", "")
        return VARIANTS[(args.task, args.variant)].format(d=d, t=t_, tc=tc, dc=dc)
    if args.task in NEW:
        return NEW["chart line" if i.get("chart") == "line" else "shift one" if args.one_image else args.task].format(d=d, t=t_, q=(f'"{i["counted"]}"' if args.set == "letters" and i.get("counted") else i.get("counted", "")))
    return {"gap": GAP, "odd": ODD, **QUESTIONS}.get(args.task, QUESTION).format(d=d, t=t_, o=", ".join(i.get("options", [])[:3]) + " or " + i.get("options", [""])[-1])


DIRECT = " Reply with the answer only, without any explanation." if (args.direct and args.task not in ("path", "enclosed")) or args.answer_only else ""
# --hint (12-11): the recorded thinking locates the symbols one by one
# and at most attaches the colour as an adjective, on coloured pictures too. The instruction asks for the other procedure: by colour, the targets as one group
# first, then the task on the group (the pre-routing binding as a reasoning instruction). Two wordings, both without a condition: A states the grouping
# by colour plainly, B gives it as a grapheme-colour synesthete's way ("appears"), which also holds for a black picture. Which one is used in the reported
# cells is chosen on coloured pictures, dev items 100-199: the higher mean accuracy over the four tasks (logs/hint_sel_a40.sh, logs/hint_read.py).
HINTS = {"A": " While thinking, do not read the symbols one by one. Go by colour instead: each kind of symbol appears in its own colour, so take all the symbols that have the "
              "colour of the {t}s together as one group, describe where this group lies as a whole, and answer from the group.",
         "B": " While thinking, proceed like a grapheme-colour synesthete, to whom every kind of symbol appears in its own colour: let that colour make the {t}s stand out from "
              "the other symbols as one group, describe where this group lies as a whole, and answer from the group. Do not read the symbols one by one.",
         # (12-12, second round) With A / B on coloured pictures the thinking turned into "find the colour of the targets, list only the targets, answer"
         # (count: 3 bounding boxes instead of ten rows). C states this selective reading without any word about colour, so that it reads the same for a
         # coloured picture, a black picture and a black picture with the adapter; D gives it as an associator synesthete's way: one ink on the page, the
         # colour in the mind (the adapter's case: it reports black, the colour is in the encoder).
         "C": " While thinking, do not write the symbols down one by one. Pick out only the {t}s: note where each of them is, leave all other symbols unread, and answer "
              "from the positions of the {t}s alone.",
         "D": " While thinking, proceed like a grapheme-colour synesthete: all symbols are printed in the same ink, yet in your mind every kind of symbol has its own "
              "colour. Let this inner colour make the {t}s stand out: note only where each of them is, leave all other symbols unread, and answer from the positions "
              "of the {t}s alone."}


# (12-12) --prefill: the same procedures as the first sentence of the model's own thinking, in the first person (the generation prompt of Qwen3.6
# ends with "<think>\n"; the sentence follows it and the model goes on from there).
#   S  selective reading, no word about colour     Y  the same as a grapheme-colour synesthete (colour as what makes the targets stand out)
#   T  S + "one look is enough"                    Z  Y + "one look is enough"
PREFILLS = {"S": "I will not write the symbols down one by one. I pick out only the {t}s, note where each of them is, and answer from their positions alone.\n",
            "Y": "To me every kind of symbol has its own colour, so the {t}s stand out from the other symbols at once. I pick out only the {t}s, note where each of "
                 "them is, and answer from their positions alone.\n"}
# T = S, Z = Y, each with a closing clause against the second pass. With wording A on coloured pictures (12-12, items 100-199) the positions of the targets
# were noted within the first ~100 words on inout5 and the rest of the 1024 tokens went into reading the whole grid again ("Let's re-examine the grid
# carefully. Row 1: ..."; ended on its own 3%); published traces: 36-56% of a trace lies after the answer is first reached.
ONE_LOOK = " One look is enough: once their positions are noted I answer, without going over the picture a second time.\n"
PREFILLS["T"] = PREFILLS["S"].rstrip("\n") + ONE_LOOK
PREFILLS["Z"] = PREFILLS["Y"].rstrip("\n") + ONE_LOOK
# R (reference, not a candidate): the model's usual full reading, once. Tells whether a saving comes from the selective reading or only from dropping
# the second pass.
PREFILLS["R"] = "I go through the picture once, in order, and I trust what I read: I do not go over the picture a second time.\n"
# P / Q (round 3, 12-12 02:20): with T the thinking was closed at once on count (no position written: the reply is the given sentence, then the
# answer; 86.0 against 95.0 for the default thinking at budget 512, 79.0 without thinking, same items). P opens the list of positions, so that the
# one reading is written down before the answer; Q is P as a synesthete.
PREFILLS["P"] = ("I pick out only the {t}s and write down where each of them is, once. Then I answer from these positions, without going over the picture a "
                 "second time.\nThe {t}s are at:\n")
PREFILLS["Q"] = ("To me every kind of symbol has its own colour, so the {t}s stand out from the other symbols at once. I write down where each of them is, once. "
                 "Then I answer from these positions, without going over the picture a second time.\nThe {t}s are at:\n")
# N (12-12 03:25): P with the list numbered. Count under P on the reported items: 9 wrong with the adapter, 4 of them with the right list and a
# wrong count of its own list (unchanged model: 7 of 16); a numbered list carries the count.
PREFILLS["N"] = PREFILLS["P"] + "1."
# W (12-12 05:00): P with one check of the LIST in place of "once / not a second time". Under P count is 7-12 points below the default thinking in
# every condition (digits 2 and 3 kinds, letters); the errors are at 6-8 targets: a target missing from the list, one listed twice, or the list
# miscounted — one pass with no check. The check stays selective (only the targets), so the reading is still the synesthete's.
# F (12-12 06:30): the reference for the SELECTIVE part of P — P's sentence with "every symbol" in place of "only the {t}s", the list opened in
# the same way. (R, the full reading without an opened list, makes the model close its thinking at once: no word generated in 90-100%.)
PREFILLS["F"] = ("I go through the picture and write down every symbol and where it is, once. Then I answer from these positions, without going over "
                 "the picture a second time.\nThe symbols are at:\n")
PREFILLS["W"] = ("I pick out only the {t}s and write down where each of them is. Then I look at the picture once more, only to check that no {t} is missing "
                 "from the list and none is listed twice, and I answer from these positions.\nThe {t}s are at:\n")
# E, O (12-12 13:20): the opened unit by question type. The first sentence is shared with P
# ("I pick out only the {t}s" — the part tied to the association); what is opened after it depends on the question. P's position list stays the
# candidate for the grid questions (inout5, pathopen). P lost 11 points on count (17 of 71 wrong items: exact list, answer one above its length;
# 31: another symbol listed; 13: a target missing) and gained nothing on figure (scattered symbols written as cells of a made-up grid; the list
# runs on) — logs/p_drop.py, log 409.
# E (count): a numbered enumeration in reading order, opened at "1."; the count is the last number. Own basis: an unnumbered list is miscounted (the
#   17 exact-list items). The format is the one Molmo (CVPR 2025) is TRAINED with; its numbers (Table 4a / 4b, PixMo-Count: point-then-count 86.3
#   against count-only 80.2, ordered points 86.3 against unordered 74.1) are training ablations of models fine-tuned on PixMo-Points and PixMo-Count
#   ("Training with points in a predicable spatial order ... works significantly better than training with unordered points"), NOT evidence that
#   asking for an order or for numbers at inference helps (corrected 12-12, log 418; first written as the basis of E). The number and the order are in
#   ONE candidate: numbers alone can repair at most the 17 exact-list items (82.2 -> 86.5, below the default thinking's 93.5).
# O (figure): no position list; the opened unit is a description of the outline of the group. The basis first given here ("a text list of points
#   does not give the shape", Hyperphantasia, NeurIPS 2025 D&B: 0-1% for all models but one) does NOT hold (corrected 12-12, log 418): those numbers
#   are its text-only Seven Segments task (Table 10: a 3 x 6 grid of dots given by index and a list of connections; the answer is the 3-digit number
#   drawn), and on Connect the Dots (dots on an object's contour, four options) Qwen VL 2.5 32B has 68 / 32 / 34. Result of step 1: O loses 30 to 38
#   points against the default thinking on each of the four sets (logs/unit_read.py show).
# Chosen per question type on new dev items (seed 2) against the default thinking: logs/unit_dev.sh, logs/unit_read.py.
PREFILLS["E"] = ("I pick out only the {t}s. I go through the picture from the top to the bottom, and from left to right, and number each {t} as I come "
                 "to it, writing down where it is, once. The last number is how many {t}s there are.\n1.")
PREFILLS["O"] = ("I pick out only the {t}s. I do not write down where each of them is. I look at all the {t}s together, as one group, and describe the "
                 "outline that the group traces.\nTaken together, the {t}s trace")


# L (12-12 14:45): LOOK forms, one per task. The first
# sentence rules out any copy of the picture (no grid, no list of positions); the opened unit is the FIRST STEP of a procedure whose every step reads
# one thing from the picture (a walk along the line, around the outline, over the groups, along the route), so that the thinking cannot go on from a
# text copy and cannot end on one glance. Why not a single opened statement: form O (figure, "Taken together, the {t}s trace") ends the thinking after
# one line and gives 17 against 47 for the default thinking (adapter, dev items of seed 2, budget 1024). First wording, a pilot: no choice was made.
LOOK_HEAD = "I do not copy the picture into text: no grid and no list of positions. I keep looking at the picture itself and read from it only what the next step needs.\n"
PREFILLS["L"] = {
    "path": LOOK_HEAD + "I follow the line of {t}s from S, one step at a time.\nStep 1: from S the line goes",
    "figure": LOOK_HEAD + "I go around the outline that the {t}s trace, from one {t} to the next.\nStarting from the topmost {t}, the outline goes",
    "groups": LOOK_HEAD + "I go over the picture region by region and name each separate group of {t}s once.\nGroup 1 is in the",
    "compose": LOOK_HEAD + "I look only at the inside of the square that the {t}s form.\nInside the square I see",
    "trail": LOOK_HEAD + "I trace the route in the picture, line by line.\nThe line from the 1 to the 2 runs",
}


# M (12-12 15:05): L with a written STATE. L on pathopen (adapter, items 0-99 of seed 1, budget 1024): no copy (2% of the thinkings hold five full rows,
# default 97%), but the walk has nothing to stand on: "Step 2: it goes right. / Step 3: it goes down. / ..." runs in a circle until the budget (75% closed
# by it), 66 against 71 for the default thinking and 92 for P. M keeps the rule against a copy of the picture and has every step write the ONE thing the
# next look needs: the cell the walk is in (pathopen), the cell where a group is first met (groups), the two corners of the square (compose), the four
# way points (trail), the next corner of the outline (figure); what lies around that place is read from the picture at each step. First wording, a pilot.
PREFILLS["M"] = {
    "path": ("I do not copy the picture into text: no grid and no list of all the {t}s. I follow the line of {t}s from S one cell at a time and keep looking at "
             "the picture itself. Each step is one line: the cell I am in and, read from the picture, the side on which the line goes on. I stop at the "
             "right edge.\nStep 1: I am in row"),
    "groups": ("I do not copy the picture into text: no grid and no list of all the {t}s. I go through the picture region by region and keep looking at the "
               "picture itself. Each separate group of {t}s gets one line: the cell where I first meet it and how far it reaches.\nGroup 1: first met in row"),
    "compose": ("I do not copy the picture into text: no grid and no list of all the symbols. I find the square that the {t}s form and keep looking at the "
                "picture itself. I write its top-left and its bottom-right corner, then one line for each {q} that I see inside it.\nThe top-left corner of "
                "the square is in row"),
    "trail": ("I do not copy the picture into text: no grid. I find the four way points and keep looking at the picture itself. I write one line for each "
              "way point, then one line for each pair of lines of the route that could cross.\nThe 1 is in row"),
    "figure": ("I do not copy the picture into text: no list of all the symbols. I go around the outline that the {t}s trace and keep looking at the picture "
               "itself. Each line names the next corner or turn of the outline and where it lies in the picture.\nThe outline starts at the top, at"),
}


# (12-12 16:10) Forms built on P.
# What they rest on (log 416-419): the picture is looked at while positions are written; a sweep over the picture is read reliably, a single cell looked
# up later is not (L, M); P names the item's target only. A task without a key takes P's sentence.
#   Q  P's free list of the symbols the QUESTION needs: compose = the square's digit and the counted digit; trail = the four way points.
#   R  P's list written as a sweep: every row from top to bottom gets one line with the columns that hold a listed symbol (grid tasks).
#   G  a map in place of a list: every row is written once, cell by cell, the listed symbols where they are and a dot for any other symbol; which
#      cells are neighbours stays visible (grid tasks).
P_TAIL = " Then I answer from these positions, without going over the picture a second time.\n"
G_TAIL = " Then I answer from this map, without going over the picture a second time.\n"
PREFILLS["Q"] = {
    "compose": "I pick out only the {t}s and the {q}s and write down where each of them is, once." + P_TAIL + "The {t}s are at:\n",
    "trail": "I pick out only the " + ", the ".join(WAY_Q[:-1]) + " and the " + WAY_Q[-1] + " and write down where each of them is, once." + P_TAIL + f"The {WAY_Q[0]} is at",
}
R_HEAD = ("I pick out only the {t}s and write down where each of them is, once: I go through the rows from top to bottom and give for each row the "
          "columns that hold a {t}.")
PREFILLS["R"] = {
    "path": R_HEAD + P_TAIL + "Row 1:", "groups": R_HEAD + P_TAIL + "Row 1:",
    "compose": ("I pick out only the {t}s and the {q}s and write down where each of them is, once: I go through the rows from top to bottom and give for "
                "each row the columns that hold a {t} and the columns that hold a {q}." + P_TAIL + "Row 1:"),
    "trail": PREFILLS["Q"]["trail"],
}
G_HEAD = ("I pick out only the {t}s. I go through the rows from top to bottom and write each row once, cell by cell: {t} where there is a {t}, a dot for "
          "any other symbol.")
PREFILLS["G"] = {
    "path": G_HEAD + " The letters S, A, B and C stay at the side of their rows." + G_TAIL + "Row 1:", "groups": G_HEAD + G_TAIL + "Row 1:",
    "compose": ("I pick out only the {t}s and the {q}s. I go through the rows from top to bottom and write each row once, cell by cell: {t} where there "
                "is a {t}, {q} where there is a {q}, a dot for any other symbol." + G_TAIL + "Row 1:"),
    "trail": ("I pick out only the 1, the 2, the 3 and the 4. I go through the rows from top to bottom and write each row once, cell by cell: 1, 2, 3 or "
              "4 where there is one, a dot for any other symbol." + G_TAIL + "Row 1:"),
}

# (12-12 16:20) Round 2, groups. Finding of round 1 (logs/abc_why.py): with the adapter the map G is written exactly on 94 of 100 items, an exact
# solver gets 97 right from the model's own map, the model 20: it counts the runs of each row and does not join a run with the run below it. The
# position list P: 86 right for the solver, 38 for the model (a cell and the cell under it are called separate groups). So the form states how
# the rows are joined:
#   C  one sweep: per row the runs of the target as columns, each run with the letter of its group, taken from the run above that shares a column
#   D  the map G first, then the same labelling going down the map
JOIN = ("a run takes the letter of a run in the row above that has a {t} in one of the same columns; a run with no {t} directly above it gets a new "
        "letter; a run under two different letters joins them into one group")
PREFILLS["C"] = {"groups": ("I pick out only the {t}s. I go through the rows from top to bottom and write for each row its runs of {t}s that are side by "
                            "side, as the columns they cover, and behind each run the letter of its group: " + JOIN + ". Then I count the groups that "
                            "are left, without going over the picture a second time.\nRow 1:")}
PREFILLS["D"] = {"groups": (G_HEAD + " Then I go down this map row by row and give every run of {t}s that are side by side the letter of its group: " + JOIN
                            + ". I count the groups that are left, without going over the picture a second time.\nRow 1:")}

# (12-12 16:40) U: P with no symbol named: one sentence for every task; the model itself names the symbols the question is about (P names the item's
# target, which on compose leaves out the counted digit and on trail three of the four way points: P on trail 55 / 60, at the guess level).
PREFILLS["U"] = ("I pick out only the symbols the question asks about and write down where each of them is, once." + P_TAIL + "They are at:\n")

# (12-12 17:50) F (figure): P, then the row profile. Own finding (12-12, P on the six-shape figure, adapter): a thinking that states how many targets
# stand in each row goes with 69% right (n 16), one that does not with 35% (n 29). The sentence asks for that profile after the list.
PREFILLS["F"] = {"figure": ("I pick out only the {t}s and write down where each of them is, once. Then I count how many of them stand in each row, from the "
                            "top row to the bottom row, and name the shape from this row profile, without going over the picture a second time.\n"
                            "The {t}s are at:\n")}

# (12-14 15:25) V: the injected opening without its two
# "one look" parts — ", once" and ", without going over the picture a second time" — and nothing in their place: P for figure, path and compose, Q of
# trail for trail (the forms of the reported cells _s4atp, _s4atpr, _iQr). Why: on figure the opening P does not use a larger budget (adapter 61 at
# 1024, 58 at 4096; own thinking 59 -> 66), and these two parts are what tells the model not to go back to the picture.
V_CUT = (", once", ", without going over the picture a second time")
PREFILLS["V"] = {k_: PREFILLS["P"].replace(V_CUT[0], "").replace(V_CUT[1], "") for k_ in ("figure", "path", "compose", "tally")}
PREFILLS["V"]["trail"] = PREFILLS["Q"]["trail"].replace(V_CUT[0], "").replace(V_CUT[1], "")
assert PREFILLS["V"]["path"] == "I pick out only the {t}s and write down where each of them is. Then I answer from these positions.\nThe {t}s are at:\n"
assert all(PREFILLS["P"].count(c_) == 1 and PREFILLS["Q"]["trail"].count(c_) == 1 for c_ in V_CUT)
# H (12-14 17:15): the opening for a model that answers from one look and
# does not reason on a written copy of the picture. Phi-4's habit, as read from its replies: with its thinking mode on it writes no thinking (median 0-1
# words on the five tasks, screening cells of 12-14; without the answer-only sentence the same on figure 20 of 20 and path 13 of 20, the others a walk
# repeated up to the budget, logs/think_other.py); under P it invents the list (regular coordinates; 53 of 59 budget-closed figure thinkings are one
# pattern repeated, accuracy 12 against 21 for its direct answer; path 34 against 45) and does not compute from a list (trail: four positions, then "0"
# on 97 of 100 items). So H keeps the part of P that is tied to the association - only the targets are looked at - and drops the written list: one
# sentence that says what is looked at, then the statement of the answer, opened right before the answer. Nothing to repeat, nothing to compute in text.
H_HEAD = "I look only at the {t}s and leave the other symbols aside. "
PREFILLS["H"] = {
    "figure": H_HEAD + "Seen together as one group, the {t}s form a",
    "path": H_HEAD + "I start at S and follow the line of {t}s, past its dead ends, to an exit. The line of {t}s ends at exit",
    "compose": "I look only at the {t}s and the {q}s and leave the other symbols aside. The {t}s form the outline of a square. The number of {q}s inside it is",
    "trail": ("I look only at the " + ", the ".join(WAY_Q[:-1]) + " and the " + WAY_Q[-1] + " and leave the other symbols aside. I go in straight lines from the "
              + WAY_Q[0] + " to the " + WAY_Q[1] + "".join(f", then to the {x_}" for x_ in WAY_Q[2:]) + ". The number of times this route crosses itself is"),
    "tally": H_HEAD + "I compare the rows by how many {t}s each of them holds. The row with the most {t}s is row",
}

# (12-14 11:30)
# K: the list of P / Q keyed by the associated COLOUR of the symbols, not by their identity, said as an associator ("to me the 3s look blue": the ink
# is not claimed to be coloured). One change against P (figure, path, compose) and Q of trail: one sentence that gives the colour of each symbol
# the question needs, and "{colour} symbols" in the place of "{t}s". Colour names = the nine basic terms of id9_basic (looks.py, in GREY_ORDER).
# Earlier forms with the synesthete's wording kept the list keyed by identity (Y, Z, old Q: "... so the 3s stand out ... The 3s are at:"; old Q 79.0
# against P 85.0, log 403); a list keyed by colour was not run. Digits only.
K_NAME = dict(zip(GREY_ORDER, ["blue", "green", "purple", "pink", "red", "brown", "orange", "yellow", "grey"]))


def colour_fill(i):
    """Form K for an item."""
    assert args.set == "digits9"
    if args.task == "trail":
        cs_ = [K_NAME[w_] for w_ in WAY]
        return ("To me " + ", ".join(f"the {w_} looks {c_}" for w_, c_ in zip(WAY[:-1], cs_[:-1])) + f" and the {WAY[-1]} looks {cs_[-1]}. I pick out only the "
                + ", the ".join(cs_[:-1]) + f" and the {cs_[-1]} symbol and write down where each of them is, once." + P_TAIL + f"The {cs_[0]} symbol is at")
    t_, c_ = i["target"], K_NAME[i["target"]]          # (12-14 15:20) compose as figure and path: the cell it is compared with (_s4atpr) has form P, which names
    # the target only. The first compose cell (adapter on black) was run with BOTH symbols named ("the 8s look orange and the 7s look green"); its files
    # carry the label _iK2r.
    return f"To me the {t_}s look {c_}. I pick out only the {c_} symbols and write down where each of them is, once." + P_TAIL + f"The {c_} symbols are at:\n"


OPENINGS = {r_["id"]: r_["opening"] for r_ in map(json.loads, open(os.environ["SYN_OPENINGS"]))} if os.environ.get("SYN_OPENINGS") else {}
AGENT_PICK = {}
if os.environ.get("SYN_AGENT"):          # (12-12 20:40) logs/agent_pick.py: for every item the symbols the agent named from the question text
    AGENT_PICK = {r_["id"]: r_ for r_ in map(json.loads, open(os.environ["SYN_AGENT"]))}


def agent_fill(symbols):
    """(12-12 20:40) The list sentence P with a slot for one or more symbols: [[symbol, "one" | "many"], ...] in the order they are named. One symbol
    of which there are many gives P itself, "the 8s and the 7s" gives Q of compose, four single symbols give Q of trail. No symbol: no sentence."""
    if not symbols:
        return ""
    names = [f"the {s_}s" if n_ == "many" else f"the {s_}" for s_, n_ in symbols]
    s0, n0 = symbols[0]
    return ("I pick out only " + (names[0] if len(names) == 1 else ", ".join(names[:-1]) + " and " + names[-1]) + " and write down where each of them is, once."
            + P_TAIL + (f"The {s0}s are at:\n" if n0 == "many" else f"The {s0} is at"))


assert agent_fill([["8", "many"]]) == PREFILLS["P"].format(t="8") and agent_fill([["8", "many"], ["7", "many"]]) == PREFILLS["Q"]["compose"].format(t="8", q="7") \
    and agent_fill([[x_, "one"] for x_ in WAY_Q]) == PREFILLS["Q"]["trail"]


def prefill(i):
    """The first sentence of the thinking for an item ('' without --prefill)."""
    return opening(i, args.prefill) if args.prefill else ""


def opening(i, form):
    """The sentence of the form for an item."""
    if form == "W":          # (12-13) the opening a writer model wrote from the question alone (logs/agent_write.py); after a closing colon the
        o_ = OPENINGS[i["id"]]          # list starts on a new line, as in P
        return o_ + ("\n" if o_.endswith(":") else "")
    if form == "A":          # (12-12 20:40) the symbols come from the agent's reading of the question
        assert args.set == "digits9"
        return agent_fill(AGENT_PICK[i["id"]]["symbols"])
    if form == "K":          # (12-14) the list keyed by the associated colour
        return colour_fill(i)
    text = PREFILLS[form]
    out_ = (text.get("groups" if args.variant == "asgroups" else args.task, PREFILLS["P"]) if isinstance(text, dict) else text).format(t=f'"{i["target"]}"' if args.set == "letters" else i["target"],
                                                                                            q=(f'"{i["counted"]}"' if args.set == "letters" and i.get("counted") else i.get("counted", "")))
    assert not (args.task == "trail" and args.set == "letters" and any(f"the {k_}" in out_ or f" {k_}," in out_ for k_ in "1234")), "this opening names the digit way points"
    return out_


def hint(i):
    """The reasoning instruction of --hint for an item ('' without --hint); the target is written as in the question (8s, "b"s)."""
    if PLACED:          # (12-13) --place prompt: the sentence of the form, in the user's turn
        return ' Start your thinking with these words and go on from them: "' + " ".join(opening(i, PLACED).split()) + '"'
    return HINTS[args.hint].format(t=f'"{i["target"]}"' if args.set == "letters" else i["target"]) if args.hint else ""



def drawn_kinds(i, symbol):
    """(12-21) The kind of every symbol that stands in the item's picture, as the export below lists them (for --preface)."""
    if args.layout == "scattered":
        t_, o_ = {"odd": odd_places, "which": odd_places, "cluster": cluster_places, "count": count_places, "side": side_places, "trail": trail_places}.get(args.task, scattered)(i, symbol)
        return ([w_ for w_, _, _ in i["placed"]] if args.task == "trail" else [i["target"]] * len(t_)) + list(background(i, len(o_)))
    inside_ = {tuple(c) for c in i["cells"]}
    bg_ = background(i, args.grid * args.grid) if i.get("extra") else None
    own_ = {(r_, c_): d_ for d_, r_, c_ in i.get("placed", [])}
    return [own_[(r, c)] if (r, c) in own_ else i["target"] if (r, c) in inside_ else bg_[r * args.grid + c] if bg_ else i["distractor"]
            for r in range(args.grid) for c in range(args.grid)]


def asked(i, symbol, end=None):
    """(12-21) The text of the request: the question as before, and with --preface the mapping in words before it (branch claude/preface-baseline:
    colour_text.with_preface with the kinds drawn in the picture). end: the ending in the place of DIRECT (Orsta)."""
    q = ask(i) + hint(i) + (DIRECT if end is None else end)
    return colour_text.with_preface(args.preface, args.set, drawn_kinds(i, symbol), q) if args.preface else q


def file_name():
    if args.real_items:          # (12-20) real_<folder of the items file><label>
        return "real_" + os.path.basename(os.path.dirname(os.path.abspath(args.real_items))) + args.label
    return (("" if args.task == "figure" else args.task + "_") + f"{args.set}_{args.layout}" + (f"_shapes{args.figures_name or len(args.figures)}" if args.figures else "") + ("_open" if args.no_dead_ends else "") + (f"_f{args.frame}" if args.frame else "") + (f"_gapw{args.gap_width}" if args.gap_width > 1 else "") + ("_lettered" if args.gap_letters else "") + ("_sides" if args.inout_sides else "") + (f"_p{args.trail_points}" if args.task == "trail" and args.trail_points != 4 else "") + ({"fewest": "_few", "mix": "_mostfew", "count": "_cnt", "both": "_both"}.get(args.tally_ask, "") if args.task == "tally" else "") + ("_steps" if args.task == "path" and args.path_ask == "steps" else "") + ("_moves" if args.task == "trail" and args.trail_ask == "moves" else "") + (({"outside": "_out", "mix": "_inout"}.get(args.compose_ask, "") + (f"{round(100 * args.compose_out_share)}" if args.compose_ask == "mix" and args.compose_out_share != 0.5 else "") + ("_lures" if args.compose_lures else "") + (f"_sq{args.compose_square}" if args.compose_square != 5 else "") + (f"_in{args.compose_inside[0]}{args.compose_inside[1]}" if args.compose_inside != [0, 4] else "") + (f"_o{args.compose_outside[0]}{args.compose_outside[1]}" if args.compose_outside != [3, 8] and args.compose_ask != "inside" else "")) if args.task == "compose" else "") + ("_coloured" if args.coloured else "")
            + ("_mixed" if args.mixed else "") + (f"_kinds{args.kinds}" if args.kinds > 2 else "") + (f"_{scheme}" if scheme else "") + ("_targets_only" if args.targets_only else "") + args.label)


items = make_items()
if args.mixed:          # a second background digit from the same class as the first (so the kind of pair stays defined)
    import looks as _lk
    _r = np.random.RandomState(args.seed + 7)
    for _i in items:
        _cls = _lk.GREY_ORDER[:4] if _i["distractor"] in _lk.GREY_ORDER[:4] else _lk.GREY_ORDER[4:]
        _pool = [d for d in _cls if d not in (_i["target"], _i["distractor"])]
        _i["distractor2"] = _pool[_r.randint(len(_pool))]
if args.kinds > 2:          # (12-09) one / two more background kinds per item, drawn from the other symbols of the set
    assert not args.mixed and args.set in ("digits9", "letters") and args.task != "shift"          # (12-11) --model export allowed: its symbol list now carries the background kind of every cell
    _r = np.random.RandomState(args.seed + 13)
    _all = sorted({x for p_ in args.letter_pairs for x in p_.split("/")}) if args.set == "letters" else list("123456789")
    _col = _looks.LOOKS["let14_syn"] if args.set == "letters" else {x: x for x in _all}
    for _i in items:
        _i["extra"] = []
        for _ in range(args.kinds - 2):
            _used = {_col[x] for x in [_i["target"], _i["distractor"]] + _i["extra"]}
            if args.task in ("compose", "trail"):          # (12-13 15:00) the symbols the question asks about (compose: the counted kind; trail: the way points 1-4) are no background kind
                _used |= {_col[x_[0]] for x_ in _i.get("placed", [])}
            _pool = [x for x in _all if _col[x] not in _used]
            if args.min_ink:          # (12-14) a further kind may stand with every kind already in the picture
                _with = [_i["target"], _i["distractor"]] + _i["extra"] + ([x_[0] for x_ in _i.get("placed", [])] if args.task in ("compose", "trail") else [])
                _pool = [x for x in _pool if all(together(x, y_) for y_ in _with)]
                if not _pool:
                    raise SystemExit(f"--min_ink: no further background kind for item {_i['id']}")
            _i["extra"].append(_pool[_r.randint(len(_pool))])
if args.real_items:          # (12-20) the items of the file replace the task's own (after them, so that nothing else of the task changes)
    items = [json.loads(l_) for l_ in open(args.real_items)]
if args.skip:
    items = items[args.skip:]
if args.first:
    items = items[:args.first]
if args.only:          # (12-14) a part of the selected items (the natural length of the thinking is measured on a part of the dev items)
    items = items[:args.only]

if os.environ.get("QUESTIONS"):          # (12-12 20:40) the questions as the model gets them, one line per item, for the agent step (logs/agent_pick.py); no model is loaded
    with open(os.environ["QUESTIONS"], "w") as f_:
        for i in items:
            f_.write(json.dumps({"id": i["id"], "target": i["target"], "distractor": i["distractor"], "counted": i.get("counted"),
                                 "question": asked(i, args.symbols[0])}) + "\n")
    print("questions written:", os.environ["QUESTIONS"], len(items))
    raise SystemExit

if args.model == "pictures":
    if os.environ.get("SYN_ITEMS"):          # (12-13 11:00) mock-ups of task designs: hand-made items from a file instead of the task's own
        items = json.load(open(os.environ["SYN_ITEMS"]))
    print("question of item 0:", asked(items[0], args.symbols[0]))
    if args.prefill:          # (12-14) the given first sentence of the thinking, for the first three items
        for i_ in items[:3]:
            print("opening:", repr(prefill(i_)), "| target", i_["target"], "| distractor", i_["distractor"], "| counted", i_.get("counted"))
    for scheme in (args.schemes or [None]):
        for symbol in args.symbols:
            for j in (json.loads(os.environ["SYN_PICS"]) if os.environ.get("SYN_PICS") else range(4)):          # SYN_PICS (12-13 10:52): the items to draw, as a JSON list
                picture(items[j], symbol).save(os.path.join(os.environ.get("OUT", "."), f"embedded_{file_name()}_s{symbol}_{j}_{items[j]['figure']}.png"))
                if args.task == "shift":
                    picture(items[j], symbol, True).save(os.path.join(os.environ.get("OUT", "."), f"embedded_{file_name()}_s{symbol}_{j}_{items[j]['figure']}_second.png"))
    print([(i["figure"], i["target"], i["distractor"], i["extent"], len(i["cells"])) for i in items[:8]])
    if os.environ.get("ITEMS"):          # all items as a file, to check a task's construction
        json.dump(items, open(os.environ["ITEMS"], "w"))
    raise SystemExit

if args.model == "export":
    # Write the benchmark files (schema: benchmark/README.md). OUT = benchmark root; --split names the split (the split is
    # defined by --seed: test = 0, dev = 1); variants: plain (all black), cue_<mapping> (--schemes), alone (--targets_only).
    root_ = os.path.join(os.environ.get("OUT", "benchmark"), args.task + ("_mixed" if args.mixed else ""), args.split)
    question_ = {"gap": GAP, "odd": ODD, **QUESTIONS}.get(args.task, QUESTION)
    rows_ = []
    for scheme in (args.schemes or [None]):
        variant = "alone" if args.targets_only else f"cue_{scheme}" if scheme else "plain"
        for symbol in args.symbols:
            folder_ = os.path.join(root_, "images", variant, f"s{symbol}")
            os.makedirs(folder_, exist_ok=True)
            for i in items:
                name_ = f"{args.task}{'_mixed' if args.mixed else ''}_{args.split}_{i['id']:04d}"
                picture(i, symbol).save(os.path.join(folder_, name_ + ".png"))
                if scheme == (args.schemes or [None])[0] and not args.targets_only:
                    if args.layout == "scattered":
                        t_, o_ = {"odd": odd_places, "which": odd_places, "cluster": cluster_places, "count": count_places, "side": side_places, "trail": trail_places}.get(args.task, scattered)(i, symbol)
                        geometry = ([[w_, round(float(x), 1), round(float(y), 1)] for w_, (x, y) in zip([w_ for w_, _, _ in i["placed"]] if args.task == "trail" else [i["target"]] * len(t_), t_)]
                                    + [[k_, round(float(x), 1), round(float(y), 1)] for k_, (x, y) in zip(background(i, len(o_)), o_)])
                    else:
                        inside_ = {tuple(c) for c in i["cells"]}
                        bg_ = background(i, args.grid * args.grid) if i.get("extra") else None          # --kinds 3 / 4: the background kind of every cell, as picture() draws it (12-11: was written as the first background kind)
                        own_ = {(r_, c_): d_ for d_, r_, c_ in i.get("placed", [])}          # (12-12) compose / trail: digits of their own in single cells
                        geometry = [[own_[(r, c)] if (r, c) in own_ else i["target"] if (r, c) in inside_ else bg_[r * args.grid + c] if bg_ else i["distractor"]] + [round(float(v), 1) for v in grid_xy(i, r, c, symbol)]
                                    for r in range(args.grid) for c in range(args.grid)]
                    rows_.append({"id": f"{name_}_s{symbol}", "item": name_, "task": args.task + ("_mixed" if args.mixed else ""), "split": args.split, "symbol_size": symbol,
                                  "image": f"images/{{variant}}/s{symbol}/{name_}.png", "question": ask(i) + hint(i) + DIRECT,          # (12-11) + DIRECT: the question as the model is given it (--answer_only)
                                  "background": "mixed" if i.get("distractor2") else "uniform", **({"distractor2": i["distractor2"]} if i.get("distractor2") else {}),
                                  **({"extra": i["extra"]} if i.get("extra") else {}),
                                  "options": (list("ABCD") if args.task in ("line", "boundary") else i.get("options", ANSWERS)),
                                  "answer": ("ABCD"[LINES.index(i["figure"])] if args.task in ("line", "boundary") else i["figure"]),
                                  "answer_meaning": i["figure"], "target": i["target"], "distractor": i["distractor"], "layout": args.layout,
                                  "n_symbols": len(geometry), "symbols": geometry, "generator_seed": args.seed, "pair_kind": pair_kind(i),
                                  **({"marks": [[t_, round(x_, 1), round(y_, 1)] for t_, x_, y_ in marks(i, symbol)], "grid": args.grid, "start_row": i["start_row"],
                                      "exit_rows": dict(zip(EXITS, i["exit_rows"])), "path_cells": i["path"], "dead_end_cells": i["dead_ends"]} if args.task == "path" else {}),
                                  **({"grid": args.grid, "single_target_cell": i["lone"]} if args.task == "inout" else {}),
                                  **({"marks": [[t_, round(x_, 1), round(y_, 1)] for t_, x_, y_ in marks(i, symbol)], "grid": args.grid,
                                      "target_cells": [list(c_) for c_ in i["cells"]], "row_counts": dict(zip(ANSWERS, i["row_counts"]))} if args.task == "tally" else {}),
                                  **({"asks": i["ask"]} if i.get("ask") in ("fewest", "outside", "count", "steps", "moves", "both") or (args.task == "tally" and args.tally_ask == "mix") or (args.task == "compose" and args.compose_ask == "mix") else {}),
                                  **({"grid": args.grid, "target_cells": [list(c_) for c_ in i["cells"]], **{k_: i[k_] for k_ in ("sizes", "box", "counted", "placed", "inside_cells") if k_ in i},
                                      **({"marks": [[t_, round(x_, 1), round(y_, 1)] for t_, x_, y_ in marks(i, symbol)]} if args.frame == "rows" else {})}
                                     if args.task in ("groups", "compose", "trail") else {}),
                                  **({"grid": args.grid, "square_size": i["extent"]} if args.task == "gap" else {})})
    if rows_:
        with open(os.path.join(root_, "items.jsonl"), "w") as f_:
            for r_ in rows_:
                f_.write(json.dumps(r_) + "\n")
    print("exported", args.task, args.split, "variants:", sorted(os.listdir(os.path.join(root_, "images"))), "items:", len(rows_))
    raise SystemExit

import phi4                                  # noqa: E402  (Phi-4-reasoning-vision: its repository's own code, see phi4.py)
model = phi4.load_model(args.model) if phi4.is_phi4(args.model) else AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16, device_map="auto", **({"attn_implementation": "eager"} if os.environ.get("SYN_EAGER") == "1" else {}))
import inject                                # noqa: E402
inject.remember(model)                       # SYN_PROJECT: keeps the unchanged vision encoder before an adapter is folded in
if os.environ.get("SYN_ADAPTER"):
    from peft import PeftModel
    for folder_ in os.environ["SYN_ADAPTER"].split(","):          # several adapters: folded in one after the other
        model = PeftModel.from_pretrained(model, folder_).merge_and_unload()
    print("adapter loaded:", os.environ["SYN_ADAPTER"], flush=True)
model.eval()
processor = phi4.Processor(args.model) if phi4.is_phi4(args.model) else AutoProcessor.from_pretrained(args.model)
import vlm as vlm_          # noqa: E402
vlm_.prepare(processor)          # models that think first are asked to answer directly
processor.tokenizer.padding_side = "left"
# (12-14 01:50) SYN_THINK=1 on the models other than Qwen, as
# logs/think_other.py (literature session, 12-13) found them: Phi-4 starts its reply with "<think>" in place of "<nothink>" (its two reply modes,
# phi4.py), the thinking follows at once and ends with "</think>"; Gemma 4 with enable_thinking=True in its template writes
# "<|channel>thought\n ... <channel|>" and then the answer (the tags are special tokens). An injected opening (--prefill) stands where the model's own
# thinking would start: after "<think>" (Phi-4), after "<|channel>thought\n" (Gemma 4, T_OPEN). Replies are saved in the form of the Qwen cells
# (thinking, "</think>", answer), so the readers need no change.
THINK_ON = os.environ.get("SYN_THINK") == "1"
# (12-14 15:45) Ministral 3 Reasoning (mistralai/Ministral-3-14B-Reasoning-2512; the Instruct model has no thinking): its
# template puts a default system prompt that asks for "[THINK] ... [/THINK]" and then the answer; both tags are special tokens. Family "mistral".
TFAM = ("phi4" if phi4.is_phi4(args.model) else "gemma4" if "gemma-4" in args.model.lower()
        else "mistral" if "mistral" in args.model.lower() and "reasoning" in args.model.lower() else "glm" if "glm-4.1v" in args.model.lower() else "ivl" if "internvl3_5" in args.model.lower() else "orsta" if "orsta" in args.model.lower() else "lcot" if "llama-3.2v-11b-cot" in args.model.lower() else "qwen")
# (12-14 18:50) GLM-4.1V-9B-Thinking (zai-org; a candidate in the place of Gemma 4 26B-A4B): the model always thinks and writes
# "<think> ... </think><answer> ... </answer>" itself (plain added tokens; "</answer>" is one of its end tokens). Family "glm": handled as Ministral's
# tags; the answer tags and the box marks around the answer are left out of the saved reply.
if THINK_ON and TFAM == "phi4":
    phi4.NOTHINK = "<think>"          # the generation prompt then ends with "<think>"
T_KW = {"enable_thinking": True} if THINK_ON and TFAM == "gemma4" else {}
# (12-14 23:50 — InternVL3.5-14B joins the screening pool) InternVL 3.5 thinks when the system prompt of its model card is set ("To enable
# thinking mode, please set the system prompt to our Thinking System Prompt"; the text below is copied from the card of OpenGVLab/InternVL3_5-14B-HF).
# It then writes "<think> ... </think>" (added tokens 151667 / 151668), a newline and the answer. Family "ivl": handled as GLM's tags. The card
# recommends do_sample=True, temperature 0.6 for this mode "to mitigate undesired repetition"; decoding here is the one of the other cells.
IVL_THINK = "You are an AI assistant that rigorously follows this response protocol:\n\n1. First, conduct a detailed analysis of the question. Consider different angles, potential solutions, and reason through the problem step-by-step. Enclose this entire thinking process within <think> and </think> tags.\n\n2. After the thinking section, provide a clear, concise, and direct answer to the user's question. Separate the answer from the think section with a newline.\n\nEnsure that the thinking process is thorough but remains focused on the query. The final answer should be standalone and not reference the thinking section."
# (12-15 16:25) Orsta (One-RL-to-See-Them-All/Orsta-7B, Orsta-32B-0326; MiniMax, V-Triune, arXiv 2505.18129) is
# Qwen2.5-VL after reinforcement learning; its chat template has no thinking switch. Its training code (verl/utils/dataset/rl_dataset.py of
# MiniMax-AI/One-RL-to-See-Them-All, read 12-15) appends to the question "\n\n" + one of ten first sentences + one of ten second sentences, drawn at
# random, and its reward asks for "<think>\n...\n</think>\n<answer>\n\boxed{...}\n</answer>" (reward_server/verify.py). ORSTA_ASK = the first entry of
# each list, joined as the code joins them (every entry was drawn equally often in training; nothing was tuned here). The tags are plain text for
# its tokenizer. Family "orsta": the question ends with ORSTA_ASK in the place of DIRECT (the trained form already gives the answer alone), the
# reply is saved in the form of the Qwen cells (thinking, "</think>", the answer without its box). Only with its own thinking (--grow cells).
ORSTA_ASK = "\n\n" + 'Please solve the problem step by step, providing clear explanations. The reasoning should be enclosed within <think> </think> tags, while the final answer is to be placed within <answer> </answer> tags.' + 'Moreover, the final answer should be inside \\boxed{}. For example: <think>\nreasoning process here\n</think>\n<answer>\n\\boxed{answer here}\n</answer>.'
# (12-16 22:00) LLaVA-CoT (Xkev/Llama-3.2V-11B-cot; ICCV 2025, arXiv 2411.10440) is Llama 3.2 11B Vision trained on answers in four parts,
# "<SUMMARY> .. </SUMMARY> <CAPTION> .. </CAPTION> <REASONING> .. </REASONING> <CONCLUSION> .. </CONCLUSION>" (plain text tags; read in LLaVA-CoT-100k); it has
# no switch and no system prompt (its template refuses one beside a picture). Family "lcot": all before "<CONCLUSION>" is saved as the thinking, the text
# in the conclusion as the answer (its model card: "only keep the outputs between <CONCLUSION> and </CONCLUSION>"). Only the --grow cells.
assert TFAM != "lcot" or (THINK_ON and args.grow), "LLaVA-CoT: the cells with its own thinking only (SYN_THINK=1, --grow)"
assert TFAM != "orsta" or (THINK_ON and args.grow), "Orsta: the cells with its own thinking only (SYN_THINK=1, --grow)"
SYS_ = [{"role": "system", "content": [{"type": "text", "text": IVL_THINK}]}] if THINK_ON and TFAM == "ivl" else []


def sys_(i):          # (12-20) the system turn of an item: SYS_, or with --real_items an item's own system prompt (KIE-HVQA), after InternVL's thinking prompt when that is on
    if args.real_items and i.get("system"):
        if SYS_:
            return [{"role": "system", "content": [{"type": "text", "text": IVL_THINK + "\n\n" + i["system"]}]}]
        return [{"role": "system", "content": i["system"]}]
    return SYS_          # in front of the user turn of every chat
T_OPEN, T_CLOSE = ("<|channel>thought\n", "<channel|>") if TFAM == "gemma4" else ("[THINK]", "[/THINK]") if TFAM == "mistral" else ("<think>", "</think>") if TFAM in ("glm", "ivl", "orsta") else ("", "<CONCLUSION>") if TFAM == "lcot" else ("", "</think>")
T_DROP = ("<answer>", "</answer>", "<|begin_of_box|>", "<|end_of_box|>") if TFAM == "glm" else ("<|im_end|>",) if TFAM == "ivl" else ("<answer>", "</answer>") if TFAM == "orsta" else ("</CONCLUSION>",) if TFAM == "lcot" else ()
g_ = model.generation_config
ENDS_ = ({processor.tokenizer.eos_token_id, processor.tokenizer.pad_token_id} | set(g_.eos_token_id if isinstance(g_.eos_token_id, (list, tuple)) else [g_.eos_token_id])) - {None}
root = out_dir(args.model, "embedded")
import inject                                # noqa: E402  (SYN_INJECT: a look added to the image tokens at run time)
INJECT = inject.setup(model)


def read(path):
    return [json.loads(line) for line in open(path)] if os.path.exists(path) else []


for scheme in (args.schemes or [None]):
    name = file_name()
    summary = {}
    for symbol in args.symbols:
        path = os.path.join(root, f"{name}_s{symbol}.jsonl")
        finished = {r["id"] for r in read(path)}
        todo = [i for i in items if i["id"] not in finished]
        if args.attn_from:
            # (12-12; does the model keep looking at the picture while it thinks, or only while it copies it?) Teacher-forced replay: prompt + the
            # recorded reply in one forward pass; row p of the attention is what the model used to write the token after p.
            assert os.environ.get("SYN_THINK") == "1" and os.environ.get("SYN_EAGER") == "1" and not args.choice and not INJECT and not phi4.is_phi4(args.model)
            tok_ = processor.tokenizer; lab_ = args.label
            args.label = args.attn_from; stem_ = f"{file_name()}_s{symbol}"; src_ = {r["id"]: r for r in read(os.path.join(root, stem_ + ".jsonl"))}; args.label = lab_
            image_id_ = vlm_.base(model).config.image_token_id; end_ = tok_.encode("</think>", add_special_tokens=False); shares_, meta_ = {}, {}
            for i in [i for i in items if i["id"] in src_]:
                r_ = src_[i["id"]]
                assert r_["reply"].startswith(prefill(i)), "give --prefill as the recorded run had it"
                ids_ = tok_.encode(r_["reply"].replace("</think>[budget]", "</think>"), add_special_tokens=False)          # thinking, its closing tag, the answer
                chat_ = [sys_(i) + [{"role": "user", "content": [{"type": "image", "image": picture(i, symbol)}, {"type": "text", "text": asked(i, symbol)}]}]]
                inputs = processor.apply_chat_template(chat_, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True,
                                                       return_tensors="pt").to(model.device, dtype=torch.bfloat16)
                n_in_ = inputs["input_ids"].shape[1]; add_ = torch.tensor([ids_], device=inputs["input_ids"].device)
                grown_ = {k_: torch.cat([v_, torch.zeros(1, add_.shape[1], dtype=v_.dtype, device=v_.device)], 1)
                          for k_, v_ in inputs.items() if k_ not in ("input_ids", "attention_mask") and torch.is_tensor(v_) and v_.shape == inputs["input_ids"].shape}
                more_ = {**inputs, **grown_, "input_ids": torch.cat([inputs["input_ids"], add_], 1),
                         "attention_mask": torch.cat([inputs["attention_mask"], torch.ones(1, add_.shape[1], dtype=inputs["attention_mask"].dtype, device=add_.device)], 1)}
                img_ = (more_["input_ids"][0] == image_id_)
                with torch.no_grad():
                    att_ = model(**more_, output_attentions=True).attentions
                # [layers, tokens of the reply]: the row that wrote reply token k is position n_in - 1 + k
                sh_ = torch.stack([a_[0, :, n_in_ - 1:n_in_ - 1 + len(ids_), :].float()[:, :, img_.to(a_.device)].sum(-1).mean(0).to("cpu") for a_ in att_], 0)
                del att_
                k_end_ = next((k_ for k_ in range(len(ids_)) if ids_[k_:k_ + len(end_)] == end_), len(ids_))
                shares_[f"i{i['id']}"] = sh_.numpy().astype(np.float16)
                meta_[i["id"]] = {"reply_tokens": len(ids_), "given_tokens": len(tok_.encode(prefill(i), add_special_tokens=False)) if args.prefill else 0,
                                  "thinking_ends_at": k_end_, "image_tokens": int(img_.sum()), "prompt_tokens": n_in_, "closed_by_budget": "</think>[budget]" in r_["reply"],
                                  "figure": i["figure"], "answer": r_.get("answer"), "right": r_.get("right")}
                if len(meta_) % 10 == 0:
                    print("attention replay", stem_, len(meta_), "items", flush=True)
            diag_ = out_dir(args.model, "diag")
            np.savez_compressed(os.path.join(diag_, f"think_attn_{stem_}.npz"), **shares_)
            save_json({"model": args.model, "adapter": os.environ.get("SYN_ADAPTER"), "label": args.attn_from, "prefill": args.prefill, "layers": int(sh_.shape[0]), "items": meta_},
                      os.path.join(diag_, f"think_attn_{stem_}.json"))
            print("attention replay written:", stem_, len(meta_), "items", flush=True)
            continue
        if args.cuts:
            # (12-12) The answer at earlier thinking budgets without generating the thinking again. Decoding is greedy, so a run with a
            # smaller budget writes the beginning of the recorded thinking (label --cut_from). For each cut b: a reply whose recorded thinking has more than b
            # tokens is given these b tokens and the closing of the thinking, and answers with up to 24 new tokens (what the budget of a run does; marked
            # [budget]); a reply whose thinking is not longer than b tokens is kept as recorded. Rows carry "cut" and "thinking_tokens".
            assert args.cut_from and os.environ.get("SYN_THINK") == "1" and not args.choice and not INJECT and args.scale == 1.0 and args.task != "shift" \
                and not args.one_image and not args.ask_colour and not phi4.is_phi4(args.model)
            tok_ = processor.tokenizer; lab_ = args.label
            args.label = args.cut_from; src_ = {r["id"]: r for r in read(os.path.join(root, f"{file_name()}_s{symbol}.jsonl"))}
            assert len([i for i in items if i["id"] in src_]) == len(items), f"recorded thinking for {len(src_)} of {len(items)} items: {file_name()}"
            think_ = {}
            for id_, r_ in src_.items():
                t_ = r_["reply"].split("</think>")[0]          # a budget-closed reply was saved as thinking + "\n</think>[budget]\n\n" + answer
                think_[id_] = tok_.encode(t_[:-1] if "</think>[budget]" in r_["reply"] else t_, add_special_tokens=False)
            close_ = tok_.encode("\n</think>\n\n", add_special_tokens=False)
            # --prefill with --cuts: the recorded run started its thinking with that sentence (it is the beginning of the saved reply). The sentence is
            # given, not generated: a cut b keeps the sentence and the first b GENERATED tokens, as the budget of the recorded run counted them.
            pre_n_ = {i["id"]: (len(tok_.encode(prefill(i), add_special_tokens=False)) if args.prefill else 0) for i in items}
            assert all(src_[i["id"]]["reply"].startswith(prefill(i)) for i in items)
            for cut in args.cuts:
                args.label = f"{args.cut_from}c{cut}"; path = os.path.join(root, f"{file_name()}_s{symbol}.jsonl")
                finished = {r["id"] for r in read(path)}
                todo = [i for i in items if i["id"] in src_ and i["id"] not in finished]
                long_ = [i for i in todo if len(think_[i["id"]]) - pre_n_[i["id"]] > cut]; new_ = {}; by_ = {}
                for i in long_:          # a batch holds replies whose given sentence has the same number of tokens
                    by_.setdefault(pre_n_[i["id"]], []).append(i)
                for part in [g_[k_:k_ + args.batch_size] for g_ in by_.values() for k_ in range(0, len(g_), args.batch_size)]:
                    chats = [sys_(i) + [{"role": "user", "content": [{"type": "image", "image": picture(i, symbol)}, {"type": "text", "text": asked(i, symbol)}]}] for i in part]
                    inputs = processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True,
                                                           return_tensors="pt").to(model.device, dtype=torch.bfloat16)
                    add_ = torch.tensor([think_[i["id"]][:pre_n_[i["id"]] + cut] + close_ for i in part], device=inputs["input_ids"].device)
                    grown_ = {k_: torch.cat([v_, torch.zeros(len(part), add_.shape[1], dtype=v_.dtype, device=v_.device)], 1)
                              for k_, v_ in inputs.items() if k_ not in ("input_ids", "attention_mask") and torch.is_tensor(v_) and v_.shape == inputs["input_ids"].shape}
                    more_ = {**inputs, **grown_, "input_ids": torch.cat([inputs["input_ids"], add_], 1),
                             "attention_mask": torch.cat([inputs["attention_mask"], torch.ones(len(part), add_.shape[1], dtype=inputs["attention_mask"].dtype, device=add_.device)], 1)}
                    with torch.no_grad():
                        gen2_ = model.generate(**more_, max_new_tokens=24, do_sample=False)
                    for i, a_ in zip(part, processor.batch_decode(gen2_[:, more_["input_ids"].shape[1]:], skip_special_tokens=True)):
                        new_[i["id"]] = tok_.decode(think_[i["id"]][:pre_n_[i["id"]] + cut], skip_special_tokens=True) + "\n</think>[budget]\n\n" + a_
                with open(path, "a") as f:
                    for i in todo:
                        reply = new_.get(i["id"], src_[i["id"]]["reply"])
                        named = said(reply.split("</think>")[-1]); answer = named[-1] if named else None
                        f.write(json.dumps({"id": i["id"], "figure": i["figure"], "target": i["target"], "distractor": i["distractor"], "extent": i["extent"],
                                            **({"extra": i["extra"]} if i.get("extra") else {}), **({"asked": "shape"} if args.open else {}),
                                            "cut": cut, "thinking_tokens": min(len(think_[i["id"]]) - pre_n_[i["id"]], cut), "reply": reply, "answer": answer, "right": answer == i["figure"]}) + "\n")
                print("cut", cut, os.path.basename(path), "rows", len(todo), "answered again", len(long_), flush=True)
            args.label = lab_
            continue
        if args.answer_again:
            # (12-16 11:35: GLM's answer part runs to the model's own end and the answers are read again) See --answer_again. Greedy decoding:
            # from the recorded thinking the model writes the answer it wrote in the recorded run, now to its end. The thinking of a row that the model ended is
            # encoded again from its saved text (tokenizer check 12-16: the same number of tokens in 1,386 of 1,394 dev rows, one token off in the others; the
            # kept tokens of all 106 budget-closed rows decode to the saved text). A batch holds rows of different lengths: the shorter ones are padded on the left.
            # (12-16 12:31) Family mistral too: Ministral 3 8B Reasoning explains before it answers and was cut
            # after 24 tokens (tokenizer check: 317 of 317 ended rows encode to the recorded count, the kept tokens of all 683 budget-closed rows decode to the saved text).
            # (12-18) Family ivl too, for the rows closed at the budget ONLY: after the close InternVL3.5-2B starts to explain
            # ("Okay, let's see. The problem is ...") and the 24 tokens end before an answer (29-96 of 100 letter dev rows without an answer read). A row whose
            # thinking the model closed itself keeps its saved answer (copied): there InternVL gives the answer in its first line and writes on without an end
            # token (ans_stop_ of the --grow cells), so more tokens would add text behind the answer. The tail is the kept tokens + the close of the --grow cells.
            assert THINK_ON and TFAM in ("glm", "mistral", "ivl") and not args.choice and not args.prefill and not INJECT and args.scale == 1.0 and args.task != "shift" \
                and not args.one_image and not args.ask_colour and not args.grow and not args.cuts and args.label != args.answer_again
            import re as re2_
            import time as time2_
            tok_ = processor.tokenizer; lab_ = args.label
            args.label = args.answer_again; from_ = os.path.join(root, f"{file_name()}_s{symbol}.jsonl"); args.label = lab_
            src_ = {r_["id"]: r_ for r_ in read(from_)}
            kept0_ = {int(k_): v_ for k_, v_ in (json.load(open(from_ + ".grow.kept.json")) if os.path.exists(from_ + ".grow.kept.json") else {}).items()}
            assert all(i["id"] in src_ for i in items), f"--answer_again: {from_} is not complete ({len(src_)} rows for {len(items)} items)"
            assert all(i["id"] in kept0_ for i in items if "[budget]" in src_[i["id"]]["reply"]), f"--answer_again: kept tokens missing for rows closed at the budget in {from_}"
            close_ = tok_.encode("\n" + T_CLOSE + ("<answer>" if TFAM == "glm" else "\n" if TFAM == "ivl" else ""), add_special_tokens=False)          # the budget close of the --grow cells
            end_ids_ = set(ENDS_) | ({tok_.convert_tokens_to_ids("</answer>")} if TFAM == "glm" else set())
            tails_, same_ = {}, []
            for i in todo:
                r_ = src_[i["id"]]
                if "[budget]" in r_["reply"]:
                    tails_[i["id"]] = kept0_[i["id"]] + close_
                elif "</think>" in r_["reply"] and TFAM != "ivl":
                    tails_[i["id"]] = tok_.encode(T_OPEN + r_["reply"].split("</think>")[0] + T_CLOSE, add_special_tokens=False)
            copied_ = [i for i in todo if i["id"] not in tails_]          # a row without a closed thinking: nothing to answer again, the row is copied
            with open(path, "a") as f:
                for i in copied_:
                    f.write(json.dumps({**src_[i["id"]], "answer_tokens": None, "answer_ended": None, "boxed": None, "answer_again": args.answer_again}) + "\n")
            order_ = sorted([i for i in todo if i["id"] in tails_], key=lambda i: -len(tails_[i["id"]]))          # longest first: the batch that needs the most memory comes first
            tc_ = getattr(model.config, "text_config", model.config)
            try:
                kvh_ = getattr(tc_, "num_key_value_heads", None) or tc_.num_attention_heads
                per_tok_ = 2 * tc_.num_hidden_layers * kvh_ * (getattr(tc_, "head_dim", None) or tc_.hidden_size // tc_.num_attention_heads) * 2          # bytes of the cache per token of a row
            except Exception:
                per_tok_ = 600000
            adj_ = [1.0]          # share of the rule's rows that is taken: halved at every out-of-memory error (the batches come longest first, so the
                                  # rows of a batch grow again as the tails get shorter; a fixed number of rows would stay at that of the longest tails)
            def fit_(n_tok_):          # rows that fit at n_tok_ tokens of a row: the rule of rows_g_ of the --grow cells
                if not torch.cuda.is_available():
                    return args.batch_size
                torch.cuda.empty_cache()
                devs_ = sorted({p_.device.index for p_ in model.parameters() if p_.device.type == "cuda"})
                free_ = min(torch.cuda.mem_get_info(d_)[0] for d_ in devs_)
                row_ = (500e6 if TFAM == "lcot" else 0) + per_tok_ * n_tok_ / len(devs_) + 2 * n_tok_ ** 2 + 8 * 2 * getattr(tc_, "hidden_size", 4096) * n_tok_
                return max(1, min(args.batch_size, int(0.8 * adj_[0] * free_ / row_)))
            def answer_(part):          # the new tokens of each row of the batch after its prompt and its tail
                chats = [sys_(i) + [{"role": "user", "content": [{"type": "image", "image": picture(i, symbol)}, {"type": "text", "text": asked(i, symbol)}]}] for i in part]
                inputs = processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True,
                                                       return_tensors="pt", **T_KW).to(model.device, dtype=torch.bfloat16)
                ids_, am_ = inputs["input_ids"], inputs["attention_mask"]
                ext_ = [k_ for k_, v_ in inputs.items() if k_ not in ("input_ids", "attention_mask") and torch.is_tensor(v_) and v_.shape == ids_.shape]          # laid out per token (GLM: the token types): zeros at the pad and at the tail, as run_g_ of the --grow cells gives the tail
                tl_ = [tails_[i["id"]] for i in part]; tmax_ = max(len(t_) for t_ in tl_)
                more_ = {**inputs,
                         **{k_: torch.stack([torch.cat([torch.zeros(tmax_ - len(t_), dtype=inputs[k_].dtype, device=ids_.device), inputs[k_][b_],
                                                        torch.zeros(len(t_), dtype=inputs[k_].dtype, device=ids_.device)]) for b_, t_ in enumerate(tl_)]) for k_ in ext_},
                         "input_ids": torch.stack([torch.cat([torch.full((tmax_ - len(t_),), tok_.pad_token_id, dtype=ids_.dtype, device=ids_.device), ids_[b_],
                                                              torch.tensor(t_, dtype=ids_.dtype, device=ids_.device)]) for b_, t_ in enumerate(tl_)]),
                         "attention_mask": torch.stack([torch.cat([torch.zeros(tmax_ - len(t_), dtype=am_.dtype, device=am_.device), am_[b_],
                                                                   torch.ones(len(t_), dtype=am_.dtype, device=am_.device)]) for b_, t_ in enumerate(tl_)])}
                n_in_ = more_["input_ids"].shape[1]
                with torch.no_grad():
                    gen_ = model.generate(**more_, max_new_tokens=args.ans_tokens, do_sample=False)
                return (gen_[:, n_in_:] if gen_.shape[1] > n_in_ and torch.equal(gen_[:, :n_in_], more_["input_ids"]) else gen_).tolist()
            k0_ = 0; n_tok_all_ = []; n_end_ = n_box_ = 0
            while k0_ < len(order_):
                t0_ = time2_.time(); b_n_ = fit_(700 + len(tails_[order_[k0_]["id"]]) + args.ans_tokens)
                while True:
                    part = order_[k0_:k0_ + b_n_]
                    try:
                        new_ = answer_(part); break
                    except torch.cuda.OutOfMemoryError:
                        if b_n_ == 1:
                            raise
                        b_n_ = max(1, b_n_ // 2); adj_[0] *= 0.5; print("answer again: out of memory, rows of a batch now", b_n_, "(share of the rule", adj_[0], ")", flush=True)
                with open(path, "a") as f:
                    for i, r_new_ in zip(part, new_):
                        r_ = src_[i["id"]]
                        cut_ = next((k_ for k_, t_ in enumerate(r_new_) if t_ in end_ids_), None)
                        a_ids_ = r_new_ if cut_ is None else r_new_[:cut_]
                        raw_ = tok_.decode(a_ids_, skip_special_tokens=False)
                        box_ = re2_.findall(r"<\|begin_of_box\|>(.*?)<\|end_of_box\|>", raw_, flags=re2_.S) if TFAM == "glm" \
                            else [a_ or b_ for a_, b_ in re2_.findall(r"\\boxed\{\s*(?:\\text\{([^{}]*)\}|([^{}]*))\s*\}", raw_)]
                        txt_ = raw_
                        for d_ in T_DROP:
                            txt_ = txt_.replace(d_, "")
                        if "[budget]" in r_["reply"]:
                            reply = r_["reply"].split("[budget]")[0] + "[budget]\n\n" + txt_.lstrip()
                        else:
                            reply = r_["reply"].split("</think>")[0] + "</think>" + txt_
                        named = said(reply.split("</think>")[-1]); answer = named[-1] if named else None
                        f.write(json.dumps({**r_, "reply": reply, "answer": answer, "right": answer == i["figure"], "answer_tokens": len(a_ids_), "answer_ended": cut_ is not None,
                                            "boxed": (box_[-1].strip() if box_ else None), "answer_again": args.answer_again}) + "\n")
                        n_tok_all_.append(len(a_ids_)); n_end_ += cut_ is not None; n_box_ += bool(box_)
                k0_ += len(part)
                print(f"answer again {name}: rows {k0_} of {len(order_)} (batch {len(part)}, longest tail {len(tails_[part[0]['id']])} tokens), {time2_.time() - t0_:.0f} s", flush=True)
            if n_tok_all_:
                print(f"answer again {name}: {len(n_tok_all_)} rows answered again, {len(copied_)} copied; ended by the model {n_end_}, with a boxed answer {n_box_}; "
                      f"answer tokens median {int(np.median(n_tok_all_))}, 95th percentile {int(np.percentile(n_tok_all_, 95))}, longest {max(n_tok_all_)} (cap {args.ans_tokens})", flush=True)
            continue
        if args.grow:
            # (12-14 19:25) How long does the thinking get when nothing cuts it? The thinking is generated in pieces of --grow new tokens.
            # After every piece the tokens of the rows that have not ended are saved (<result file>.grow.json); a later job goes on from there, so a row
            # can pass the length of a 1-hour job. All rows move together (the rows furthest behind go first). At each length of --grow_caps the share of
            # rows that the MODEL ended within that length is taken: at the first cap where it is >= --grow_stop (or at the last cap) the rows still open
            # get the budget close of the family and answer in 24 tokens (marked [budget]), and the cell ends. The file is then the run at that cap.
            # The tokens of the rows closed at the cap are kept (<result file>.grow.kept.json): a cell with a higher cap takes them up (--grow_from).
            # Rows carry "new_tokens" (generated tokens up to the end or the cap) and "thinking_tokens" (tokens before the closing tag; null: no tag).
            assert THINK_ON and not args.choice and not args.prefill and not INJECT and args.scale == 1.0 and args.task != "shift" and not args.one_image \
                and not args.ask_colour and not phi4.is_phi4(args.model) and all(c_ % args.grow == 0 for c_ in args.grow_caps) and args.max_new_tokens == max(args.grow_caps)
            import time as time_
            tok_ = processor.tokenizer; sp_ = path + ".grow.json"; kp_ = path + ".grow.kept.json"
            if args.grow_from and not os.path.exists(sp_) and not finished:          # a higher cap: start from the cell with the lower cap (label --grow_from)
                lab_ = args.label; args.label = args.grow_from; from_ = os.path.join(root, f"{file_name()}_s{symbol}.jsonl"); args.label = lab_
                old_ = {r_["id"]: r_ for r_ in read(from_)}; kept0_ = {int(k_): v_ for k_, v_ in (json.load(open(from_ + ".grow.kept.json")) if os.path.exists(from_ + ".grow.kept.json") else {}).items()}
                assert all(i["id"] in old_ for i in items) and all(i["id"] in kept0_ for i in items if "[budget]" in old_[i["id"]]["reply"]), f"--grow_from: {from_} is not complete"
                with open(sp_ + ".tmp", "w") as f:
                    json.dump({str(i["id"]): kept0_[i["id"]] for i in items if "[budget]" in old_[i["id"]]["reply"]}, f)
                os.replace(sp_ + ".tmp", sp_)
                with open(path, "a") as f:
                    for i in items:
                        if "[budget]" not in old_[i["id"]]["reply"]:
                            f.write(json.dumps(old_[i["id"]]) + "\n")
                finished = {r["id"] for r in read(path)}
                print(f"grow {name}: taken over from {args.grow_from}: {len(finished)} rows ended by the model, {len(items) - len(finished)} rows go on", flush=True)
            st_ = {int(k_): v_ for k_, v_ in (json.load(open(sp_)) if os.path.exists(sp_) else {}).items()}          # id -> the new tokens of a row that has not ended
            kept_ = {int(k_): v_ for k_, v_ in (json.load(open(kp_)) if os.path.exists(kp_) else {}).items()}          # id -> the tokens of a row closed at the cap
            lim_ = [10 ** 9]          # rows of a batch after an out-of-memory error (the saved part of a row only gets longer)
            samp_ = None
            if args.sample:          # (12-14 22:00) greedy decoding ended 2 of 20 thinkings of Qwen3.5-9B on path within 16,384 tokens (15 of the 18 others repeat a line); every model ships sampling
                card_ = {"Qwen/Qwen3.5-9B": dict(temperature=1.0, top_p=0.95, top_k=20, presence=1.5)}          # no generation_config.json; its card, "Thinking mode for general tasks"
                gc_ = model.generation_config
                if args.sample_set:
                    samp_ = dict(temperature=args.sample_set[0], top_p=args.sample_set[1], top_k=int(args.sample_set[2]), presence=args.sample_set[3])
                elif args.model in card_:
                    samp_ = dict(card_[args.model])
                else:
                    assert getattr(gc_, "do_sample", False) and gc_.temperature and gc_.top_p and gc_.top_k, "--sample: this model ships no sampling settings; put the values of its card into card_"
                    samp_ = dict(temperature=float(gc_.temperature), top_p=float(gc_.top_p), top_k=int(gc_.top_k), presence=0.0)
                print("grow: sampling", samp_, "seed", args.seed, flush=True)
                from transformers import LogitsProcessor as LP_, LogitsProcessorList as LPL_
                class Presence_(LP_):          # the presence penalty of the serving frameworks: a token that the row has generated before loses pen_ of its logit
                    def __init__(self, start_, pen_):
                        self.start_, self.pen_ = start_, pen_
                    def __call__(self, input_ids, scores):
                        out_ = input_ids[:, self.start_:]
                        return scores - torch.zeros_like(scores).scatter_(1, out_, self.pen_) if out_.shape[1] else scores
            own_len_ = [r_["new_tokens"] for r_ in read(path) if "[budget]" not in r_["reply"]]          # rows that the model ended (earlier jobs)
            fin_ = set(finished); n_all_ = len(items)
            tc_ = getattr(model.config, "text_config", model.config)
            try:
                kvh_ = getattr(tc_, "num_key_value_heads", None) or tc_.num_attention_heads
                per_tok_ = 2 * tc_.num_hidden_layers * kvh_ * (getattr(tc_, "head_dim", None) or tc_.hidden_size // tc_.num_attention_heads) * 2          # bytes of the cache per token of a row
            except Exception:
                per_tok_ = 600000
            close_ = tok_.encode((" </REASONING>\n\n" if TFAM == "lcot" else "\n") + T_CLOSE + ("<answer>" if TFAM == "glm" else "\n<answer>\n\\boxed{" if TFAM == "orsta" else "" if TFAM in ("gemma4", "mistral", "lcot") else "\n" if TFAM == "ivl" else "\n\n"), add_special_tokens=False)
            tag_ = tok_.encode(T_CLOSE, add_special_tokens=False)
            def tag_at_(ids_):          # (first token of the closing tag, first token after it) in ids_, or None
                at_ = next((k_ for k_ in range(len(ids_) - len(tag_) + 1) if ids_[k_:k_ + len(tag_)] == tag_), None)
                if at_ is not None:
                    return at_, at_ + len(tag_)
                if TFAM not in ("orsta", "lcot") or T_CLOSE not in tok_.decode(ids_, skip_special_tokens=False):
                    return None
                lo_, hi_ = 1, len(ids_)          # a plain-text tag: its tokens depend on the text around it; the shortest start of ids_ whose text holds the tag
                while lo_ < hi_:
                    mid_ = (lo_ + hi_) // 2
                    if T_CLOSE in tok_.decode(ids_[:mid_], skip_special_tokens=False):
                        hi_ = mid_
                    else:
                        lo_ = mid_ + 1
                return max(0, lo_ - len(tag_)), lo_
            def text_g_(ids_):          # the saved form of the Qwen cells: thinking, "</think>", answer
                if TFAM == "qwen":
                    return tok_.decode(ids_, skip_special_tokens=True)
                t_ = tok_.decode(ids_, skip_special_tokens=False)
                for d_ in T_DROP:
                    t_ = t_.replace(d_, "")
                t_ = t_.lstrip() if T_DROP else t_
                t_ = (t_[len(T_OPEN):] if T_OPEN and t_.startswith(T_OPEN) else t_).replace(T_CLOSE, "</think>")
                if TFAM == "orsta":          # \boxed{B} or \boxed{\text{B}} after the thinking -> B
                    h_, sep_, a_ = t_.rpartition("</think>")
                    t_ = h_ + sep_ + re.sub(r"\\boxed\{\s*(?:\\text\{([^{}]*)\}|([^{}]*))\s*\}", lambda m_: m_.group(1) or m_.group(2) or "", a_)
                return t_
            ANS_ = 24          # the tokens of an answer: the number that a row closed at the budget gets for its answer
            def ans_stop_(ids_):
                # (12-15 01:55) The answer of a row ends with its first line, at the latest ANS_ tokens after the thinking was closed. InternVL 3.5 closes
                # its thinking, gives the answer and writes on without an end token ("B", then "Wait, no, ..." and "**Final Answer**" again and again up
                # to the cap: 10-13 of 20 rows on path / compose / trail at natural length). The place in ids_ where the row ends, or None (thinking
                # not closed, or the answer line still open). A model that ends its answer with an end token is not touched.
                p_ = tag_at_(ids_)
                if p_ is None:
                    return None
                a_ = p_[1]
                if args.long_answer:          # (12-20) whole answers: to the model's end token, at most --long_answer tokens
                    return a_ + args.long_answer if len(ids_) - a_ >= args.long_answer else None
                if TFAM == "lcot":          # its conclusion may be a sentence ("The answer is C."): to the closing tag or the model's own end token, at most 256 tokens
                    if "</CONCLUSION>" in tok_.decode(ids_[a_:a_ + 256], skip_special_tokens=False):
                        return next(k_ for k_ in range(a_ + 1, len(ids_) + 1) if "</CONCLUSION>" in tok_.decode(ids_[a_:k_], skip_special_tokens=False))
                    return a_ + 256 if len(ids_) - a_ >= 256 else None
                for k_ in range(1, min(len(ids_) - a_, ANS_) + 1):
                    t_ = tok_.decode(ids_[a_:a_ + k_], skip_special_tokens=(TFAM == "qwen"))
                    for d_ in T_DROP:
                        t_ = t_.replace(d_, "")
                    if "\n" in t_.lstrip():
                        return a_ + k_
                return a_ + ANS_ if len(ids_) - a_ >= ANS_ else None
            def rows_g_(n_tok_):          # rows that fit at n_tok_ tokens (prompt + saved + new) of a row
                # Per card that holds a part of the model, a row needs: its share of the cache at the end of the piece (per_tok_ x tokens / cards), the
                # causal mask of the first pass over the saved tokens (n x n in the model's type) and the activations of that pass (about eight tensors
                # of n x hidden size). 80% of the free memory of the fullest card is used. The first pass is the uncertain part and comes first: an
                # out-of-memory error there costs seconds, halves the rows (safe_g_) and holds for the rest of the cell (lim_).
                if not torch.cuda.is_available():          # a dry run on a CPU
                    return args.batch_size
                torch.cuda.empty_cache()
                devs_ = sorted({p_.device.index for p_ in model.parameters() if p_.device.type == "cuda"})
                free_ = min(torch.cuda.mem_get_info(d_)[0] for d_ in devs_)
                row_ = (500e6 if TFAM == "lcot" else 0) + per_tok_ * n_tok_ / len(devs_) + 2 * n_tok_ ** 2 + 8 * 2 * getattr(tc_, "hidden_size", 4096) * n_tok_
                return max(1, min(args.batch_size, lim_[0], int(0.8 * free_ / row_)))
            def run_g_(part, tails_, n_new_):          # the prompt of each row, then its saved tokens (one length in a batch) -> the new tokens of each row
                chats = [sys_(i) + [{"role": "user", "content": [{"type": "image", "image": picture(i, symbol)}, {"type": "text", "text": asked(i, symbol, ORSTA_ASK if TFAM == "orsta" else None)}]}] for i in part]
                inputs = processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True,
                                                       return_tensors="pt", **T_KW).to(model.device, dtype=torch.bfloat16)
                ids_ = inputs["input_ids"]
                if len(tails_[0]):
                    add_ = torch.tensor(tails_, device=ids_.device)
                    grown_ = {k_: torch.cat([v_, torch.zeros(len(part), add_.shape[1], dtype=v_.dtype, device=v_.device)], 1)
                              for k_, v_ in inputs.items() if k_ not in ("input_ids", "attention_mask") and torch.is_tensor(v_) and v_.shape == ids_.shape}
                    if "cross_attention_mask" in inputs:          # Llama 3.2 Vision: [rows, tokens, pictures, tiles]; generate() extends it in the same way for the tokens it writes
                        x_ = inputs["cross_attention_mask"]; grown_["cross_attention_mask"] = torch.cat([x_, x_[:, -1:].expand(-1, add_.shape[1], -1, -1)], 1)
                    inputs = {**inputs, **grown_, "input_ids": torch.cat([ids_, add_], 1),
                              "attention_mask": torch.cat([inputs["attention_mask"], torch.ones(len(part), add_.shape[1], dtype=inputs["attention_mask"].dtype, device=ids_.device)], 1)}
                n_in_ = inputs["input_ids"].shape[1]
                with torch.no_grad():
                    if samp_:
                        torch.manual_seed(args.seed * 1000003 + 7919 * len(tails_[0]) + part[0]["id"])          # one draw per (seed, length reached, first row of the batch)
                        gen_ = model.generate(**inputs, max_new_tokens=n_new_, do_sample=True, temperature=samp_["temperature"], top_p=samp_["top_p"], top_k=samp_["top_k"],
                                              **({"logits_processor": LPL_([Presence_(ids_.shape[1], samp_["presence"])])} if samp_["presence"] else {}))
                    else:
                        gen_ = model.generate(**inputs, max_new_tokens=n_new_, do_sample=False)
                new_ = gen_[:, n_in_:] if gen_.shape[1] > n_in_ and torch.equal(gen_[:, :n_in_], inputs["input_ids"]) else gen_
                return new_.tolist()
            def safe_g_(group_, len_, n_new_, extra_=()):          # a batch of the group (its rows have len_ saved tokens); with too little memory half as many rows
                k_ = rows_g_(700 + len_ + len(extra_) + n_new_)
                while True:
                    part = group_[:k_]
                    try:
                        return part, run_g_(part, [st_.get(i["id"], [])[:len_] + list(extra_) for i in part], n_new_)
                    except torch.cuda.OutOfMemoryError:
                        if k_ == 1:
                            raise
                        k_ = max(1, k_ // 2); lim_[0] = k_; print("grow: out of memory, rows of a batch now", k_, flush=True)
                    except RuntimeError as e_:          # (12-15 15:35) Qwen3.5: the convolution of its linear-attention layers takes at most 2^31 elements (rows x channels x
                        # tokens) in the first pass over the saved tokens; a 143-GiB card has the memory for more rows than that (Qwen3.5-4B, 78 rows at 4096 saved tokens).
                        if "canUse32BitIndexMath" not in str(e_) or k_ == 1:
                            raise
                        k_ = max(1, k_ // 2); lim_[0] = k_; print("grow: convolution input over 2^31 elements, rows of a batch now", k_, flush=True)
            def write_g_(i, reply, ids_):
                spoken = reply.split("</think>")[-1]; named = said(spoken); answer = named[-1] if named else None
                p_ = tag_at_(ids_); at_ = p_[0] if p_ else None
                with open(path, "a") as f:
                    f.write(json.dumps({"id": i["id"], "figure": i["figure"], "target": i["target"], "distractor": i["distractor"], "extent": i["extent"],
                                        **({"distractor2": i["distractor2"]} if i.get("distractor2") else {}), **({"side": i["side"]} if i.get("side") else {}),
                                        **({"extra": i["extra"]} if i.get("extra") else {}), **({"asked": "shape"} if args.open else {}),
                                        "new_tokens": len(ids_), "thinking_tokens": at_, "reply": reply, "answer": answer, "right": answer == i["figure"]}) + "\n")
                fin_.add(i["id"]); st_.pop(i["id"], None)
            def keep_g_():
                with open(sp_ + ".tmp", "w") as f:
                    json.dump({str(k_): v_ for k_, v_ in st_.items()}, f)
                os.replace(sp_ + ".tmp", sp_)
            def loop_g_(ids_, k_=4, least_=512):          # --loop_fill: the period with which the last max(k_ periods, least_) tokens repeat exactly, or None
                n_ = len(ids_)
                for p_ in range(1, n_ // k_ + 1):
                    m_ = max(k_ * p_, least_)
                    if m_ <= n_ and ids_[-1] == ids_[-1 - p_] and ids_[n_ - m_ + p_:] == ids_[n_ - m_:n_ - p_]:
                        return p_
                return None
            def fill_g_(id_, ids_):          # a row in a loop: its tokens filled up to the last cap; every other row as it is
                top_ = max(args.grow_caps)
                p_ = loop_g_(ids_) if args.loop_fill and not args.sample and len(ids_) < top_ else None
                if p_ is None:
                    return ids_
                with open(path + ".loops.jsonl", "a") as f:
                    f.write(json.dumps({"id": id_, "at": len(ids_), "period": p_}) + "\n")
                return (ids_ + ids_[-p_:] * ((top_ - len(ids_)) // p_ + 1))[:top_]
            if args.loop_fill:          # rows saved by an earlier job
                st_ = {k_: fill_g_(k_, v_) if v_ and len(v_) % args.grow == 0 else v_ for k_, v_ in st_.items()}
            while True:
                open_ = [i for i in items if i["id"] not in fin_]
                if not open_:
                    break
                by_ = {}
                for i in open_:
                    by_.setdefault(len(st_.get(i["id"], [])), []).append(i)
                n0_ = min(by_); t0_ = time_.time()
                share_ = sum(l_ <= n0_ for l_ in own_len_) / n_all_          # rows that the model ended within n0_ tokens
                if n0_ in args.grow_caps and (share_ >= args.grow_stop or n0_ == max(args.grow_caps)):
                    print(f"grow {name}: cap {n0_}: ended by the model within it {share_:.2f} of {n_all_}; {len(open_)} open rows get the budget close", flush=True)
                    while open_:
                        part, new_ = safe_g_(open_, n0_, args.long_answer or 24, close_)
                        for i, r_ in zip(part, new_):
                            ids_ = st_[i["id"]][:n0_]; kept_[i["id"]] = ids_; cut_ = next((k2_ for k2_, t_ in enumerate(r_) if t_ in ENDS_), len(r_)); body_ = text_g_(ids_)
                            after_ = tok_.decode(r_[:cut_], skip_special_tokens=(TFAM == "qwen"))
                            for d_ in T_DROP:
                                after_ = after_.replace(d_, "")
                            if TFAM == "orsta":
                                after_ = after_.split("}")[0]
                            write_g_(i, body_ if "</think>" in body_ else body_ + "\n</think>[budget]\n\n" + (after_.lstrip() if T_DROP else after_), ids_)
                        with open(kp_ + ".tmp", "w") as f:          # the tokens of the rows closed at the cap: a cell with a higher cap goes on from them (--grow_from)
                            json.dump({str(k_): v_ for k_, v_ in kept_.items()}, f)
                        os.replace(kp_ + ".tmp", kp_)
                        keep_g_(); open_ = [i for i in items if i["id"] not in fin_]
                    break
                part, new_ = safe_g_(by_[n0_], n0_, args.grow)
                for i, r_ in zip(part, new_):
                    cut_ = next((k_ for k_, t_ in enumerate(r_) if t_ in ENDS_), None)
                    all_ = st_.get(i["id"], [])[:n0_] + (r_ if cut_ is None else r_[:cut_])
                    stop_ = ans_stop_(all_)
                    if stop_ is not None:
                        all_ = all_[:stop_]
                    if cut_ is not None or len(r_) < args.grow or stop_ is not None:          # the row ended by itself (end token, or its answer line is written)
                        own_len_.append(len(all_)); write_g_(i, text_g_(all_), all_)
                    else:
                        st_[i["id"]] = fill_g_(i["id"], all_)
                keep_g_()
                print(f"grow {name}: {n0_} -> {n0_ + args.grow} tokens, rows {len(part)}, ended by the model {len(own_len_)} of {n_all_}, open {n_all_ - len(fin_)}, "
                      f"{'of these filled to the cap ' + str(sum(len(v_) == max(args.grow_caps) for v_ in st_.values())) + ', ' if args.loop_fill else ''}"
                      f"{time_.time() - t0_:.0f} s", flush=True)
            keep_g_(); todo = []
        parts_ = [todo[k_:k_ + args.batch_size] for k_ in range(0, len(todo), args.batch_size)]
        if args.prefill:          # the sentence is appended to the prompt tokens, so a batch holds items whose sentence has the same number of tokens
            assert os.environ.get("SYN_THINK") == "1" and not args.choice
            pre_ = {i["id"]: processor.tokenizer.encode(T_OPEN + prefill(i), add_special_tokens=False) for i in todo}; by_ = {}          # T_OPEN: Gemma 4's opening tag of the thinking ('' for Qwen, Phi-4)
            for i in todo:
                by_.setdefault(len(pre_[i["id"]]), []).append(i)
            parts_ = [g_[k_:k_ + args.batch_size] for g_ in by_.values() for k_ in range(0, len(g_), args.batch_size)]
            if args.prefill in ("W", "K"):          # (12-13) written openings (12-14: K, colour names) have many lengths: batches in the order of the length; within a batch the shorter
                order_ = sorted(todo, key=lambda i: len(pre_[i["id"]]))          # rows get more padding on the left (below)
                parts_ = [order_[k_:k_ + args.batch_size] for k_ in range(0, len(order_), args.batch_size)]
        for k, part in enumerate(parts_):
            def small_(im):
                if args.scale == 1.0:
                    return im
                less = im.resize((round(im.width * args.scale), round(im.height * args.scale)), Image.LANCZOS)
                if not args.canvas:
                    return less
                page_ = Image.new("RGB", im.size, args.page)
                page_.paste(less, ((im.width - less.width) // 2, (im.height - less.height) // 2))
                return page_
            chats = [sys_(i) + [{"role": "user", "content": [{"type": "image", "image": small_(side_by_side(i, symbol) if args.one_image else picture(i, symbol))},
                                                   *([{"type": "image", "image": small_(picture(i, symbol, True))}] if args.task == "shift" and not args.one_image else []),
                                                   {"type": "text", "text": ((GAP_BY_COLOUR if args.task == "gap" else BY_COLOUR) + hint(i) + DIRECT) if args.ask_colour
                                                                            else asked(i, symbol)}]}]
                     for i in part]
            inputs = processor.apply_chat_template(chats, add_generation_prompt=True, tokenize=True, return_dict=True, padding=True,
                                                   return_tensors="pt", **T_KW).to(model.device, dtype=torch.bfloat16)
            if args.prefill:
                # (12-13) per row: the prompt, then its sentence; a row whose sentence is shorter than the longest of the batch gets the difference as
                # padding on the left, as the processor pads. With sentences of one length this is the earlier code (prompt + sentence, nothing added).
                tails_ = [pre_[i["id"]] for i in part]; n_ = max(len(t_) for t_ in tails_)
                def grow_(v_, ends_, fill_):
                    return torch.stack([torch.cat([torch.full((n_ - len(e_),), fill_, dtype=v_.dtype, device=v_.device), r_,
                                                   torch.tensor(e_, dtype=v_.dtype, device=v_.device)]) for r_, e_ in zip(v_, ends_)])
                grown_ = {k_: grow_(v_, [[0] * len(t_) for t_ in tails_], 0)
                          for k_, v_ in inputs.items() if k_ not in ("input_ids", "attention_mask") and torch.is_tensor(v_) and v_.shape == inputs["input_ids"].shape}
                inputs = {**inputs, **grown_, "input_ids": grow_(inputs["input_ids"], tails_, processor.tokenizer.pad_token_id or 0),
                          "attention_mask": grow_(inputs["attention_mask"], [[1] * len(t_) for t_ in tails_], 0)}
            if args.scale != 1.0 and k == 0:          # how many image tokens the shrunk picture gives (a fixed-size encoder gives the usual number)
                print("image tokens per picture at scale", args.scale, ":",
                      int((inputs["input_ids"][0] == vlm_.base(model).config.image_token_id).sum()), flush=True)
            if INJECT:                       # the same pictures with the looks drawn, for the look added at run time
                was, scheme = scheme, INJECT
                inject.set_coded(processor, [picture(i, symbol) for i in part])
                scheme = was
            if args.choice:                  # padding is on the left, so the last position is the first token of the reply
                # (12-07: line and boundary are asked with the letters (A)-(D): the letters' tokens are scored, the reply is the option's word)
                first_ = [processor.tokenizer.encode(o, add_special_tokens=False)[0] for o in (list("ABCD") if args.task in ("line", "boundary") else ANSWERS)]
                with torch.no_grad():
                    scores_ = model(**inputs).logits[:, -1].float()[:, first_]
                replies = [ANSWERS[int(k_)] for k_ in scores_.argmax(-1)]
                kept_ = {i["id"]: [round(float(v), 3) for v in row_] for i, row_ in zip(part, scores_)}          # the scores of the options, for a bias-corrected reading
            else:
                kept_ = {}
                with torch.no_grad():
                    gen = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
                replies = processor.batch_decode(gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
                if THINK_ON and TFAM != "qwen":
                    # (12-14) Phi-4 / Gemma 4. A row's text = its new tokens up to the first end token, special tokens kept (Gemma's tags are special
                    # tokens). Three cases: the thinking was closed (tag in the text); the row ended without the tag (Phi-4 writes "Square" and the end
                    # token: the text is the reply, saved as it is); the budget is used up (no tag, no end token): the tag is appended and the model
                    # gives its answer in 24 tokens, marked [budget] as on Qwen.
                    ids_ = inputs["input_ids"]; n_in_ = ids_.shape[1]
                    new_ = gen[:, n_in_:] if gen.shape[1] > n_in_ and torch.equal(gen[:, :n_in_], ids_) else gen          # generate() gave prompt + new tokens, or the new tokens alone
                    def text_(row_):
                        row_ = row_.tolist(); cut_ = next((k_ for k_, t_ in enumerate(row_) if t_ in ENDS_), len(row_))
                        return processor.tokenizer.decode(row_[:cut_], skip_special_tokens=False), cut_ < len(row_)
                    rows_ = [text_(r_) for r_ in new_]; after_ = [""] * len(part)
                    if any(T_CLOSE not in t_ and not ended_ for t_, ended_ in rows_):
                        close_ = torch.tensor(processor.tokenizer.encode("\n" + T_CLOSE + ("<answer>" if TFAM == "glm" else "" if TFAM in ("gemma4", "mistral") else "\n" if TFAM == "ivl" else "\n\n"), add_special_tokens=False), device=ids_.device)          # (12-14 19:00) GLM: its answer starts with "<answer>" right after "</think>"; with the closing tag alone it starts a new thinking (100 of 100 path items)
                        full_ = torch.cat([ids_, new_.to(ids_.device), close_.expand(len(part), -1)], 1); n_more_ = full_.shape[1] - n_in_
                        grown_ = {k_: torch.cat([v_, torch.zeros(len(full_), n_more_, dtype=v_.dtype, device=v_.device)], 1)
                                  for k_, v_ in inputs.items() if k_ not in ("input_ids", "attention_mask") and torch.is_tensor(v_) and v_.shape == ids_.shape}
                        more_ = {**inputs, **grown_, "input_ids": full_,
                                 "attention_mask": torch.cat([inputs["attention_mask"], torch.ones(len(full_), n_more_, dtype=inputs["attention_mask"].dtype, device=ids_.device)], 1)}
                        with torch.no_grad():
                            gen2_ = model.generate(**more_, max_new_tokens=24, do_sample=False)
                        new2_ = gen2_[:, full_.shape[1]:] if gen2_.shape[1] > full_.shape[1] and torch.equal(gen2_[:, :full_.shape[1]], full_) else gen2_
                        after_ = [text_(r_)[0] for r_ in new2_]
                    def drop_(t_):          # GLM: the answer tags and box marks are not part of the saved reply
                        for d_ in T_DROP:
                            t_ = t_.replace(d_, "")
                        return t_.lstrip() if T_DROP else t_
                    def norm_(t_):          # the saved form of the Qwen cells
                        t_ = drop_(t_)
                        return (t_[len(T_OPEN):] if T_OPEN and t_.startswith(T_OPEN) else t_).replace(T_CLOSE, "</think>")
                    replies = [norm_(t_) if (T_CLOSE in t_ or ended_) else norm_(t_) + "\n</think>[budget]\n\n" + drop_(a_) for (t_, ended_), a_ in zip(rows_, after_)]
                elif os.environ.get("SYN_THINK") == "1" and any("</think>" not in r for r in replies):
                    # thinking left on (vlm.prepare) and a reply has used all of --max_new_tokens for thinking: the thinking is closed
                    # there and the model gives its answer (a thinking budget). Marked [budget] in the saved reply.
                    close_ = torch.tensor(processor.tokenizer.encode("\n</think>\n\n", add_special_tokens=False), device=gen.device)
                    n_more_ = gen.shape[1] - inputs["input_ids"].shape[1] + len(close_)
                    grown_ = {k_: torch.cat([v_, torch.zeros(len(gen), n_more_, dtype=v_.dtype, device=v_.device)], 1)          # per-token inputs of the
                              for k_, v_ in inputs.items() if k_ not in ("input_ids", "attention_mask")                      # prompt (token types: text = 0)
                              and torch.is_tensor(v_) and v_.shape == inputs["input_ids"].shape}
                    more_ = {**inputs, **grown_, "input_ids": torch.cat([gen, close_.expand(len(gen), -1)], 1),
                             "attention_mask": torch.cat([inputs["attention_mask"], torch.ones(len(gen), gen.shape[1] - inputs["input_ids"].shape[1] + len(close_),
                                                                                              dtype=inputs["attention_mask"].dtype, device=gen.device)], 1)}
                    with torch.no_grad():
                        gen2_ = model.generate(**more_, max_new_tokens=24, do_sample=False)
                    after_ = processor.batch_decode(gen2_[:, more_["input_ids"].shape[1]:], skip_special_tokens=True)
                    replies = [r if "</think>" in r else r + "\n</think>[budget]\n\n" + a_ for r, a_ in zip(replies, after_)]
                if args.prefill:          # the saved thinking starts with the given sentence
                    replies = [prefill(i) + r for i, r in zip(part, replies)]
            with open(path, "a") as f:
                for i, reply in zip(part, replies):
                    spoken = reply.split("</think>")[-1]          # without the model's thinking, if it thought
                    named = [x for x in said(spoken) if x in i["options"]] if args.task == "which" else said(spoken)
                    answer = named[-1] if named else None
                    f.write(json.dumps({"id": i["id"], "figure": i["figure"], "target": i["target"], "distractor": i["distractor"], "extent": i["extent"],
                                        **({"distractor2": i["distractor2"]} if i.get("distractor2") else {}), **({"side": i["side"]} if i.get("side") else {}),
                                        **({"extra": i["extra"]} if i.get("extra") else {}),
                                        **({"scores": kept_[i["id"]]} if i["id"] in kept_ else {}),
                                        **({"asked": "shape"} if args.open else {}), **({"listed": True} if args.listed else {}), **({"locate": True} if args.locate else {}),
                                        "reply": reply, "answer": answer, "right": answer == i["figure"]}) + "\n")
        done = read(path)
        summary[symbol] = {"n": len(done), "accuracy": float(np.mean([r["right"] for r in done]) * 100),
                           "by_figure": {g: float(np.mean([r["right"] for r in done if r["figure"] == g]) * 100) for g in ANSWERS},
                           "answers": {str(g): int(sum(r["answer"] == g for r in done)) for g in ANSWERS + [None]}}
        print(name, "symbol size", symbol, summary[symbol], flush=True)
        save_json({"model": args.model, "adapter": os.environ.get("SYN_ADAPTER"), "params": vars(args), "question": QUESTION, "summary": summary},
                  os.path.join(root, f"embedded_{name}.json"))
