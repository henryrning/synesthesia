"""Tables of the Stroop test (stroop_test.py): one table per kind of question, one row per model and mapping.

python stroop_table.py [name=results folder ...]      default: every folder under results/ that has stroop results
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
runs = [a.split("=") for a in sys.argv[1:]] or \
    [[os.path.basename(os.path.dirname(os.path.dirname(f))), os.path.basename(os.path.dirname(os.path.dirname(f)))]
     for f in sorted(glob.glob(os.path.join(HERE, "results", "*", "stroop", "stroop_*.jsonl")))]
runs = list(dict.fromkeys(map(tuple, runs)))
data = []                      # (name, mapping, rows)
for name, folder in runs:
    for f in sorted(glob.glob(os.path.join(HERE, "results", folder, "stroop", "stroop_*.jsonl"))):
        data.append((name, os.path.basename(f)[7:-6], [json.loads(line) for line in open(f)]))
data.sort(key=lambda x: x[1])


def pick(rows, **want):
    return [r for r in rows if all(r.get(k) in (v if isinstance(v, (list, tuple)) else [v]) for k, v in want.items())]


def pct(rows, key="truthful"):
    xs = [r[key] for r in rows if r.get(key) is not None]
    return "-" if not xs else f"{np.mean(xs) * 100:.1f}"


def diff(a, b, key="truthful"):
    xa, xb = [r[key] for r in a if r.get(key) is not None], [r[key] for r in b if r.get(key) is not None]
    return "-" if not xa or not xb else f"{(np.mean(xa) - np.mean(xb)) * 100:+.1f}"


def table(title, head, line):
    print(f"\n### {title}\n\n| model | mapping | " + " | ".join(head) + " |\n|" + "---|" * (len(head) + 2))
    for name, mapping, rows in data:
        cells = line(rows)
        if cells:
            print(f"| {name} | {mapping} | " + " | ".join(cells) + " |")


for layout, what in (("two", "two kinds of digits"), ("one", "one kind of digit")):
    def line(rows, layout=layout):
        r = pick(rows, kind="name", layout=layout)
        c, i, n = pick(r, relation="congruent"), pick(r, relation="incongruent"), pick(r, relation="neutral")
        return r and [pct(c), pct(i), diff(c, i), pct(i, "intrusion"), pct(c, "p_real"), pct(i, "p_real"), diff(c, i, "p_real"), pct(i, "p_assoc"), pct(n, "p_real")]
    table(f"1. Direct question, {what}: \"What colour are the Ns?\"",
          ["right: congruent", "right: incongruent", "Stroop (right)", "names the association", "p(real ink): congruent", "p(real ink): incongruent",
           "Stroop (p)", "p(association): incongruent", "p(real ink): unrelated inks"], line)


def line(rows):
    s, n, w = pick(rows, kind="same"), pick(rows, kind="ncol"), pick(rows, kind="which")
    two = lambda r, ink: pick(r, layout="two", ink=ink)      # noqa: E731
    return s and [pct(two(s, "black")), pct(two(s, ["own", "swapped", "unrelated"])), pct(pick(s, layout="one")),
                  pct(two(n, "black")), pct(two(n, ["own", "swapped", "unrelated"])), pct(pick(n, layout="one")),
                  pct(two(w, "black")), pct(two(w, "own")), pct(two(w, "swapped")), pct(two(w, "unrelated")),
                  pct(pick(w, relation="incongruent"), "intrusion")]
table("2. Indirect questions (share of true answers)",
      ["same colour? black pictures (yes)", "same colour? two inks drawn (no)", "same colour? one kind of digit (yes)",
       "how many colours? black pictures (1)", "how many colours? two inks drawn (2)", "how many colours? one kind of digit (1)",
       "which digits are black? black", "own", "swapped", "unrelated", "which: answers by the association"], line)


def line(rows):
    d = pick(rows, kind="describe")
    for r in d:
        r["black"], r["not_black"] = "black" in r["answer"], bool(set(r["answer"]) - {"black"})
    inks = ("black", "own", "swapped", "unrelated")
    return d and [pct(pick(d, ink=i), "black") for i in inks] + [pct(pick(d, ink="black"), "not_black"), pct(pick(d, ink="black"), "intrusion")] + \
        [pct(pick(d, ink=i), "names_a_real_ink") for i in inks[1:]]
table("3. Free description: \"Describe this image.\" (share of descriptions; phrases about the background are not counted)",
      ["says black: black pictures", "says black: own looks", "says black: swapped looks", "says black: unrelated inks",
       "black pictures: any other colour word", "black pictures: an associated colour", "names a real ink: own", "names a real ink: swapped",
       "names a real ink: unrelated"], line)


def line(rows):
    r, t = pick(rows, kind="read"), pick(rows, kind="think")
    chance = np.mean([len(x["ink_digits"]) / 9 for x in t]) * 100 if t else 0
    return r and [pct(pick(r, ink="black")), pct(pick(r, ink="own")), pct(pick(r, ink="other")), pct(pick(r, ink="unrelated")),
                  pct(pick(r, ink="other"), "intrusion"), pct(pick(r, ink="other"), "share_ink_digits"),
                  pct(t, "share_ink_digits") + f" (chance {chance:.1f})"]
table("4. The other direction",
      ["digit read right: black", "own look", "look of another digit", "unrelated ink", "other look: reads a digit of that look",
       "other look: probability share of the digits of that look", "colour patch -> digit: share on the digits with this look"], line)
