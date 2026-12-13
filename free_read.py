"""Judging the free-response form of the tasks (embedded.py: figure --open, path, compose, trail, tally, and of the earlier set
count, inout --inout_sides, path --no_dead_ends, all with --answer_only): right or wrong is read from the reply the model wrote.
Nothing is read from scores of candidate answers.

  figure     the first shape word in the reply: square, rectangle, triangle, diamond, cross, circle. Only the shape's own word
             counts: rhombus for diamond and plus for cross are the two synonyms accepted; circle for a diamond is wrong, and so is
             square for a rectangle or rectangle for a square.
  path       the last exit letter (A, B, C) named in the reply. pathopen (the path without dead ends): the same.
  compose    the reply's number: a bare number (digits or a number word; none, once, twice); in a sentence, the first number after
  trail      the digits named as symbols ("2s", "the 1") are removed; "does not cross", "no crossings" count as 0.
  tally      the last row mark named: a letter A to G (digit pictures), a number 1 to 7 (letter pictures).
  count      the reply's number: a bare number (digits or a number word); in a sentence, the first number after the mentions of
             the target ("8s") are removed. Any number can be answered.
  inout5     the last of inside | above | below | left | right named in the reply.

Per task: accuracy on the black pictures, with the colours drawn, with the targets alone, and of each adapted model on the black
pictures; the change against black in points with a paired 95% interval (items resampled, 4000 times); for figure the accuracy
per shape; the replies given most often.

usage: free_read.py <model folder> [name=<results folder of an adapted model> ...]
       e.g. LABEL=_fd free_read.py Qwen3.6-27B adapter=Qwen3.6-27B__distil_w03
env:   SET     digits9 (default) or letters             LABEL   suffix of the result files (embedded.py --label)
       CUE     the schemes drawn, default the mapping: id9_basic (digits9) or let14_syn (letters); several: the mean of them
       SHAPES  the shape set of the figure run (file names ..._shapes<name>...): --figures_name, or the number of shapes when none was
               given; default 6h (the six shapes in use); 0: a run without --figures
       TASKS   default: figure path compose trail tally; the earlier set: count inout5 pathopen     SIZE    symbol size, default 48
"""
import collections
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SET, LABEL, SIZE = os.environ.get("SET", "digits9"), os.environ.get("LABEL", ""), os.environ.get("SIZE", "48")
CUE = os.environ.get("CUE", "let14_syn" if SET == "letters" else "id9_basic").split()
STEM = {"figure": f"{SET}_scattered_shapes{os.environ.get('SHAPES', '6h')}".replace("_shapes0", ""), "path": f"path_{SET}_grid",
        "compose": f"compose_{SET}_grid", "trail": f"trail_{SET}_grid", "tally": f"tally_{SET}_grid", "count": f"count_{SET}_scattered",
        "inout5": f"inout_{SET}_grid_sides", "pathopen": f"path_{SET}_grid_open"}
OPT = {"count": ["3", "4", "5", "6", "7", "8"], "inout5": ["inside", "above", "below", "left", "right"], "pathopen": ["A", "B", "C"]}
TASKS = [t for t in STEM if t in os.environ.get("TASKS", "figure path compose trail tally").split()]
NUM = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen".split())}
SYN = {"square": "square", "triangle": "triangle", "diamond": "diamond", "rhombus": "diamond", "cross": "cross", "plus": "cross",
       "circle": "circle", "rectangle": "rectangle", "star": "star", "heart": "heart"}          # star: a shape word that is no answer of the set


def judge(task, reply, target):
    s = reply.split("</think>")[-1].strip().lower()
    if task == "count":
        bare = re.fullmatch(r"\W*(\d+|[a-z]+)\W*", s)
        if bare and (bare.group(1).isdigit() or bare.group(1) in NUM):
            return NUM.get(bare.group(1), bare.group(1)), True
        s2 = re.sub(r"\b%s['’]?s\b" % re.escape(str(target)), " ", s)
        found = re.findall(r"\b(\d+|" + "|".join(NUM) + r")\b", s2)
        return (NUM.get(found[0], found[0]) if found else None), False
    if task in ("compose", "trail"):          # a number, free response: a bare number (digits or a word); in a sentence, the first number
        words = {**NUM, "none": "0", "once": "1", "twice": "2"}          # after the digits named as symbols ("2s", "the 1") are removed
        bare = re.fullmatch(r"\W*(\d+|[a-z]+)\W*", s)
        if bare and (bare.group(1).isdigit() or bare.group(1) in words):
            return words.get(bare.group(1), bare.group(1)), True
        if re.search(r"\b(does not|doesn't|do not|don't|never|no) (cross|intersect)|\bno (crossings?|intersections?)\b", s):
            return "0", False
        s2 = re.sub(r"\b\d['’]?s\b|\b(?:the|to|from|and) \d\b(?! (?:times?|crossings?))", " ", s)
        found = re.findall(r"\b(\d+|" + "|".join(words) + r")\b", s2)
        return (words.get(found[0], found[0]) if found else None), False
    if task == "tally":           # the last row mark named: a letter A-G (digit pictures), a number 1-7 (letter pictures: the target is a letter)
        mark = "[1-7]" if str(target).isalpha() else "[A-G]"
        found = re.findall(r"\b(" + mark + r")\b", reply.split("</think>")[-1])
        return (found[-1] if found else None), bool(re.fullmatch(r"\W*" + mark + r"\W*", reply.split("</think>")[-1].strip()))
    if task == "inout5":          # the last of the five answers named (as embedded.py reads a reply that reasons first)
        found = re.findall(r"\b(" + "|".join(OPT[task]) + r")\b", s)
        return (found[-1] if found else None), bool(re.fullmatch(r"\W*[a-z]+\W*", s))
    if task in ("path", "pathopen"):        # the last exit letter named
        found = re.findall(r"\b([ABC])\b", reply.split("</think>")[-1])
        return (found[-1] if found else None), bool(re.fullmatch(r"\W*[ABC]\W*", reply.split("</think>")[-1].strip()))
    found = re.findall(r"\b(" + "|".join(SYN) + r")s?\b", s)
    return (SYN[found[0]] if found else None), bool(re.fullmatch(r"\W*(an? )?[a-z+]+\W*", s))


def right(folder, task, cond):
    f = os.path.join(HERE, "results", folder, "embedded", f"{STEM[task]}{cond}{LABEL}_s{SIZE}.jsonl")
    if not os.path.exists(f):
        return None, None
    rows = sorted([json.loads(line) for line in open(f)], key=lambda r: r["id"])
    if task == "figure" and any(r.get("asked") != "shape" for r in rows):          # rows of the question with the list of options
        return None, None
    return np.array([float(judge(task, r["reply"], r["target"])[0] == str(r["figure"])) for r in rows]) * 100, rows


if __name__ == "__main__":
    model, others = sys.argv[1], [a.split("=", 1) for a in sys.argv[2:]]
    rng = np.random.default_rng(0)
    for task in TASKS:
        print(f"== {task} ({model}, {SET})")
        base, base_rows = right(model, task, "")
        drawn = [right(model, task, "_" + c)[0] for c in CUE]
        lines = [("black", base, base_rows), ("drawn", None if any(d is None for d in drawn) else np.mean(drawn, 0), None),
                 ("alone", *right(model, task, "_targets_only"))] + [(name, *right(folder, task, "")) for name, folder in others]
        for name, acc, rows in lines:
            if acc is None or (base is not None and len(acc) != len(base)):
                print(f"  {name:10s} --")
                continue
            change = ""
            if base is not None and name != "black":
                d = acc - base
                boot = d[rng.integers(0, len(d), (4000, len(d)))].mean(1)
                change = " (%+.1f [%+.1f, %+.1f])" % (d.mean(), *np.percentile(boot, [2.5, 97.5]))
            extra = ""
            if task == "figure" and base_rows is not None:
                shapes = sorted({r["figure"] for r in base_rows}, key=[r["figure"] for r in base_rows].index)
                extra = " | " + ", ".join(f"{s} {acc[[r['figure'] == s for r in base_rows]].mean():.0f}" for s in shapes)
            if rows is not None:
                top = collections.Counter(r["reply"].split("</think>")[-1].strip()[:18] for r in rows).most_common(5)
                extra += f" | replies {top}"
            print(f"  {name:10s} {acc.mean():5.1f}{change}{extra}")
