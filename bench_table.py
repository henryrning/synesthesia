"""Benchmark summary, one row per task: plain (black pictures), cue drawn, target alone, and each method on plain pictures.
Accuracy % averaged over the two symbol sizes; for a method also the change against plain with its 95% interval (items
resampled, paired) and the share of the room recovered: (method - plain) / (alone - plain).

usage: bench_table.py <model folder> [label=<results folder of a method> ...]
       e.g. LABEL=_v2t bench_table.py gemma-3-12b-it grey=gemma-3-12b-it__distil_greyT1
env:   TASKS (default: figure odd count path), CUE (the mapping drawn, default id9_two245),
       KIND=helped  only the items with a pattern-class target and a background-class background digit
       KIND=differ  the items whose two digits come from different classes
       LABEL        suffix of the result files (embedded.py --label), RAW=1 see below
       VS=<results folder>  the change (and its interval) of every method is taken against this folder instead of plain
"""
import json
import os
import sys

import numpy as np

import looks

HERE = os.path.dirname(os.path.abspath(__file__))
GRID = {"path", "shift", "inout"}
CHANCE = {"count": 16.7, "path": 33.3, "inout": 50.0}
OPTIONS = {"path": ["A", "B", "C"], "inout": ["inside", "outside"]}
dark = set(looks.PATTERN)
cue = os.environ.get("CUE", "id9_two245")
kind, label = os.environ.get("KIND", "all"), os.environ.get("LABEL", "_v2t")
keep = {"all": lambda r: True, "helped": lambda r: r["target"] in dark and r["distractor"] not in dark,
        "differ": lambda r: (r["target"] in dark) != (r["distractor"] in dark)}[kind]
base = sys.argv[1]
methods = [a.split("=") for a in sys.argv[2:]]
tasks = os.environ.get("TASKS", "figure odd count path").split()
rng = np.random.default_rng(0)


def stem(task):
    return ("" if task == "figure" else task + "_") + "digits9_" + ("grid" if task in GRID else "scattered")


def load(folder, name):
    """{(size, id): right} over both symbol sizes, or None when a size is missing."""
    out = {}
    for s in (36, 48):
        f = os.path.join(HERE, "results", folder, "embedded", f"{name}{label}_s{s}.jsonl")
        if not os.path.exists(f):
            return None
        rows = list(map(json.loads, open(f)))
        if rows and "scores" in rows[0] and os.environ.get("RAW") != "1":
            # forced choice (embedded.py --choice): the model's preference for one option letter, whatever the picture, is taken
            # out first: from every option's score its mean over all items of the file is subtracted (the answers come in
            # equal shares, so no labels are used); the option with the highest corrected score is the answer. RAW=1: uncorrected
            sc = np.array([r["scores"] for r in rows])
            options = OPTIONS[name.split("_")[0]]
            for r, k in zip(rows, (sc - sc.mean(0)).argmax(1)):
                r["right"] = options[k] == r["figure"]
        for r in rows:
            if keep(r):
                out[(s, r["id"])] = float(r["right"])
    return out


def acc(d, ids):
    return 100 * np.mean([d[i] for i in ids])


print(f"model {base}; { {'all': 'all items', 'helped': 'dark target & pale background pairs', 'differ': 'pairs from different classes'}[kind]}{label}; mean of symbol sizes 36 and 48\n")
print("| task | chance | plain | cue drawn | alone | " + " | ".join(f"{m} (change [95%], room recovered)" for m, _ in methods) + " |")
print("|---|---|---|---|---|" + "---|" * len(methods))
for task in tasks:
    plain = load(base, stem(task))
    if plain is None:
        continue
    ids = sorted(plain)
    drawn, alone = load(base, stem(task) + "_" + cue), load(base, stem(task) + "_targets_only")
    cells = [task, f"{CHANCE.get(task, 25.0):.1f}", f"{acc(plain, ids):.1f} (n={len(ids)})",
             f"{acc(drawn, ids):.1f}" if drawn and set(ids) <= set(drawn) else "-", f"{acc(alone, ids):.1f}" if alone and set(ids) <= set(alone) else "-"]
    for _, folder in methods:
        m = load(folder, stem(task))
        if m is None or not set(ids) <= set(m):
            cells.append("-")
            continue
        ref = load(os.environ["VS"], stem(task)) if os.environ.get("VS") else plain      # VS: change against this folder instead of plain
        x = np.array([m[i] - ref[i] for i in ids]) * 100
        boot = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        room = (acc(alone, ids) - acc(plain, ids)) if alone and set(ids) <= set(alone) else None
        if room and drawn and set(ids) <= set(drawn) and acc(alone, ids) < acc(drawn, ids):      # "alone" is no upper limit here
            room = None
        cells.append(f"{acc(m, ids):.1f} ({x.mean():+.1f} [{np.percentile(boot, 2.5):+.1f}, {np.percentile(boot, 97.5):+.1f}]"
                     + (f", {x.mean() / room:.2f})" if room and room > 5 else ")"))
    print("| " + " | ".join(cells) + " |")
