"""The tables of deep_test.py: one row per condition (black, drawn, alone, swap<L>, trained adapters).

Tasks: accuracy % per task (both symbol sizes together) and its mean, and the change against black over all rows of all tasks,
paired by row, with its 95% interval (rows resampled). Forced choice: from every option's score its mean over the rows of
the same task, condition and symbol size is subtracted first (the answers come in equal shares, so no labels are used).
Below the table, per task: the share of the first reply token's probability that lies on the options. Near 0 the model
does not start its reply with the answer and the forced choice does not read it (deep_test.py --direct).
When drawn is above black (its interval lies above 0), for every swap<L>: the share of the gain of drawn over black that is
left when the drawn states only come in after layer L. The layers of align_train.py --deep are read off this line (README.md).
Ink: how often the colour question is answered with black, and how often with the digit's own colour.
Distances (drawn and adapters, when measured): per layer, what is left of the distance between the black and the drawn
picture in the language model's states at the image positions: 1 = nothing closed, 0 = read exactly as the drawn picture.

usage: deep_table.py <model folder> [split, default dev]      e.g. deep_table.py gemma-3-4b-it
env:   TASKS (default: figure count gap path inout)
       VS=<condition>  the change (and its interval) of every row is taken against this condition instead of black
       RAW=1           the option with the highest score as it is, without removing the options' means
"""
import glob
import json
import os
import sys

import numpy as np

import looks

HERE = os.path.dirname(os.path.abspath(__file__))
INKS = ["black", "blue", "green", "purple", "pink", "red", "brown", "orange", "yellow", "grey"]          # as in deep_test.py
OWN = dict(zip(looks.GREY_ORDER, INKS[1:]))
model, split = sys.argv[1], (sys.argv[2] if len(sys.argv) > 2 else "dev")
root = os.path.join(os.environ.get("SYN_RESULTS", os.path.join(HERE, "results")), model, "deep")
tasks = os.environ.get("TASKS", "figure count gap path inout").split()
versus = os.environ.get("VS", "black")
rng = np.random.default_rng(0)


def load(task, cond):
    """{row id: row} with "right" set, or {} when the condition was not run on the task."""
    f = os.path.join(root, f"{task}_{split}_{cond}.jsonl")
    rows = [json.loads(line) for line in open(f)] if os.path.exists(f) else []
    for size in sorted({r["symbol_size"] for r in rows}):
        part = [r for r in rows if r["symbol_size"] == size]
        sc = np.array([r["scores"] for r in part])
        for r, k in zip(part, (sc if os.environ.get("RAW") == "1" else sc - sc.mean(0)).argmax(1)):
            r["right"] = float(r["options"][k] == r["answer"])
    return {r["id"]: r for r in rows}


def order(cond):
    return (["black", "drawn", "alone"].index(cond), 0, "") if cond in ("black", "drawn", "alone") else (3, int(cond[4:]), "") if cond[:4] == "swap" and cond[4:].isdigit() else (4, 0, cond)


found = [os.path.basename(f)[:-len(".jsonl")].split(f"_{split}_", 1) for f in glob.glob(os.path.join(root, f"*_{split}_*.jsonl"))]
conditions = sorted({c for t, c in found if t in tasks}, key=order)
assert conditions, f"no results of deep_test.py in {root}"
data = {(t, c): load(t, c) for t in tasks for c in conditions}
pct = lambda xs: f"{100 * np.mean(xs):.1f}" if len(xs) else "-"      # noqa: E731
chance = {t: 100 / len(next(iter(data[t, c].values()))["options"]) for t in tasks for c in conditions if data[t, c]}

low = {}      # condition: lower end of the interval of its change
print(f"model {model}, {split} items; forced choice{' (uncorrected)' if os.environ.get('RAW') == '1' else ''}; change against {versus}, paired by row\n")
print("| condition | " + " | ".join(tasks) + f" | mean | rows | change against {versus} [95%] | ink named black | ink named the digit's colour |")
print("|---|" + "---|" * (len(tasks) + 5))
print("| chance | " + " | ".join(f"{chance[t]:.1f}" if t in chance else "-" for t in tasks) + f" | {np.mean(list(chance.values())):.1f} | | | | |")
for c in conditions:
    cells = [pct([r["right"] for r in data[t, c].values()]) for t in tasks]
    rows = [r for t in tasks for r in data[t, c].values()]
    pairs = [(r["right"], data[t, versus][i]["right"]) for t in tasks if (t, versus) in data for i, r in data[t, c].items() if i in data[t, versus]]
    change = ""
    if pairs and c != versus:
        x = np.array([m - ref for m, ref in pairs]) * 100
        boot = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)]
        low[c] = np.percentile(boot, 2.5)
        change = f"{x.mean():+.1f} [{low[c]:+.1f}, {np.percentile(boot, 97.5):+.1f}]" + ("" if len(pairs) == len(rows) else f" (n={len(pairs)})")
    named = [(INKS[int(np.argmax(r["ink"]))], OWN[r["ink_digit"]]) for r in rows if "ink" in r]
    print(f"| {c} | " + " | ".join(cells) + f" | {pct([r['right'] for r in rows])} | {len(rows)} | {change} | {pct([n == 'black' for n, _ in named])} | {pct([n == own for n, own in named])} |")

share = {t: [r["on_options"] for c in conditions for r in data[t, c].values() if "on_options" in r] for t in tasks}
if any(share.values()):
    asked = {r.get("direct", False) for t in tasks for c in conditions for r in data[t, c].values()}
    print(f"\nfirst reply token on the options ({'with' if asked == {True} else 'without' if asked == {False} else 'with and without'} --direct), share of its probability: "
          + ", ".join(f"{t} {np.mean(v):.2f}" for t, v in share.items() if v))

swaps = [c for c in conditions if order(c)[0] == 3]
if swaps and versus == "black" and low.get("drawn", 0) > 0:
    def kept(c):
        """Of the gain of drawn over black, the share that swap c gives, over the rows that all three have."""
        ids = [(t, i) for t in tasks for i in data[t, c] if i in data[t, "black"] and i in data[t, "drawn"]]
        gain = lambda cond: np.mean([data[t, cond][i]["right"] - data[t, "black"][i]["right"] for t, i in ids])      # noqa: E731
        return f"{gain(c) / gain('drawn'):.2f}" if ids and gain("drawn") > 0 else "-"
    print("\nof the gain of drawn over black, the share that is left when the drawn states are put in after layer L (same rows): "
          + ", ".join(f"layer {c[4:]} {kept(c)}" for c in swaps))

info = os.path.join(root, f"deep_{split}.json")
last = json.load(open(info))["n_layers"] if os.path.exists(info) else None
for swap, same in ((("swap0", "drawn"),) + (((f"swap{last}", "black"),) if last else ())):      # the two checks of deep_test.py
    both = [(r, data[t, same][i]) for t in tasks if (t, swap) in data and (t, same) in data for i, r in data[t, swap].items() if i in data[t, same]]
    if both:
        print(f"\ncheck: {swap} gives the answer of {same} in {pct([np.argmax(x['scores']) == np.argmax(y['scores']) for x, y in both])}% of {len(both)} rows; "
              f"largest difference between their scores {max(float(np.abs(np.array(x['scores']) - np.array(y['scores'])).max()) for x, y in both):.3f}")

room = {i: r["to_drawn"] for t in tasks if (t, "drawn") in data for i, r in data[t, "drawn"].items() if "to_drawn" in r}
left = {c: {i: r["to_drawn"] for t in tasks for i, r in data[t, c].items() if "to_drawn" in r and i in room} for c in conditions if c != "drawn"}
left = {c: v for c, v in left.items() if v}
if left:
    layers = sorted({k for v in room.values() for k in v}, key=int)
    print("\nwhat is left of the distance between the black and the drawn picture (1 = nothing closed, 0 = read as the drawn picture)\n")
    print("| adapter | rows | " + " | ".join(f"layer {k}" for k in layers) + " |")
    print("|---|---|" + "---|" * len(layers))
    for c, v in left.items():
        cells = []
        for k in layers:
            ids = [i for i, r in v.items() if k in r and k in room[i]]
            cells.append(f"{np.mean([v[i][k] for i in ids]) / np.mean([room[i][k] for i in ids]):.3f}" if ids else "-")
        print(f"| {c} | {len(v)} | " + " | ".join(cells) + " |")
