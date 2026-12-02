"""Table of attn_where.py: where the answering position of the language model looks, black / drawn / adapters.
usage: attn_table.py <model folder> [scheme] [label]
Per task, on the helped pairs (pattern-class target, background-class digits) and on all pairs:
  target     share of the attention to the picture that lands on cells under TARGET digits, mean over the layers LAYERS
  per cell   the same per target cell, relative to a background-digit cell (1 = a target cell gets as much as a background cell)
  change     against black, paired over pictures, 95% interval;  closed = change / (drawn - black)
LAYERS = the --top layers (default 12 of them) where drawn differs most from black on a held-apart half of the pictures; the
numbers are then read on the other half, so the choice of layers is not fitted to the pictures it is reported on.
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
scheme, label = (sys.argv[2:] + ["id9_role", ""])[:2]
top = int(os.environ.get("TOP", 12))
base = os.path.join(HERE, "results", sys.argv[1], "diag", f"attn_where_{scheme}{label}")
d, z = json.load(open(base + ".json")), np.load(base + ".npz")
task, kind = z["task"], z["pair_kind"]
conds = [k for k in z.files if k not in ("task", "pair_kind")]
cells = {(r["task"], r["pair_kind"]): np.array(r["cells"]) for r in d["rows"] if r["condition"] == "black"}
r = np.random.default_rng(0)


def ci(v):
    b = [v[r.integers(0, len(v), len(v))].mean() for _ in range(5000)]
    return f"{v.mean():+.3f} [{np.percentile(b, 2.5):+.3f}, {np.percentile(b, 97.5):+.3f}]"


print(f"{sys.argv[1]}: {len(task)} pictures, {z['black'].shape[1]} layers; layers chosen on the even pictures, numbers from the odd ones\n")
for t in dict.fromkeys(task):
    for which, sel in [("helped pairs", (task == t) & (kind == "pattern/background")), ("all pairs", task == t)]:
        idx = np.flatnonzero(sel)
        fit, read = idx[::2], idx[1::2]
        gain = (z["drawn"][fit, :, 1] - z["black"][fit, :, 1]).mean(0)          # per layer: drawn - black, mass on target cells
        layers = np.sort(np.argsort(-gain)[:top])
        tm = {c: z[c][read][:, layers, 1].mean(1) for c in conds}              # per picture: mass on target cells, mean over the chosen layers
        bm = {c: z[c][read][:, layers, 2].mean(1) for c in conds}
        wm = {c: z[c][read][:, layers, 0].mean(1) for c in conds}
        n_t = np.mean([cells[(t, k)][1] for k in kind[read]]); n_b = np.mean([cells[(t, k)][2] for k in kind[read]])
        print(f"### {t}, {which} (n={len(read)}; layers {layers.tolist()}; target cells {n_t:.0f}, background-digit cells {n_b:.0f} of {d['side'] ** 2})\n")
        print("| condition | target | background digits | white | per cell, target / background | change of target vs black | closed |\n|---|---|---|---|---|---|---|")
        full = (tm["drawn"] - tm["black"]).mean()
        for c in conds:
            ratio = (tm[c].mean() / n_t) / (bm[c].mean() / n_b)
            ch = "" if c == "black" else ci(tm[c] - tm["black"])
            closed = "" if c in ("black", "drawn") else f"{(tm[c] - tm['black']).mean() / full * 100:.0f}%"
            print(f"| {c} | {tm[c].mean():.3f} | {bm[c].mean():.3f} | {wm[c].mean():.3f} | {ratio:.2f} | {ch} | {closed} |")
        print()
