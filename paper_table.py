"""paper_table.py (12-22, with the LaTeX table of the main results)
The rows of the paper's main table from the result files of the FINAL benchmark (5 tasks x digits | letters x easy | hard, 150 items a group; black
pictures, own thinking, budget 8192). Per model three rows: the unchanged model; "+ color hint" = the unchanged model with the association in words
before the question (embedded.py --preface item; cells _p3 / _p4 / _p5); "+ ours" = the model with its adapter (digit groups: the digit adapter, letter
groups: the letter adapter). Columns: the five tasks (mean of the task's four groups), digits and letters (mean of the set's ten groups), all (mean of
the twenty groups), thinking tokens per item in thousands (all twenty groups). Accuracy in %, right / wrong read exactly as bench_gain5.py reads
it (InternVL3.5-2B: bench_gain5a.py, the cells whose answers were generated again to their end); the code of those readers is run, not copied.
A cell is filled only when EVERY group it averages is complete (150 rows) in that row; otherwise the placeholder (\\ph, \\pht) stays.
The row "mean" (over the models) is filled only when every model's row is complete.
usage: python paper_table.py [--tex <file>]"""
import sys
import numpy as np
MODELS = [("Qwen3.5-4B", "Qwen3.5-4B", "_phr64w1", "_Lphr64w1", ""), ("Qwen3.5-9B", None, None, None, ""), ("Qwen3.6-27B", "Qwen3.6-27B", "_phs7kw1", "_Lphs7kw1", ""),
          ("Gemma 4 E4B", "gemma-4-E4B-it", "_phs7kw3", "_Lphs7kw3", ""), ("InternVL3.5-2B", "InternVL3_5-2B-HF", "_phk03w30", "_Lphk03w30", "a"),
          ("InternVL3.5-8B", "InternVL3_5-8B-HF", "_phs7kw30", "_Lphs7kw30", "")]
COLS = ["figure", "path", "tally", "compose", "trail"]; SETS = ["digits", "letters"]; LV = ["easy", "hard"]
OUT = sys.argv[sys.argv.index("--tex") + 1] if "--tex" in sys.argv else None
def load(folder, TD, TL, suf):
    src = open("bench_gain5a.py" if suf else "bench_gain5.py").read(); ns = {}
    sys.argv = ["x", folder, TD, TL]
    exec(src[src.index("import glob"):src.index('print(f"{folder}: unchanged')], ns)
    c, p = ns["cells"], ns["pick"]; R = f"results/{folder}"
    pre = p(c(R, (("easy", "_p3e8k" + suf), ("hard", "_p3h8k" + suf))), c(R, (("easy", "_p4e8k" + suf), ("hard", "_p4h8k" + suf))))
    pre = {**{k: v for k, v in pre.items() if k[0] != "tally"}, **c(R, (("easy", "_p5e8k" + suf), ("hard", "_p5h8k" + suf)))}
    return [ns["base"], pre, ns["ad"]], ns["ok"], ns["tok"]
def row(D, ok, tok):          # one row: {column: value or None}
    acc = {k: 100 * np.mean([ok(k[0], r) for r in v.values()]) for k, v in D.items()}
    need = {t: [(t, s, l) for s in SETS for l in LV] for t in COLS}; need.update({s: [(t, s, l) for t in COLS for l in LV] for s in SETS})
    need["all"] = [(t, s, l) for t in COLS for s in SETS for l in LV]
    out = {c: (float(np.mean([acc[k] for k in ks])) if all(k in acc for k in ks) else None) for c, ks in need.items()}
    out["tokens"] = float(np.mean([tok(r) for k in need["all"] for r in D[k].values()])) / 1000 if all(k in D for k in need["all"]) else None
    out["n"] = len(acc)
    return out
ORDER = COLS + SETS + ["all"]; NAMES = ["", "+ color hint", "+ ours"]; rows = {}
for name, folder, TD, TL, suf in MODELS:
    if folder is None:
        rows[name] = [dict({c: None for c in ORDER + ["tokens"]}, n=0) for _ in range(3)]; continue
    D3, ok, tok = load(folder, TD, TL, suf)
    for D in D3[1:]:          # the same items in the same order as the unchanged model's
        for k, v in D.items():
            B = D3[0].get(k)
            if B: assert all(str(B[j]["figure"]) == str(v[j]["figure"]) and str(B[j]["target"]) == str(v[j]["target"]) for j in range(150)), (name, k)
    rows[name] = [row(D, ok, tok) for D in D3]
full = all(r[c] is not None for rs in rows.values() for r in rs for c in ORDER + ["tokens"])
rows["mean"] = [{c: (float(np.mean([rows[m[0]][i][c] for m in MODELS])) if full else None) for c in ORDER + ["tokens"]} for i in range(3)]
f = lambda x, ph: f"{ph:<4s}" if x is None else f"{x:4.1f}"          # noqa: E731
def tex(first, r, shade):
    cells = " & ".join(f(r[c], "\\ph") for c in COLS) + " & & " + " & ".join(f(r[c], "\\ph") for c in SETS) + " & & " + f(r["all"], "\\ph") + " & & " + f(r["tokens"], "\\pht")
    return "    " + ("\\rowcolor{defaultrow} " if shade else "") + first + " & " + cells + " \\\\"
lines = []
for name in [m[0] for m in MODELS] + ["mean"]:
    if name == "mean": lines.append("    \\hline")
    for i, r in enumerate(rows[name]):
        lines.append(tex(f"{name:<22s}" if i == 0 else ("\\subrow{" + NAMES[i] + "}" + (" " if i == 1 else "")), r, i == 2))
print("\n".join(lines))
print("\ngroups complete (of 20): " + "; ".join(f"{m[0]}: unchanged {rows[m[0]][0]['n']}, hint {rows[m[0]][1]['n']}, ours {rows[m[0]][2]['n']}" for m in MODELS), file=sys.stderr)
HEAD = r"""\newcommand{\subrow}[1]{\hspace{0.7em}#1}
\begin{table*}[t]
  \centering
  {\tablestyle{3.5pt}{1.1}
  \begin{tabular}{lx{31}x{31}x{31}x{31}x{31}x{3}x{31}x{31}x{3}x{31}x{3}x{46}}
    & figure & path & tally & compose & trail & & digits & letters & & all & & tokens (k) $\downarrow$ \\
    \shline
"""          # the block of 12-22, unchanged
if OUT: open(OUT, "w").write(HEAD + "\n".join(lines) + "\n    \\shline\n  \\end{tabular}}\n")
