"""bench_ft.py (12-22)
The task fine-tuning baseline on the FINAL benchmark (5 tasks x digits | letters x easy | hard, 150 items a group, black pictures), next to the
unchanged model and the model with its synesthesia adapter, on the SAME items. Three accuracies per group, in %:
  unchanged   the unchanged model, own thinking, budget 8192            (cells _v3 / _v4 / _v5, as bench_gain5.py)
  ours        the model with its synesthesia adapter, own thinking      (cells _b3 / _b4 / _b5 with the adapter's tag)
  fine-tuned  the model with the task's fine-tuning adapter (one adapter per task and symbol set: tags _FTD<task> digits, _FTL<task> letters;
              LoRA on the language model alone, jobs/sft.sbatch), DIRECT answer (thinking off, 24 new tokens: cells _f3 figure, path; _f4
              compose, trail; _f5 tally; jobs/bench.sbatch, jobs/bench.sbatch). The adapters are trained on the direct-answer form
              of the question; with thinking on they do not end an answer (12-22: Qwen3.5-4B _FTLfigure wrote one token 8,192 times in 150 of
              150 rows).
Right / wrong from the generated reply, read exactly as bench_gain5.py reads it (its code is run, not copied; InternVL3.5-2B with the
suffix a: bench_gain5a.py, the cells whose answers were generated again). A group's fine-tuned number is shown when its file holds 150 rows;
a task mean when all four groups of that column are complete.
usage: python bench_ft.py <model folder> <digit adapter tag> <letter adapter tag> [a]"""
import sys
import numpy as np
folder, TD, TL = sys.argv[1], sys.argv[2], sys.argv[3]; suf = sys.argv[4] if len(sys.argv) > 4 else ""
src = open("bench_gain5a.py" if suf else "bench_gain5.py").read(); ns = {}
sys.argv = ["x", folder, TD, TL]
exec(src[src.index("import glob"):src.index('print(f"{folder}: unchanged')], ns)
cells, ok, base, ad, TASKS, G = ns["cells"], ns["ok"], ns["base"], ns["ad"], ns["TASKS"], ns["G"]
VER = {"figure": 3, "path": 3, "compose": 4, "trail": 4, "tally": 5}
ft = {}
for t in TASKS:
    for st, tag in (("digits", "_FTD" + t), ("letters", "_FTL" + t)):
        got = cells(f"results/{folder}__distil{tag}", (("easy", f"_f{VER[t]}e"), ("hard", f"_f{VER[t]}h")))
        ft.update({k: v for k, v in got.items() if k[0] == t and k[1] == st})
for D in (ad, ft):          # the same items in the same order as the unchanged model's
    for k, v in D.items():
        B = base.get(k)
        if B: assert all(str(B[j]["figure"]) == str(v[j]["figure"]) and str(B[j]["target"]) == str(v[j]["target"]) for j in range(150)), k
acc = lambda D, k: 100 * float(np.mean([ok(k[0], r) for r in D[k].values()])) if k in D else None          # noqa: E731
f1 = lambda x: "    -" if x is None else f"{x:5.1f}"          # noqa: E731
print(f"{folder}: unchanged | ours (digits {TD}, letters {TL}) | fine-tuned on the task (direct answer); final benchmark, black pictures, accuracy in %")
print(f"  {'':8s}" + "".join(f"{s + ' ' + l:>22s}" for s, l in G) + f"{'task mean':>22s}")
means = [[], [], []]
for t in TASKS:
    line, cols = f"  {t:8s}", [[], [], []]
    for st, lv in G:
        a = [acc(D, (t, st, lv)) for D in (base, ad, ft)]
        for i in range(3): cols[i].append(a[i])
        line += "   " + " | ".join(f1(x) for x in a)
    m = [float(np.mean(c)) if all(x is not None for x in c) else None for c in cols]
    for i in range(3): means[i].append(m[i])
    print(line + "   " + " | ".join(f1(x) for x in m))
print(f"  groups with a fine-tuned cell: {len(ft)} of 20")
if all(x is not None for c in means for x in c):
    print("  mean of the five tasks: " + " | ".join(f1(float(np.mean(c))) for c in means))
bad = [(k, sum(1 for r in v.values() if len(str(r.get('reply', ''))) > 40)) for k, v in sorted(ft.items())]
if any(n for _, n in bad): print("  fine-tuned replies longer than 40 characters: " + ", ".join(f"{k[0]} {k[1]} {k[2]} {n}" for k, n in bad if n))
