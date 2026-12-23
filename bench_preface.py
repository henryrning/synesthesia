"""bench_preface.py (12-21)
The baseline of the branch claude/preface-baseline (commit 7456b76): the unchanged model gets the black picture and, before the unchanged question, the
association written out in words (embedded.py --preface item, colour_text.py). Final benchmark (5 tasks x digits | letters x easy | hard, 150 items a
group), own thinking, budget 8192. Per group: accuracy of the unchanged model without the text -> with it, the change in points; where the group's
adapter cell is complete, its accuracy beside it. Paired 95% intervals (bootstrap over the items within each group). Right / wrong from the generated
reply, read exactly as bench_gain5.py reads it (its code is run up to the place where the adapter cells are read).
Cells: without the text _v3 / _v4 / _v5 (e|h) 8k; with the text _p3 / _p4 / _p5 (e|h) 8k (figure, path: 3; compose, trail: 4; tally: 5).
Also, as in the branch's README: the share of thinkings that name one of the colour words of the mapping, and the thinking tokens per item.
usage: python bench_preface.py <model folder> [digit adapter tag] [letter adapter tag]"""
import os, re, sys
folder = sys.argv[1]; TD = sys.argv[2] if len(sys.argv) > 2 else None; TL = sys.argv[3] if len(sys.argv) > 3 else None
g_ = open("bench_gain5.py").read(); sys.argv = ["x", folder, TD or "_none", TL or "_none"]
exec(g_[g_.index("import glob"):g_.index("print(f\"{folder}: unchanged")])          # folder, cells(), pick(), base, ad, ok(), tok() of bench_gain5.py
pre = pick(cells(f"results/{folder}", (("easy", "_p3e8k"), ("hard", "_p3h8k"))), cells(f"results/{folder}", (("easy", "_p4e8k"), ("hard", "_p4h8k"))))
pre = {**{k: v for k, v in pre.items() if k[0] != "tally"}, **cells(f"results/{folder}", (("easy", "_p5e8k"), ("hard", "_p5h8k")))}
WORDS = ["blue", "green", "purple", "pink", "red", "brown", "orange", "yellow", "gray", "grey", "teal", "sky blue", "lime", "violet", "light gray"]          # the colour words of id9_basic and let14_syn as colour_text.py writes them (+ grey)
names = lambda r: bool(re.search(r"\b(" + "|".join(WORDS) + r")\b", r["reply"].split("</think>")[0].lower()))          # noqa: E731
print(f"{folder}: black picture -> black picture with the association in words before the question (--preface item); accuracy in %, change in points; [adapter] where its cell is complete")
print(f"  {'':8s}" + "".join(f"{s + ' ' + l:>32s}" for s, l in G) + f"{'task mean':>34s}")
rng = np.random.default_rng(0); rt = np.random.default_rng(1); per_task, diffs, tk, nm = {}, {}, [[], []], [[], []]
for t in TASKS:
    line, a0, a1 = f"  {t:8s}", [], []
    for st, lv in G:
        B, P, A = base.get((t, st, lv)), pre.get((t, st, lv)), ad.get((t, st, lv))
        if B and P:
            for j in range(150): assert str(B[j]["figure"]) == str(P[j]["figure"]) and str(B[j]["target"]) == str(P[j]["target"]), (t, st, lv, j)
            x0 = np.array([ok(t, B[j]) for j in range(150)]); x1 = np.array([ok(t, P[j]) for j in range(150)])
            cell = f"{100 * x0.mean():5.1f} -> {100 * x1.mean():5.1f} ({100 * (x1 - x0).mean():+5.1f})" + (f" [{100 * np.mean([ok(t, r) for r in A.values()]):5.1f}]" if A else " [    -]")
            line += f"{cell:>32s}"; a0.append(100 * x0.mean()); a1.append(100 * x1.mean()); diffs[(t, st, lv)] = x1 - x0
            tk[0] += [tok(B[j]) for j in range(150)]; tk[1] += [tok(P[j]) for j in range(150)]; nm[0] += [names(B[j]) for j in range(150)]; nm[1] += [names(P[j]) for j in range(150)]
        else:
            line += f"{(('%5.1f' % (100 * np.mean([ok(t, r) for r in B.values()]))) if B else '    -') + ' ->     -' + (' (%d rows)' % len(P) if P else ''):>32s}"
    if len(a0) == 4:
        per_task[t] = (np.mean(a0), np.mean(a1)); bt = [np.mean([100 * diffs[(t, st, lv)][rt.integers(0, 150, 150)].mean() for st, lv in G]) for _ in range(3000)]
        line += f"  {np.mean(a0):5.1f} -> {np.mean(a1):5.1f} ({np.mean(a1) - np.mean(a0):+5.1f} [{np.percentile(bt, 2.5):+.1f}, {np.percentile(bt, 97.5):+.1f}])"
    print(line)
print(f"  groups with both cells: {len(diffs)} of 20")
if diffs:
    bs = [np.mean([100 * d[rng.integers(0, 150, 150)].mean() for d in diffs.values()]) for _ in range(3000)]
    print(f"  mean change over these groups: {np.mean([100 * d.mean() for d in diffs.values()]):+.1f} [{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}]")
if len(per_task) == 5:
    m0, m1 = np.mean([v[0] for v in per_task.values()]), np.mean([v[1] for v in per_task.values()])
    print(f"  mean of the five tasks: {m0:.1f} -> {m1:.1f} ({m1 - m0:+.1f})")
if tk[0]:
    print(f"  thinking tokens per item: {np.mean(tk[0]):.0f} -> {np.mean(tk[1]):.0f} ({100 * (np.mean(tk[1]) / np.mean(tk[0]) - 1):+.0f}%)")
    print(f"  thinkings that name a colour word of the mapping: {100 * np.mean(nm[0]):.0f}% -> {100 * np.mean(nm[1]):.0f}%")
