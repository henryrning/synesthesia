"""bench_gain5a.py (12-21 02:25) = bench_gain5.py read from the cells whose answers were generated again to the
model's own end (labels with the suffix a on the unchanged model AND the adapter: _v3e8ka ... _b5h8ka), for InternVL3.5-2B: 76-100% of its replies are closed at the
budget and its first answer after the close goes on thinking, so its dev results are read this way too (logs/devL_read.py, DEVL_IV2A, entry 698). Reading rule of
devL_read.py for such rows: an answer that did not end within its cap (answer_ended false) states no answer; otherwise the boxed text if there is one, else the
answer part, and in it the LAST answer named (figure: shape word; path: A / B / C; compose, trail: number); tally: tally_both() on the same text.
usage: python bench_gain5a.py InternVL3_5-2B-HF _phk03w30 _Lphk03w30
bench_gain5.py (12-20 16:40): bench_gain4.py with tally read from the two-part question (--tally_ask both:
"Which row has the most <t>s, and how many <t>s are in that row?"; right only when the row and the count are both right; the answer read by embedded.py's
tally_both(), whose text is taken from embedded.py) on the same pictures: labels _v5e8k / _v5h8k (unchanged) and _b5e8k / _b5h8k (adapter). The other
four tasks as in bench_gain4.py. A tally group is shown only from its v5 cells (never mixed with the v4 cells).
bench_gain4.py (12-19): bench_gain.py for benchmark v4 = v3 with the questions of the tasks in V4 changed: compose 60% outside (3-8) + 40% inside 2-7 with 3-8 outside (new pictures), tally 'How many <t>s are in row X?',
trail 'How many moves do you make in all?'. Their cells carry the labels _v4e8k / _v4h8k (unchanged) and _b4e8k / _b4h8k (adapter) and are read as a number.
V4 tasks: environment V4 (default "tally trail"). The rest of this text is bench_gain.py's.

bench_gain.py   (12-18 04:02)
The trained adapters on the benchmark candidate v3 (hf_dataset_v3: 5 tasks x digits | letters x easy | hard, 150 items a group), black pictures, own
thinking, budget 8192: the unchanged model against the model with its adapter on the SAME items (digit groups: the digit adapter, letter groups: the
letter adapter). Per task and group: accuracy of the unchanged model -> with the adapter, and the change in points; per task the mean of its four groups;
the mean of the five tasks with a 95% interval (bootstrap over the items, paired, within each group). Right / wrong from the generated reply, read as in
logs/bench_read.py (same judge, same reading of a row closed at the budget). Also the mean thinking tokens per item.
Cells: unchanged model labels _v3e8k / _v3h8k (+ suffix: c = the re-run of the Mistral models with at most 45 pictures a batch, a = answers generated
again); adapter labels _b3e8k / _b3h8k (jobs/bench.sbatch). A group is used when both of its files hold 150 rows.
usage: python bench_gain.py <model folder> <digit adapter tag> <letter adapter tag> [suffix of the unchanged model's labels]"""
import glob, json, os, sys
import numpy as np
folder, TD, TL = sys.argv[1], sys.argv[2], sys.argv[3]; SUF = sys.argv[4] if len(sys.argv) > 4 else "a"
sys.argv = sys.argv[:1]; os.environ.setdefault("MODEL", "x"); src_ = open("free_read.py").read(); exec(src_[:src_.index("def load")].split('"""', 2)[2])
def fl(reply):
    if "[budget]" not in reply: return reply
    head, tail = reply.rsplit("[budget]", 1)
    return head + "[budget]\n\n" + next((l for l in tail.split("\n") if l.strip()), "")
def jr(r):
    b = r.get("boxed")
    return r["reply"].split("</think>")[0] + "</think>" + b if b is not None else fl(r["reply"])
TASKS = ["figure", "path", "compose", "trail", "tally"]; JK = {"figure": "figure", "path": "pathopen", "compose": "compose", "trail": "trail", "tally": "tally"}
V4 = os.environ.get("V4", "tally trail compose").split(); JK.update({t: "compose" for t in V4})          # a number
G = [("digits", "easy"), ("digits", "hard"), ("letters", "easy"), ("letters", "hard")]
def cells(root, labels):
    out = {}
    for lv, lb in labels:
        for f in glob.glob(f"{root}/embedded/*{lb}_s48.jsonl"):
            b = os.path.basename(f); t = b.split("_")[0] if b.split("_")[0] in TASKS else "figure"; st = "letters" if "letters" in b else "digits"
            if "_id9_basic" in b or "_let14_syn" in b: continue
            R = {r["id"]: r for r in map(json.loads, open(f))}
            if len(R) == 150: out[(t, st, lv)] = R
    return out
pick = lambda old, new: {**{k: v for k, v in old.items() if k[0] not in V4}, **{k: v for k, v in new.items() if k[0] in V4}}          # noqa: E731
base = pick(cells(f"results/{folder}", (("easy", "_v3e8k" + SUF), ("hard", "_v3h8k" + SUF))), cells(f"results/{folder}", (("easy", "_v4e8k" + SUF), ("hard", "_v4h8k" + SUF))))
base = {**{k: v for k, v in base.items() if k[0] != "tally"}, **cells(f"results/{folder}", (("easy", "_v5e8k" + SUF), ("hard", "_v5h8k" + SUF)))}          # tally: the two-part cells only
e_ = open("embedded.py").read(); exec(e_[e_.index("# >>> tally_both"):e_.index("# <<< tally_both")])
ad = {}
for tag, st in ((TD, "digits"), (TL, "letters")):
    ad.update({k: v for k, v in pick(cells(f"results/{folder}__distil{tag}", (("easy", "_b3e8k" + SUF), ("hard", "_b3h8k" + SUF))), cells(f"results/{folder}__distil{tag}", (("easy", "_b4e8k" + SUF), ("hard", "_b4h8k" + SUF)))).items() if k[1] == st and k[0] != "tally"})
    ad.update({k: v for k, v in cells(f"results/{folder}__distil{tag}", (("easy", "_b5e8k" + SUF), ("hard", "_b5h8k" + SUF))).items() if k[1] == st and k[0] == "tally"})
import re
SHAPES = {"square": "square", "triangle": "triangle", "diamond": "diamond", "rhombus": "diamond", "cross": "cross", "plus": "cross", "circle": "circle", "rectangle": "rectangle"}
WORDS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10", "once": "1", "twice": "2", "never": "0"}
def last_(task, text):          # logs/devL_read.py last_(): the last answer named
    t = re.sub(r"[*_`$]", "", text)
    if task == "figure":
        m = re.findall(r"\b(" + "|".join(SHAPES) + r")(?:s|es)?\b", t.lower()); return SHAPES[m[-1]] if m else None
    if task == "path":
        m = re.findall(r"(?<![A-Za-z0-9'])([ABC])(?![A-Za-z0-9'])", t); return m[-1] if m else None
    m = re.findall(r"(?<![\d.,(])\b(\d+|" + "|".join(WORDS) + r")\b(?![\d)]|\.\d|,\d)", t.lower()); return (WORDS.get(m[-1], m[-1])) if m else None
STATE = {"rows": 0, "unended": 0, "none": 0}
def ok(t, r):
    STATE["rows"] += 1
    if r.get("answer_ended") is False:
        STATE["unended"] += 1; return 0.0
    part = r["reply"].split("</think>")[-1].replace("[budget]", " "); box = r.get("boxed")
    if t == "tally":
        x = (tally_both(box, str(r["target"]).isalpha()) if box else None) or tally_both(part, str(r["target"]).isalpha())          # noqa: F821
    else:
        x = last_(t, box) if box else None
        x = x if x is not None else last_(t, part)
    STATE["none"] += x is None
    return float(x == str(r["figure"]))
tok = lambda r: r.get("thinking_tokens") if r.get("thinking_tokens") is not None else r.get("new_tokens") or 0          # noqa: E731
print(f"{folder}: unchanged -> with the adapter (digits {TD}, letters {TL}); final benchmark, answers generated again to their end (labels + " + SUF + "), black pictures, accuracy in %, change in points")
print(f"  {'':8s}" + "".join(f"{s + ' ' + l:>24s}" for s, l in G) + f"{'task mean':>24s}")
rng = np.random.default_rng(0); rt = np.random.default_rng(1); per_task, diffs, n_groups, tk = {}, {}, 0, [[], []]
for t in TASKS:
    line, a0, a1 = f"  {t:8s}", [], []
    for st, lv in G:
        B, A = base.get((t, st, lv)), ad.get((t, st, lv))
        if B and A:
            for j in range(150): assert str(B[j]["figure"]) == str(A[j]["figure"]) and str(B[j]["target"]) == str(A[j]["target"]), (t, st, lv, j)
            x0 = np.array([ok(t, B[j]) for j in range(150)]); x1 = np.array([ok(t, A[j]) for j in range(150)])
            line += f"  {100 * x0.mean():5.1f} -> {100 * x1.mean():5.1f} ({100 * (x1 - x0).mean():+5.1f})"; a0.append(100 * x0.mean()); a1.append(100 * x1.mean())
            diffs[(t, st, lv)] = x1 - x0; n_groups += 1
            tk[0] += [tok(B[j]) for j in range(150)]; tk[1] += [tok(A[j]) for j in range(150)]
        else:
            line += f"{(('%5.1f' % (100 * np.mean([ok(t, r) for r in B.values()]))) if B else '    -') + ' ->     -':>24s}"
    if len(a0) == 4:          # (12-21) + the task's 95% interval: paired bootstrap over the items within each of its four groups (its own generator, so the interval of the five-task mean is unchanged)
        per_task[t] = (np.mean(a0), np.mean(a1)); bt = [np.mean([100 * diffs[(t, st, lv)][rt.integers(0, 150, 150)].mean() for st, lv in G]) for _ in range(3000)]
        line += f"  {np.mean(a0):5.1f} -> {np.mean(a1):5.1f} ({np.mean(a1) - np.mean(a0):+5.1f} [{np.percentile(bt, 2.5):+.1f}, {np.percentile(bt, 97.5):+.1f}])"
    print(line)
print(f"  groups with both cells: {n_groups} of 20")
if len(per_task) == 5:
    m0, m1 = np.mean([v[0] for v in per_task.values()]), np.mean([v[1] for v in per_task.values()])
    bs = [np.mean([100 * d[rng.integers(0, 150, 150)].mean() for d in diffs.values()]) for _ in range(3000)]
    print(f"  mean of the five tasks: {m0:.1f} -> {m1:.1f} ({m1 - m0:+.1f} [{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}])")
    for st in ("digits", "letters"):
        d0 = [k for k in diffs if k[1] == st]
        bs = [np.mean([100 * diffs[k][rng.integers(0, 150, 150)].mean() for k in d0]) for _ in range(3000)]
        print(f"    {st}: change {np.mean([100 * diffs[k].mean() for k in d0]):+.1f} [{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}]")
if tk[0]: print(f"  thinking tokens per item (groups with both cells): {np.mean(tk[0]):.0f} -> {np.mean(tk[1]):.0f} ({100 * (np.mean(tk[1]) / np.mean(tk[0]) - 1):+.0f}%)")
print(f"  rows read {STATE['rows']}: answer not ended within its cap {STATE['unended']} (counted wrong), ended without a readable answer {STATE['none']}")
