"""general_table.py [<model folder> <adapter tag> ...]: MME and SEED-Bench, generated replies (general_bench.py): per model the unchanged model, its digits adapter, its letters adapter.
Change = paired difference against the unchanged model on the same items, bootstrap 95% (4000)."""
import json
import os
import sys
import numpy as np
# model folder under results/, then the tags of its adapters (digits, letters)
MODELS = [("Qwen3.6", "Qwen3.6-27B", ["T0.3", "_LT0.3"]), ("Phi-4", "Phi-4-reasoning-vision-15B", ["T3", "_LT3"]), ("Gemma 4", "gemma-4-31B-it", ["T0.3", "_LT1"])]
if len(sys.argv) > 1:          # general_table.py <model folder> <adapter tag> ...
    MODELS = [(sys.argv[1], sys.argv[1], sys.argv[2:])]
rng = np.random.RandomState(0)
def rows(m, tag, b):
    f = os.path.join("results", m + ("__distil" + tag if tag else ""), "general", b + ".jsonl")
    if not os.path.exists(f.replace(".jsonl", ".json")): return None
    R = [json.loads(l) for l in open(f)]
    key = "question_id" if "question_id" in R[0] else "key" if "key" in R[0] else "id"
    return {(r.get("key", r.get("id", r.get("question_id"))), r.get("question", "")[:60]): float(r["right"]) * 100 for r in R}
for b, name in (("mme", "MME (2374 yes/no questions)"), ("seed_n200_s0", "SEED-Bench (200 per picture dimension)")):
    print("=====", name)
    for label, m, tags in MODELS:
        B = rows(m, "", b)
        if B is None: print(f"  {label:9s} unchanged: not done"); continue
        line = f"  {label:9s} unchanged {np.mean(list(B.values())):5.1f} (n {len(B)})"
        for t in tags:
            A = rows(m, t, b)
            if A is None: line += f" | {t} not done"; continue
            ids = sorted(set(A) & set(B)); d = np.array([A[i] - B[i] for i in ids]); bs = [d[rng.randint(0, len(d), len(d))].mean() for _ in range(4000)]
            line += f" | {t} {np.mean([A[i] for i in ids]):5.1f} ({d.mean():+.1f} [{np.percentile(bs, 2.5):+.1f}, {np.percentile(bs, 97.5):+.1f}])"
        print(line)
