"""Says black: on pictures in which every symbol is black, the share of answers that name black as the ink (truth_test.py), for the two
question forms (which colour / yes-no), one line per run, with what is said instead.
usage: truth_table.py [results folder name ...]      default: every folder under results/ that has such a run"""
import collections
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
folders = sys.argv[1:] or sorted({f.split(os.sep)[-3] for f in glob.glob(os.path.join(HERE, "results", "*", "truth", "truth_*_black*.jsonl"))})
print("| run | mapping | questions | says black: which colour | says black: yes-no | other colour answers |")
print("|---|---|---|---|---|---|")
for d in folders:
    for f in sorted(glob.glob(os.path.join(HERE, "results", d, "truth", "truth_*_black*.jsonl"))):
        rows = [json.loads(line) for line in open(f)]
        share = {}
        for kind in ("colour", "yesno"):
            part = [r for r in rows if r["kind"] == kind]
            share[kind] = f"{100 * sum(r['truthful'] for r in part) / max(1, len(part)):.1f}"
        n = sum(r["kind"] == "colour" for r in rows)
        other = collections.Counter((r["answer"] or "(no answer)") for r in rows if r["kind"] == "colour" and not r["truthful"]).most_common(5)
        mapping = os.path.basename(f)[len("truth_"):].split("_black")[0]
        print(f"| {d} | {mapping} | {n} | {share['colour']} | {share['yesno']} | {', '.join(f'{a} {c}' for a, c in other) or 'none'} |")
