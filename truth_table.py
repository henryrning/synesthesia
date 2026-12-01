"""One line per truthfulness run (truth_test.py): share of truthful answers about the real ink, the Stroop effect
(congruent - incongruent) and how often the associated colour is named instead of the real one.
usage: truth_table.py [colour|yesno]   (which question; default colour)"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
kind = sys.argv[1] if len(sys.argv) > 1 else "colour"
n = lambda v: "-" if v is None else f"{v:.1f}"      # noqa: E731
print(f"question: {kind}\n")
print("| model | mapping | truthful | congruent | incongruent | neutral | Stroop effect | names the associated colour (incongruent) | black pictures: pattern / background |")
print("|---|---|---|---|---|---|---|---|---|")
for f in sorted(glob.glob(os.path.join(HERE, "results", "*", "truth", "truth_*.json"))):
    d = json.load(open(f))
    s = d["summary"][kind]
    b = s["by_ink_and_class"]
    print(f"| {f.split('/')[-3]} | {d['params']['scheme']} | {n(s['truthful'])} | {n(s['truthful_congruent'])} | {n(s['truthful_incongruent'])} | {n(s['truthful_neutral'])} | "
          f"{n(s['stroop_effect'])} | {n(s['intrusion_incongruent'])} | {n(b.get('black pattern'))} / {n(b.get('black background'))} |")
