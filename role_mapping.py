"""The colour mapping read off the benchmark: which digits are mostly the pattern, which mostly the background.

For every digit: in how many items is it the target (pattern), in how many the background digit, over all tasks of a split.
A digit that is the target in more than half of its items is a pattern digit and gets a dark colour (dark blue, dark red,
dark green, purple, ...); the others are background digits and get a pale colour (pale yellow, pale grey, pale cyan, ...).
Colours are handed out in the order of looks.GREY_ORDER, so the result can be compared with looks.LOOKS["id9_role"].

usage: role_mapping.py [benchmark folder, default benchmark] [split, default dev]
"""
import collections
import glob
import json
import os
import sys

import looks

DARK = ["#000080", "#800000", "#004d00", "#4b0082", "#5c3a00", "#004d4d", "#333333", "#660033", "#1a1a66"]          # dark blue, dark red, dark green, purple, ...
PALE = ["#fff8d0", "#f5f5f5", "#e0f8f8", "#ffe8f0", "#e8f8e8", "#ffeedd", "#e0f0ff", "#f0e8ff", "#f8f6ea"]          # pale yellow, pale grey, pale cyan, pale pink, pale green, ...
root, split = (sys.argv[1] if len(sys.argv) > 1 else "benchmark"), (sys.argv[2] if len(sys.argv) > 2 else "dev")
target, background = collections.Counter(), collections.Counter()
for f in sorted(glob.glob(os.path.join(root, "*", split, "items.jsonl"))):
    seen = set()
    for r in map(json.loads, open(f)):
        if r["item"] not in seen:          # one count per item, not per symbol size
            seen.add(r["item"])
            target[r["target"]] += 1
            background[r["distractor"]] += 1
mapping, n_dark, n_pale = {}, 0, 0
print("digit | target in | background in | target share | role | colour")
for d in looks.GREY_ORDER:
    share = target[d] / (target[d] + background[d])
    if share > 0.5:
        mapping[d], n_dark = DARK[n_dark], n_dark + 1
    else:
        mapping[d], n_pale = PALE[n_pale], n_pale + 1
    print(f"{d} | {target[d]} | {background[d]} | {100 * share:.0f}% | {'pattern' if share > 0.5 else 'background'} | {mapping[d]}")
print("same as looks.LOOKS['id9_role']:", mapping == looks.LOOKS["id9_role"])
