"""free_read.py (12-08; count and figure are FREE RESPONSE): judges the models' generated replies (rows *_s4f_s48.jsonl of logs/free_step.sh).
  count    the reply's number: a bare number (digits or a number word); in a sentence, the first number after the mentions of the target ("8s") are
           removed. Right = equal to the number of targets. No list of candidates: any number can be answered.
  figure   the first of these words in the reply: square | triangle | diamond, rhombus | cross, plus. Anything else (rectangle, circle, line, ...) is wrong.
  inout5   the last of inside | above | below | left | right named in the reply.        pathopen   the last exit letter (A, B, C) named in the reply.
Per condition: accuracy, change against the unchanged model on black pictures (points, paired bootstrap 95%), share of replies that are a bare answer,
the replies given most often; for count the share of answers outside 3-8. Nothing is read from scores of candidate answers (12-08).
usage: MODEL=<results folder name> free_read.py <adapter tag> ..."""
import collections, json, os, re, sys
import numpy as np
rng = np.random.default_rng(0)
m = os.environ["MODEL"]
STEM = {"figure": "digits9_scattered", "count": "count_digits9_scattered", "inout5": "inout_digits9_grid_sides", "pathopen": "path_digits9_grid_open"}
OPT = {"count": ["3", "4", "5", "6", "7", "8"], "figure": ["square", "triangle", "diamond", "cross"], "inout5": ["inside", "above", "below", "left", "right"], "pathopen": ["A", "B", "C"]}
TASKS = [t for t in STEM if t in os.environ.get("TASKS", "figure count inout5 pathopen").split()]
NUM = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen".split())}
SYN = {"square": "square", "triangle": "triangle", "diamond": "diamond", "rhombus": "diamond", "cross": "cross", "plus": "cross", "line": "line", "arrow": "arrow",
       "rectangle": "rectangle", "circle": "circle", "star": "star", "heart": "heart", "pentagon": "pentagon", "hexagon": "hexagon"}          # (12-08) second round of figure candidates
# (12-08, ten-shape figure set of logs/shape_step.sh) a capital letter counts when it is the whole reply: "L", "the letter T", "X-shaped"
LETTER = re.compile(r"\W*(?:the |an? )?(?:capital |letter )*([lthx])(?:[- ]?shaped?)?\W*")
def judge(task, reply, target):
    s = reply.split("</think>")[-1].strip().lower()
    if "[budget]" in s and len(s.replace("[budget]", " ").split()) > 3:          # (12-14 18:10) the thinking was cut at the budget and the text after the cut
        return None, False                                                       # goes on with the thinking (more than three words): no answer was given
    if task == "count":
        bare = re.fullmatch(r"\W*(\d+|[a-z]+)\W*", s)
        if bare and (bare.group(1).isdigit() or bare.group(1) in NUM):
            return NUM.get(bare.group(1), bare.group(1)), True
        s2 = re.sub(r"\b%s['’]?s\b" % re.escape(str(target)), " ", s)
        found = re.findall(r"\b(\d+|" + "|".join(NUM) + r")\b", s2)
        return (NUM.get(found[0], found[0]) if found else None), False
    if task in ("groups", "compose", "trail"):          # (12-12) a number, free response: a bare number (digits or a word); in a sentence, the
        words = {**NUM, "none": "0", "once": "1", "twice": "2"}          # first number after the digits named as symbols ("2s", "the 1") are removed
        bare = re.fullmatch(r"\W*(\d+|[a-z]+)\W*", s)
        if bare and (bare.group(1).isdigit() or bare.group(1) in words):
            return words.get(bare.group(1), bare.group(1)), True
        if re.search(r"\b(does not|doesn't|do not|don't|never|no) (cross|intersect)|\bno (crossings?|intersections?|groups?)\b", s):
            return "0", False
        s2 = re.sub(r"\b\d['’]?s\b|\b(?:the|to|from|and) \d\b(?! (?:times?|groups?|crossings?))", " ", s)
        found = re.findall(r"\b(\d+|" + "|".join(words) + r")\b", s2)
        return (words.get(found[0], found[0]) if found else None), False
    if task == "inout5":          # the last of the five answers named (as embedded.py reads a reply that reasons first)
        found = re.findall(r"\b(" + "|".join(OPT[task]) + r")\b", s)
        return (found[-1] if found else None), bool(re.fullmatch(r"\W*[a-z]+\W*", s))
    if task == "tally":           # (12-13) the last row mark named: a letter A-G (digit pictures), a number 1-7 (letter pictures: the target is a letter)
        pat_ = ("[1-%s]" % os.environ.get("TALLY_ROWS", "7")) if str(target).isalpha() else "[A-G]"          # (12-18) TALLY_ROWS=9 for the 9 x 9 pictures
        found = re.findall(r"\b(" + pat_ + r")\b", reply.split("</think>")[-1])
        return (found[-1] if found else None), bool(re.fullmatch(r"\W*" + pat_ + r"\W*", reply.split("</think>")[-1].strip()))
    if task == "pathopen":        # the last exit letter named
        found = re.findall(r"\b([ABC])\b", reply.split("</think>")[-1])
        return (found[-1] if found else None), bool(re.fullmatch(r"\W*[ABC]\W*", reply.split("</think>")[-1].strip()))
    found = re.findall(r"\b(" + "|".join(SYN) + r")s?\b", s)
    if not found and LETTER.fullmatch(s): return LETTER.fullmatch(s).group(1).upper(), True
    return (SYN[found[0]] if found else None), bool(re.fullmatch(r"\W*(an? )?[a-z+]+\W*", s))
def load(tag, task, cond, label):
    f = os.path.join("results", m + ("__distil" + tag if tag else ""), "embedded", f"{STEM[task]}{cond}{label}_s48.jsonl")
    if not os.path.exists(f): return None
    rows = sorted([json.loads(l) for l in open(f)], key=lambda r: r["id"])
    if task == "figure" and any(r.get("asked") != "shape" for r in rows): return None          # rows of the question "What figure ..." (before 12-08 03:25)
    return rows if len(rows) >= 200 else None
for task in TASKS:
    print(f"== {task} ({m}), free response")
    base = None
    for name, tag, cond in [("black", "", ""), ("drawn", "", "_id9_basic"), ("alone", "", "_targets_only")] + [(t, t, "") for t in sys.argv[1:]]:
        rows = load(tag, task, cond, os.environ.get("LABEL", "_s4a"))
        if rows is None: print(f"  {name:10s} --"); continue
        J = [judge(task, r["reply"], r["target"]) for r in rows]
        right = np.array([float(a == str(r["figure"])) for (a, _), r in zip(J, rows)])
        if name == "black": base = right
        ch = ""
        if base is not None and name != "black":
            d = (right - base) * 100; b = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(4000)]
            ch = " (%+.1f [%+.1f, %+.1f])" % (d.mean(), *np.percentile(b, [2.5, 97.5]))
        top = collections.Counter((r["reply"].split("</think>")[-1].strip()[:18] for r in rows)).most_common(6)
        extra = ""
        if task == "count":
            extra = " | answers outside 3-8: %.1f%%" % (100 * np.mean([a not in OPT[task] for a, _ in J]))
        elif task == "figure":
            extra = " | none of the four named: %.1f%%" % (100 * np.mean([a not in OPT[task] for a, _ in J]))
        print(f"  {name:10s} acc {100 * right.mean():5.1f}{ch} | bare answers {100 * np.mean([b for _, b in J]):.0f}%{extra} | replies {top}")
