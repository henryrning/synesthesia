"""hf_pack_v5.py [src] [dst] [task ...]   (12-21): logs/hf_pack.py for the FINAL benchmark
(src hf_dataset_v5, jobs/export_benchmark.sh). What differs from hf_pack.py:
    tally    answer "<row mark>,<count>" (the row with the most targets and its number of targets); new columns answer_row, answer_count; options = the row marks
    compose  new column asks (inside | outside): the answer is the number of counted symbols inside the square or outside it; new column outside_cells;
             options = the numbers the asked form can have (inside 2-7, outside 3-8)
    trail    answer = the number of moves of the route; options = the numbers of moves that occur in the table (free response)
Original text:
hf_pack.py [src] [dst] [task ...]   (12-13 17:40; levels 18:00)
Packs the exported test split (src, default hf_dataset: <digits|letters>/<easy|hard>/<task>/test/items.jsonl + images/<version>/s48/) into the
tables that go to Hugging Face (dst, default hf_release): one configuration per task, one split (test), one row per item.
    <dst>/<task>/test-00000-of-00001.parquet        figure | path | tally | compose | trail: 600 rows each (digits easy, digits hard, letters easy, letters hard, 150 each);
                                                    trail: way points 1, 2, 3, 4 (digits) or b, d, p, q (letters)
Columns of every task:
    id                  <task>_<symbol_set>_<level>_test_<number>
    task, symbol_set    figure | path | tally | compose | trail;  digits | letters
    level               easy = one background kind in the picture; hard = two background kinds
    image               the test picture: every symbol black (PNG, 512 x 512)
    image_coloured      reference: every symbol drawn in its colour (digits: id9_basic, letters: let14_syn)
    image_targets_only  reference: only the targets, black (path and tally keep the letters beside the grid)
    question            the full question as given to a model, with the answer-only sentence
    options, answer     the answers a reply can name; the right one
    target              the symbol the question asks about (not on trail: there the way points are asked about)
    backgrounds         the other kinds of symbols in the picture: one (easy) or two (hard); the first is the one balanced against the target
    symbols             every symbol: {symbol, x, y}, x / y = the pixel at which its 48-pixel tile is pasted
path and tally also:    grid (7), marks = the letters beside the grid {text, x, y}
path:                   start_row, exit_rows {A, B, C} (rows from 0, top to bottom), path_cells and dead_end_cells [[row, column]]
tally:                  row_counts (targets per row, top to bottom), target_cells [[row, column]]
compose:                grid (9; 7 with row marks), marks (empty, or the row marks), counted (the symbol that is counted), square_cells (the targets: the outline of the square), counted_cells (every counted symbol),
                        inside_cells (the counted symbols inside the square), all [[row, column]]
trail:                  grid (9; 7 with row marks), marks (empty, or the row marks), way_points [{symbol, row, column}] in the order of the route
After writing, every table is read back: rows, columns, and the picture bytes against the files.
usage (needs datasets): python hf_pack_v5.py [src] [dst] [task ...]"""
import hashlib, json, os, sys
from datasets import Dataset, Features, Image, Value, load_dataset

SRC = sys.argv[1] if len(sys.argv) > 1 else "hf_dataset_v5"
DST = sys.argv[2] if len(sys.argv) > 2 else "hf_release_v5"
CUE = {"digits": "cue_id9_basic", "letters": "cue_let14_syn"}
LEVELS = {"easy": (1, 0), "hard": (2, 2)}          # background kinds, generator seed
N = 150
PICS = {"image": "plain", "image_coloured": None, "image_targets_only": "alone"}
XY = {"x": Value("float64"), "y": Value("float64")}
COMMON = {"id": Value("string"), "task": Value("string"), "symbol_set": Value("string"), "level": Value("string"),
          "image": Image(), "image_coloured": Image(), "image_targets_only": Image(),
          "question": Value("string"), "options": [Value("string")], "answer": Value("string"), "target": Value("string"), "backgrounds": [Value("string")],
          "symbols": [{"symbol": Value("string"), **XY}]}
GRID = {"grid": Value("int32"), "marks": [{"text": Value("string"), **XY}]}
EXTRA = {"figure": {},
         "path": {**GRID, "start_row": Value("int32"), "exit_rows": {k: Value("int32") for k in "ABC"}, "path_cells": [[Value("int32")]], "dead_end_cells": [[Value("int32")]]},
         "tally": {**GRID, "answer_row": Value("string"), "answer_count": Value("int32"), "row_counts": [Value("int32")], "target_cells": [[Value("int32")]]},
         "compose": {**GRID, "asks": Value("string"), "counted": Value("string"), "square_cells": [[Value("int32")]], "counted_cells": [[Value("int32")]], "inside_cells": [[Value("int32")]],
                     "outside_cells": [[Value("int32")]]},
         "trail": {**GRID, "way_points": [{"symbol": Value("string"), "row": Value("int32"), "column": Value("int32")}]}}

for task in (sys.argv[3:] or ("figure", "path", "tally", "compose", "trail")):
    rows = []
    feats = Features({**{k: v for k, v in COMMON.items() if not (task == "trail" and k == "target")}, **EXTRA[task]})
    for symbol_set in ("digits", "letters"):
        for level, (n_back, seed) in LEVELS.items():
            root = os.path.join(SRC, symbol_set, level, task, "test")
            its = [json.loads(l) for l in open(os.path.join(root, "items.jsonl"))]
            assert len(its) == N, (root, len(its))
            for k, it in enumerate(its):
                assert it["item"] == f"{task}_test_{k:04d}" and it["split"] == "test" and it["generator_seed"] == seed
                rid = f"{task}_{symbol_set}_{level}_test_{k:04d}"
                backs = [str(it["distractor"])] + [str(x) for x in it.get("extra", [])]
                own = [str(x[0]) for x in it.get("placed", [])]          # compose: the counted symbols; trail: the way points
                assert len(backs) == n_back and {str(s) for s, _, _ in it["symbols"]} == {str(it["target"]), *backs, *own}
                row = {"id": rid, "task": task, "symbol_set": symbol_set, "level": level}
                for col, version in PICS.items():
                    p = os.path.join(root, it["image"].replace("{variant}", version or CUE[symbol_set]))
                    row[col] = {"bytes": open(p, "rb").read(), "path": rid + col[5:] + ".png"}
                row.update(question=it["question"], options=[str(o) for o in it["options"]], answer=str(it["answer"]), target=str(it["target"]), backgrounds=backs,
                           symbols=[{"symbol": str(s), "x": float(x), "y": float(y)} for s, x, y in it["symbols"]])
                # (12-14) compose and trail carry marks too when they are drawn with tally's row marks (embedded.py --frame rows); without them an empty list
                row.update(grid=it["grid"], marks=[{"text": str(t), "x": float(x), "y": float(y)} for t, x, y in it.get("marks", [])]) if task != "figure" else None
                assert task not in ("path", "tally") or row["marks"]
                if task == "path":
                    row.update(start_row=it["start_row"], exit_rows=it["exit_rows"], path_cells=[list(c) for c in it["path_cells"]], dead_end_cells=[list(c) for c in it["dead_end_cells"]])
                if task == "tally":
                    a_row, a_count = row["answer"].split(",")
                    assert it["asks"] == "both" and it["row_counts"][a_row] == int(a_count) == max(it["row_counts"].values()) and list(it["row_counts"].values()).count(int(a_count)) == 1
                    row.update(answer_row=a_row, answer_count=int(a_count), row_counts=[it["row_counts"][m] for m in it["options"]], target_cells=[list(c) for c in it["target_cells"]])
                if task == "compose":
                    cells_ = [[r, c] for _, r, c in it["placed"]]; ins_ = [list(c) for c in it["inside_cells"]]; out_ = [c for c in cells_ if c not in ins_]
                    assert set(own) == {str(it["counted"])} and all(c in cells_ for c in ins_) and it["asks"] in ("inside", "outside") and f" {it['asks']} it?" in it["question"]
                    assert int(it["answer"]) == (len(ins_) if it["asks"] == "inside" else len(out_)) and 2 <= len(ins_) <= 7 and 3 <= len(out_) <= 8
                    row.update(asks=it["asks"], counted=str(it["counted"]), square_cells=[list(c) for c in it["target_cells"]], counted_cells=cells_, inside_cells=ins_, outside_cells=out_,
                               options=[str(k) for k in (range(2, 8) if it["asks"] == "inside" else range(3, 9))])
                if task == "trail":
                    assert len(own) == len(set(own)) == 4 and (symbol_set == "digits" or own == list("bdpq")) and not it["target_cells"]          # (12-14) digits: any four way points, in the order of the route
                    pl_ = it["placed"]
                    assert it["asks"] == "moves" and int(it["answer"]) == sum(abs(pl_[k][1] - pl_[k + 1][1]) + abs(pl_[k][2] - pl_[k + 1][2]) for k in range(3))
                    row.update(way_points=[{"symbol": str(s), "row": r, "column": c} for s, r, c in it["placed"]]); del row["target"]
                assert task == "trail" or (row["answer"].split(",")[0] if task == "tally" else row["answer"]) in row["options"]
                assert all(b in row["question"] for b in [str(it["target"])] + backs + own)
                rows.append(row)
    if task == "trail":          # free response: the numbers of moves that occur, the same list in every row
        moves_ = [str(k) for k in sorted({int(r["answer"]) for r in rows})]
        for r in rows: r["options"] = moves_
    os.makedirs(os.path.join(DST, task), exist_ok=True)
    out = os.path.join(DST, task, "test-00000-of-00001.parquet")
    Dataset.from_list(rows, features=feats).to_parquet(out)
    back = load_dataset("parquet", data_files={"test": out}, split="test")          # read back: rows, columns, picture bytes
    assert len(back) == len(rows) == 4 * N and list(back.features) == list(feats) and len(set(back["id"])) == len(rows)
    raw = back.cast_column("image", Image(decode=False)).cast_column("image_coloured", Image(decode=False)).cast_column("image_targets_only", Image(decode=False))
    for k in sorted({j * N + d for j in range(len(rows) // N) for d in (0, N - 1)}):
        for col in PICS:
            assert hashlib.sha256(raw[k][col]["bytes"]).hexdigest() == hashlib.sha256(rows[k][col]["bytes"]).hexdigest()
        assert back[k]["image"].size == (512, 512)
    print(f"{task}: {len(back)} rows, {os.path.getsize(out) / 1e6:.1f} MB, columns {list(back.features)}")
    if task == "path":
        r = back[3 * N]; print("   example row:", {k: (v if k not in ("symbols", *PICS) else "<picture>" if k != "symbols" else f"{len(v)} symbols, first {v[0]}") for k, v in r.items()})
