# The benchmark: files, format and how the pictures are drawn

The benchmark is written by the code, without a model: `bash jobs/export_benchmark.sh` gives the test split,
5 tasks x digits | letters x easy | hard = 20 groups of 150 items (3,000 items, three pictures each).

```
benchmark/<digits|letters>/<easy|hard>/<task>/test/items.jsonl
benchmark/<digits|letters>/<easy|hard>/<task>/test/images/<version>/s48/<item>.png
```

Picture versions: `plain` (every symbol black: **the test picture**), `cue_<mapping>` (the same picture with every symbol in its
associated colour: a reference), `alone` (only the targets, black; `compose` and `trail`: with the symbols the question asks about,
`path` and `tally`: with the marks).

`examples/` holds one item per task and symbol set from the dev seed (generator seed 1; the test split uses seeds 0 and 2), with
its black picture, its coloured picture and its question and answer (`examples/items.json`). No test item is in this repository.

Files in this folder that the code reads:

| file | what it is |
|---|---|
| `ink_s48.json` | the ink of every symbol: dark pixels of its black 48-pixel tile |
| `ink_pairs_v3.json` | the benchmark's `--ink_table`: the same numbers with 4 and I set to 1, which leaves them out of every pair |
| `ink_pairs_v3_trail_letters.json` | the `--ink_table` of the letter version of `trail`: the capital letters are set to 1 as well (way points b, d, p, q; background n or u) |
| `pair_names.json` | colour names for the `pair_<rrggbb>_<rrggbb>` reference colourings |

## The 20 groups

| | easy | hard |
|---|---|---|
| kinds of background symbols | one | two (`--kinds 3`) |
| generator seed | 0 | 2 |

Two kinds of symbols stand in one picture only if the one with less ink has at least 60% of the other's ink (`--min_ink 0.6`): no
pair that is told apart at a glance, such as 1 and 8. Every ordered (target, background) pair comes equally often to within one item,
and the answers come in equal shares (`--even_pairs`).

| set | pairs (both orders) |
|---|---|
| digits | 2/3 2/5 2/6 2/8 2/9 3/5 3/6 3/8 3/9 5/6 5/8 5/9 6/8 6/9 8/9, and 1/7 in pictures of two kinds |
| letters | b/d p/q b/p d/q n/u M/W E/F O/Q P/R D/O |

`trail`: the way points are 2, 5, 6, 9 among 3s or 8s (digits) and b, d, p, q among "n"s or "u"s (letters).

The exact options of every task are in `jobs/bench_flags.sh`; the wording of the questions is in the main `README.md`.

## The shapes of `figure`

`--figures square triangle diamond cross circle rectangle --figure_variants rectangle=r31 diamond=dfill13 --figures_name 6h`.
Square, rectangle, triangle and diamond are the four shapes of the published embedded-figures test (Ramachandran & Hubbard 2001;
Ward et al. 2010); cross and circle are added. The targets lie on the points of the shape; one step between neighbouring points
of the square is 2.2 symbol sizes (`--step`).

| shape | targets |
|---|---|
| square | 8: the outline of a 3 x 3 arrangement |
| triangle | 6: apex at the top, three along the base |
| diamond | 13: filled, the points of a square grid (0.75 step) with \|column\| + \|row\| <= 2; 3 steps wide and high (`dfill13`) |
| cross | 9 |
| circle | 10, radius 1.25 steps |
| rectangle | 8: 3 steps wide and 1 high, four along each long side (`r31`) |

The rectangle and the diamond were redrawn on 2026-12-09. With the first drawings (rectangle 3 x 1.5 with a point on each short
side; diamond outline of 8 points) three of four models did not name them even when only the targets were shown (mean accuracy
7.1% and 4.3%). Six rectangle and five diamond drawings were tried (`embedded.py`, `VARIANTS`). Rule, set before the runs: per
shape the drawing with the highest accuracy when only the targets are shown, mean of Qwen3.6-27B, Ministral-3-14B,
Phi-4-reasoning-vision-15B and Gemma 4 31B (33 dev items per shape). Chosen: `r31` (34.1%) and `dfill13` (31.8%).


## How a picture is drawn

| setting | in use | also tried on the figure task |
|---|---|---|
| page | 512 x 512, white | |
| symbol size (`--symbols`) | 48 pixels | 36, 64 |
| symbols in a scattered picture (`--n_symbols`) | 48 in all; with 6 to 13 targets about 32 to 42 background symbols find room | exactly 10, 20, 30 background symbols (`--n_background`) |
| least distance between symbols (`--apart`) | 1.25 symbol sizes | |
| stroke edges (`SYN_SMOOTH`) | 4: drawn four times larger and brought down (soft edges) | 1 (hard pixel edges), 2 |
| digits (`--font`) | `seg`: block digits of seven strokes | `sans` (DejaVu Sans Bold) |
| letters | DejaVu Sans Bold | |
| colours of the drawn reference (`--schemes`) | the mapping: `id9_basic` (digits), `let14_syn` (letters) | `pair_<rrggbb>_<rrggbb>`: every target in the first colour, every background symbol in the second |

The names of the result files hold the task, the set, the shape set, the scheme and `--label`. A run with another symbol count,
font or `SYN_SMOOTH` needs a `--figures_name` or `--label` of its own.

In the scattered pictures of the benchmark every target's tile lies on the page and no two tiles overlap (`--whole_symbols`).
The grid tasks use a 7 x 7 grid; `compose`, `trail` and `tally` have one empty cell on every side and a mark at both ends of every
row (digit pictures: A to G; letter pictures: 1 to 7).

## Letters (`embedded.py --set letters`)

Pairs of similar letters in place of digit pairs: the same strokes in another arrangement (b/d, p/q, b/p, d/q, n/u, M/W) and one
stroke more (E/F, O/Q, P/R, D/O). C/G is left out because C is an exit letter of the path task. The letters are drawn in
DejaVu Sans Bold at the font size at which the "8" is as high as the block digits (0.76 of the 48-pixel tile). In the question a
letter stands in quotation marks: `Most of them are "d"s and some are "b"s. What shape do the "b"s form?`

The coloured reference colours every letter by the mapping `let14_syn` (`looks.py`; the table is in the main `README.md`): each of
the 14 letters has one colour, whichever role it plays in the item.

## Fields of `items.jsonl`

`id`, `item`, `task`, `split`, `symbol_size`, `image` (with `{variant}` for the version), `question` (including the answer-only
sentence), `options`, `answer`, `answer_meaning`, `target`, `distractor`, `background`, `pair_kind`, `layout`, `n_symbols`, `symbols` = `[symbol, x, y]` of every
symbol (the pixel at which its tile is pasted), `generator_seed`; grid tasks: `grid`, `marks` (the marks with their places),
`target_cells`; `compose` and `trail`: `placed` = `[symbol, row, column]` of every symbol that stands in a single cell (compose: the
counted kind; trail: the way points), `asks` (compose: `inside` or `outside`; trail: `moves`; tally: `both`); `compose` also `box` (top-left cell
of the square), `counted`, `inside_cells`; `tally`: `row_counts` (targets per row); `path`: `start_row`, `exit_rows`, `path_cells`,
`dead_end_cells`. The answer of `tally` is `<row mark>,<count>`.

`hf_pack_v5.py [src] [dst]` packs an exported test split into one parquet table per task (600 rows: the four groups), with the three
pictures of an item as the columns `image`, `image_coloured` and `image_targets_only`.
