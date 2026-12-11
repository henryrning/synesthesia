# The four tasks: examples and format

Examples of the current tasks: **one item per answer** of every task, with digits and with letters, in three picture versions.
The full sets (200 items per task with digits, 264 with letters) are written by the commands at the end; they are not stored here.

Format of the pictures: 512 x 512 white page, symbols of 48 pixels, soft-edged strokes (every symbol is drawn four times larger and
brought down by resampling, `SYN_SMOOTH=4`). Training and test pictures are drawn by the same function (`scene_lib.py`).
The items are those of `dev` (generator seed 1), the split on which every setting was chosen and every number so far was measured.

```
examples_digits.png, examples_letters.png           one item per task: black (the test picture) | colours drawn | targets alone
examples_shapes.png                                 the six shapes of the figure task
tasks/digits/<task>/items.jsonl                     figure 6 items, count 6, inout 5, path 3 (one per answer)
tasks/digits/<task>/images/<version>/s48/           plain | cue_id9_basic | alone
tasks/letters/<task>/items.jsonl                    the same with letters
tasks/letters/<task>/images/<version>/s48/          plain | cue_let14_syn | alone
```

![digits](examples_digits.png)

![letters](examples_letters.png)

![shapes](examples_shapes.png)

## Tasks and wording

The question of an item is stored in full in `items.jsonl` (`question`). With digits 2 (target) among 5s:

| task | picture | question | answers |
|---|---|---|---|
| `figure` | 48 symbols scattered; the targets lie on the points of a shape | The image shows many small symbols. Most of them are 5s and some are 2s. What shape do the 2s form? Answer with one word. | free response: square, rectangle, triangle, diamond, cross, circle |
| `count` | 48 symbols scattered; 3 to 8 targets | The image shows many small symbols. Most of them are 5s and a few are 2s. How many 2s are there? Answer with a number. | free response: any number |
| `inout` (five answers) | 9 x 9 grid; the targets form the outline of a 5 x 5 square, one more target stands alone | The image shows a grid of small symbols. Most of them are 5s and some are 2s. The 2s form the outline of a square, and there is one more 2 that is not part of the outline. Where is this single 2: inside the square, above it, below it, to the left of it or to the right of it? Answer with one of: inside, above, below, left, right. | inside, above, below, left, right (chance 20%) |
| `path` (no dead ends) | 7 x 7 grid; S on the left, exits A, B, C on the right; only the path is made of targets | The image shows a grid of small symbols, 2s and 5s. The letter S on the left marks the start, and the letters A, B and C on the right mark three exits. Start at S and step only along 2s, moving left, right, up or down (never diagonally). Which exit do you reach? Answer with one letter only: A, B or C. | A, B, C (chance 33.3%) |

Every question ends with " Reply with the answer only, without any explanation." (`--answer_only`). The model generates at
most 24 new tokens, greedily. Right or wrong is read from that reply by `free_read.py`; no score of a candidate answer is used.

- `figure`: six shapes in equal shares. Only the shape's own word counts. Accepted synonyms: rhombus (diamond), plus (cross).
  Circle for a diamond is wrong.
- `count`: the number in the reply (digits or a number word).
- `inout`: the single target stands in the middle of the square, or outside it beside one of the three middle places of a side;
  one free cell lies between it and the outline in every case. Answers in equal shares.
- `path`: the path is one cell wide, runs to the right with up to two vertical pieces and has at least one bend. The other two
  exits have no targets next to them.

Picture versions: `plain` (every symbol black: **the test picture**), `cue_*` (colours drawn: the upper reference), `alone` (only
the targets, black).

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

## Letters (`embedded.py --set letters`)

Pairs of similar letters in place of digit pairs, both orders of each pair, the 22 ordered pairs in turn (four items each round,
12 items per ordered pair and task):

| kind | pairs |
|---|---|
| the same strokes in another arrangement | b/d, p/q, b/p, d/q, n/u, M/W |
| one stroke more | E/F, O/Q, P/R, I/T, D/O |

C/G is left out because C is an exit letter of the path task. The letters are drawn in DejaVu Sans Bold at the font size at which
the "8" is as high as the block digits (0.76 of the 48-pixel tile). In the question a letter stands in quotation marks:
`Most of them are "d"s and some are "b"s. What shape do the "b"s form?`

The drawn reference colours every letter by the mapping `let14_syn` (`looks.py`; the table is in the main `README.md`): each of the
14 letters has one colour, whichever role it plays in the item.

## Fields of `items.jsonl`

`id`, `item`, `task`, `split`, `set` (`digits9` or `letters`), `symbol_size`, `image` (with `{variant}` for the version), `question`
(including the answer-only sentence), `options`, `answer`, `target`, `distractor`, `pair_kind` (digits: the classes of the target and the
background digit; `letters` for letter items), `layout`, `n_symbols`, `symbols` = `[symbol, x, y]` of every symbol (the pixel at which
its tile is pasted), `generator_seed`; path: `grid`, `marks` (S, A, B, C with their places), `start_row`, `exit_rows`, `path_cells`,
`dead_end_cells`; inout: `grid`, `single_target_cell` (`[row, column]`), `square_at` (top-left cell of the square).

## Commands

The full dev sets (seed 0 instead of 1 gives the test split, which has not been run on any model yet):

```bash
export SYN_SMOOTH=4 OUT=export/digits
for v in "" "--schemes id9_basic" "--targets_only"; do
  python embedded.py --model export --open --figures square triangle diamond cross circle rectangle \
                     --figure_variants rectangle=r31 diamond=dfill13 --figures_name 6h \
                                                                          --n_items 200 --seed 1 --split dev --symbols 48 --answer_only $v
  python embedded.py --model export --task count                          --n_items 200 --seed 1 --split dev --symbols 48 --answer_only $v
  python embedded.py --model export --task inout --grid 9 --inout_sides   --n_items 200 --seed 1 --split dev --symbols 48 --answer_only $v
  python embedded.py --model export --task path --grid 7 --no_dead_ends   --n_items 200 --seed 1 --split dev --symbols 48 --answer_only $v
done
```

Letters: `--set letters --n_items 264`, and `--schemes let14_syn` for the drawn version.
Running a model on them and judging its replies: `jobs/tasks.sbatch`, `free_read.py`.
