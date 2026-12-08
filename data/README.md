# Data in the current format

`benchmark/` holds the item files of the earlier format (hard pixel edges, grey and dark / pale colour mappings). This folder
holds the data of the format in use since 2026-12-02, **with the pictures**:

- 512 x 512 page, white; block digits of 36 or 48 pixels
- **soft-edged strokes**: every digit is drawn four times larger and brought down by resampling (`SYN_SMOOTH=4`,
  `scene_lib.Scenes.digit`). Training and test pictures are drawn by this one function.
- mapping **`id9_basic`** (`looks.py`): every digit has one clearly visible colour with its own basic colour name

| digit | 3 | 7 | 1 | 9 | 5 | 2 | 8 | 4 | 6 |
|---|---|---|---|---|---|---|---|---|---|
| class | pattern | pattern | pattern | pattern | background | background | background | background | background |
| colour | blue | green | purple | pink | red | brown | orange | yellow | grey |
| value | `#0050e0` | `#008a00` | `#8000a0` | `#e6007e` | `#d60000` | `#8b4513` | `#d95f02` | `#b89b00` | `#767676` |

```
data/tasks/<task>/<split>/items.jsonl                               the test items
data/tasks/<task>/<split>/images/<version>/s<size>/<item>.png       their pictures
data/train/pairs.jsonl, keep.jsonl, ink_questions.jsonl             every picture of a training run, described
data/train/images/                                                  the pictures of the first 100 steps
data/tasks_free/                                                    the form in use since 2026-12-08: examples (tasks_free/README.md)
data/make_train.py                                                  writes data/train/
```

The four tasks in the form in use since 2026-12-08 (free response, five-answer inside / outside, path without dead ends), with
digits and with letters, are shown by examples in `tasks_free/` (`tasks_free/README.md`).

## Test data: `tasks/`

Five tasks, two splits, **200 items per task and split**, every item at both digit sizes (400 rows per `items.jsonl`,
1200 pictures per task and split). `dev` (generator seed 1) is the split on which every setting was chosen and every
number so far was measured; `test` (seed 0) is for reporting and has not been run yet.

| task | picture | question | answers | chance |
|---|---|---|---|---|
| `figure` | about 45 digits scattered; the targets lie on the points of a figure | which figure | square, triangle, diamond, cross | 25% |
| `count` | about 45 digits scattered; 3 to 8 targets | how many | 3, 4, 5, 6, 7, 8 | 16.7% |
| `gap` | 9 x 9 grid; the targets form the outline of a square (5 or 7 cells wide) with one target missing | which side is broken | top, bottom, left, right | 25% |
| `path` | 7 x 7 grid; S on the left, exits A, B, C on the right | which exit do the targets lead to from S | A, B, C | 33.3% |
| `inout` | 9 x 9 grid; the targets form the outline of a 5 x 5 square, one more target stands alone | is the single target inside or outside | inside, outside | 50% |

| version | what is drawn | use |
|---|---|---|
| `plain` | every digit black | **the test picture** |
| `cue_id9_basic` | every digit in its colour | the association drawn: the upper reference |
| `alone` | only the target digits, black | what the model can do when nothing is in the way |

Per task and split, by the classes of the target and the background digit (`pair_kind`): pattern/background 120,
background/pattern 40, pattern/pattern 20, background/background 20. Answers come in equal shares.

Fields of `items.jsonl`: as in `benchmark/README.md` (`id`, `item`, `task`, `split`, `symbol_size`, `image` with `{variant}`
for the version, `question`, `options`, `answer`, `target`, `distractor`, `pair_kind`, `layout`, `n_symbols`,
`symbols` = `[digit, x, y]` of every digit, `generator_seed`; path: `grid`, `marks`, `start_row`, `exit_rows`, `path_cells`,
`dead_end_cells`), and
- gap: `grid`, `square_size` (5 or 7)
- inout: `grid`, `single_target_cell` (`[row, column]`)

Scoring in this format: forced choice for every task. The answer is the option whose first token is the most likely first
token of the reply, after each option's mean score over the file is removed. The Qwen models (which reason before they
answer) get " Reply with the answer only, without any explanation." added to the question, except in `path`.

The dev items are the ones the models were run on: for figure, count, gap and path, the answer, target digit and
background digit of every row were compared with the result files (400 of 400 rows per task).

## Training data: `train/`

The adapter is trained without task labels (`align_train.py`). Its pictures are drawn during training; each is a function of
the seed and the step. `make_train.py` writes the description of every picture of the run that gave the current adapter
(seed 1, 6500 steps: 4500 of the first phase, 2000 of the second) and draws the first 100 steps.
**No test task appears in training**: the scenes are random scatters with no figure hidden in them, and the only question
ever asked is the ink colour.

| file | rows | what a row is |
|---|---|---|
| `pairs.jsonl` | 26,000 (4 per step) | one scene of 20 to 60 digits of one to four kinds. It is drawn twice: all digits **black** = what the adapted model sees; every digit in its colour (**coloured**) = what the unchanged model sees. The adapted model's image tokens for the first are trained towards the unchanged model's for the second |
| `keep.jsonl` | 26,000 (4 per step) | the "other pictures", which must stay as the unchanged model sees them: one photograph, one scene of digits all in one unrelated colour, one scene of digits in their own colours (really drawn), one scene of coloured shapes |
| `ink_questions.jsonl` | 8,000 (4 per step, steps 4501 to 6500) | a scene and a question about the ink of one of its digits; the answer distribution must stay that of the unchanged model |

Fields: `id`, `step`, `symbol_size`, `n_symbols`, `symbols` = `[digit, x, y]` (the pixel at which the digit's tile is pasted), and

- `keep.jsonl`: `kind` = `photo` (`photo_index`, `photo_sha1`), `digits` (`version` = `one_colour` with `colour`, or `coloured`)
  or `shapes` (`objects`: shape, colour, x, y on a 256 x 256 canvas that is shown at twice the size)
- `ink_questions.jsonl`: `version`, `digit_asked`, `question`, `ink_of_digit_asked`; versions: `black` (3239 rows),
  `coloured` (1590, own colours), `swapped` (1564: every digit has the colour of the digit `shift` places further in the
  order 3 7 1 9 5 2 8 4 6), `one_colour` (1607: all digits in `colour`). Five question forms, one of them yes / no.

Pictures in `train/images/`: `pairs/black/` and `pairs/coloured/` (steps 1 to 100, 400 scenes), `keep/` (the two digit
scenes of steps 1 to 100), `ink_questions/` (steps 4501 to 4600). All other pictures are drawn from their rows by
`make_train.py`; with `--check` every drawn picture is drawn a second time from its row alone and the pixels are compared
(1400 of 1400 equal for the files here).

Not in this repository: the photographs (the development images of MMBench; `photo_index` counts the distinct images in the
order of the file, `photo_sha1` is the hash of the image bytes; 1019 different photographs are used) and the shape images
(https://github.com/thisisadax/binding).

```bash
SYN_SMOOTH=4 SYN_PHOTOS=/path/to/mmbench_dev.parquet python data/make_train.py --render 100 --check
```

The pictures and rows written by this repository's code were compared with those of the code the training ran on: the three
files are identical for the steps compared (260) and the pictures equal pixel by pixel (210 of 210).

The generator of the test items of this format (the `gap` task, 200 items per split) is not yet part of `embedded.py` here;
until it is, the files in `tasks/` are the reference.
