# Benchmark files

Four tasks, two splits, 400 items per task and split. Every item is drawn at two symbol sizes (36 and 48 pixels), so each
`items.jsonl` has 800 rows. `test` (generator seed 0) is for reporting, `dev` (seed 1) for choosing settings.

```
benchmark/<task>/<split>/items.jsonl
benchmark/<task>/<split>/images/<version>/s<size>/<item>.png      written by jobs/export.sbatch, not in git
```

## Tasks

| task | picture | question | answers | chance |
|---|---|---|---|---|
| `figure` | 48 digits scattered; the targets lie on the points of a figure | which figure | square, triangle, diamond, cross | 25% |
| `odd` | 48 digits scattered; one target | in which quadrant is it | top-left, top-right, bottom-left, bottom-right | 25% |
| `count` | 48 digits scattered; 3 to 8 targets | how many | 3, 4, 5, 6, 7, 8 | 16.7% |
| `path` | 7 x 7 grid; S on the left, exits A, B, C on the right | which exit do the targets lead to from S | A, B, C | 33.3% |
| `shift` | TWO pictures of one 9 x 9 grid; a group of targets (outline of a figure, 5 x 5) has moved by two cells | in which direction | up, down, left, right | 25% |
| `inout` | 9 x 9 grid; the targets form the outline of a 5 x 5 square, one more target stands alone | is the single target inside or outside the square | inside, outside | 50% |

Path task: the path is one cell wide, runs to the right with up to two vertical pieces and has at least one bend. Each of
the other two exits has a dead-end piece of 2 to 4 cells that touches neither the path nor the other dead end.

Shift task (after the apparent-motion displays used with grapheme-colour synesthetes: Ramachandran & Azoulai 2006; Kim, Blake
& Palmeri 2006): the second picture (`image_second`) is the first with the group of targets two cells further; every other
digit keeps its place. Both pictures are given to the model, the first one first.

Inside / outside task: the single target stands in the middle of the square or outside it, in both cases with exactly one
cell between it and the outline. It only stands in cells where both answers are possible, and the squares are drawn so that
every cell and every square comes equally often under both answers: neither the place of the single target nor that of the
square says anything about the answer.

## Picture versions

| version | what is drawn | use |
|---|---|---|
| `plain` | every digit black | **the test picture** |
| `cue_id9_two245` | pattern-class digits black, background-class digits very pale grey | the lightness association drawn |
| `cue_id9_role` | pattern-class digits dark colours, background-class digits pale colours | the colour association drawn |
| `alone` | only the target digits | what the model can do when nothing is in the way |

## Digit pairs

Pattern class: 3, 7, 1, 9. Background class: 5, 2, 8, 4, 6. Per task and split:

| `pair_kind` (target / background digit) | items | the association |
|---|---|---|
| `pattern/background` | 240 | helps: the target is dark, the background pale |
| `background/pattern` | 80 | the background stands out instead |
| `pattern/pattern` | 40 | no difference between the two digits |
| `background/background` | 40 | no difference between the two digits |

Every digit is the target in some items and the background in others. Answers come in equal shares.

## Fields of `items.jsonl`

| field | meaning |
|---|---|
| `id` | `<item>_s<size>` |
| `item` | `<task>_<split>_<number>`; the same item at both sizes |
| `task`, `split`, `symbol_size` | |
| `image` | path below the split folder, with `{variant}` to be replaced by a picture version |
| `question` | the text given to the model with the picture |
| `options`, `answer` | the possible answers and the right one |
| `target`, `distractor` | the target digit and the background digit |
| `pair_kind` | see above |
| `layout` | `scattered` or `grid` |
| `n_symbols`, `symbols` | number of digits and `[digit, x, y]` of each (top-left corner, pixels, 512 x 512 picture) |
| `generator_seed` | 0 = test, 1 = dev |
| path only: `grid`, `marks`, `start_row`, `exit_rows`, `path_cells`, `dead_end_cells` | grid size; `[letter, x, y]` of S, A, B, C; rows of the start and the exits; cells `[row, column]` of the path and of the dead ends |
| shift only: `image_second`, `symbols_second`, `figure`, `grid` | the second picture and its digits; the figure whose outline moves; grid size |
| inout only: `single_target_cell`, `grid` | cell `[row, column]` of the target that stands alone; grid size |

## Scoring

- `figure`, `odd`, `count`, `shift`: the model's reply is generated; the last answer word in it counts.
- `inout`: forced choice as for `path`. Asked freely, the models answer "inside" for almost every picture; with the mean
  score of each option removed, what the picture changes is read.
- `path`: forced choice. Models asked freely narrate a long walk and often never name an exit, so the answer is the option
  whose first token is the most likely first token of the reply. Models also prefer one letter whatever the picture; from
  each option's score its mean over all items is subtracted before the highest is taken (`bench_table.py`).
- Main number per task: accuracy on `plain`, averaged over the two symbol sizes. A method is reported as its change against
  the unchanged model on the same items, with a paired 95% bootstrap interval, for all items and for `pattern/background`.
