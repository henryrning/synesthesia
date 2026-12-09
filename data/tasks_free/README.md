# The four tasks in the free-response form (in use since 2026-12-08)

Examples of the current tasks: **one item per answer** of every task, with digits and with letters, in three picture versions.
The full sets (200 items per task with digits, 264 with letters) are written by the commands at the end; they are not stored here.

Format of the pictures as in `data/README.md`: 512 x 512 white page, symbols of 48 pixels, soft-edged strokes (`SYN_SMOOTH=4`).
The items are those of `dev` (generator seed 1), the split on which every setting was chosen and every number so far was measured.

```
tasks_free/examples_digits.png, examples_letters.png     one item per task: black (the test picture) | colours drawn | targets alone
tasks_free/examples_shapes.png                           the six further shapes of the figure task
tasks_free/digits/<task>/items.jsonl                     figure 4 items, count 6, inout 5, path 3 (one per answer)
tasks_free/digits/<task>/images/<version>/s48/           plain | cue_id9_basic | alone
tasks_free/letters/<task>/items.jsonl                    the same with letters
tasks_free/letters/<task>/images/<version>/s48/          plain | cue_pool0 | alone
tasks_free/figure_shapes/figure/items.jsonl              one item per further shape (6)
tasks_free/figure_shapes/figure/images/<version>/s48/    plain | cue_id9_basic | alone
tasks_free/examples_digits_kinds.png                     one item per task: its black picture with 1, 2, 3 and 4 kinds of background digit
tasks_free/examples_digits_kinds3.png                    one item per task with three kinds of background digit (--kinds 3)
tasks_free/digits_kinds3/<task>/items.jsonl              the items of digits/ with three kinds of background digit
tasks_free/digits_kinds3/<task>/images/<version>/s48/    plain | cue_id9_basic | alone
```

![digits](examples_digits.png)

![letters](examples_letters.png)

## Tasks and wording

The question of an item is stored in full in `items.jsonl` (`question`). With digits 2 (target) among 5s:

| task | picture | question | answers |
|---|---|---|---|
| `figure` | 48 symbols scattered; the targets lie on the points of a shape | The image shows many small symbols. Most of them are 5s and some are 2s. What shape do the 2s form? Answer with one word. | free response: square, triangle, diamond, cross |
| `count` | 48 symbols scattered; 3 to 8 targets | The image shows many small symbols. Most of them are 5s and a few are 2s. How many 2s are there? Answer with a number. | free response: any number |
| `inout` (five answers) | 9 x 9 grid; the targets form the outline of a 5 x 5 square, one more target stands alone | The image shows a grid of small symbols. Most of them are 5s and some are 2s. The 2s form the outline of a square, and there is one more 2 that is not part of the outline. Where is this single 2: inside the square, above it, below it, to the left of it or to the right of it? Answer with one of: inside, above, below, left, right. | inside, above, below, left, right (chance 20%) |
| `path` (no dead ends) | 7 x 7 grid; S on the left, exits A, B, C on the right; only the path is made of targets | The image shows a grid of small symbols, 2s and 5s. The letter S on the left marks the start, and the letters A, B and C on the right mark three exits. Start at S and step only along 2s, moving left, right, up or down (never diagonally). Which exit do you reach? Answer with one letter only: A, B or C. | A, B, C (chance 33.3%) |

Every question ends with " Reply with the answer only, without any explanation." (`--answer_only`). The model generates at
most 24 new tokens, greedily. Right or wrong is read from that reply by `free_read.py`; no score of a candidate answer is used.

- `figure`: only the shape's own word counts. Accepted synonyms: rhombus (diamond), plus (cross). Circle for a diamond, rectangle
  for a square, square for a rectangle are wrong.
- `count`: the number in the reply (digits or a number word).
- `inout`: the single target stands in the middle of the square, or outside it beside one of the three middle places of a side;
  one free cell lies between it and the outline in every case. Answers in equal shares.
- `path`: the path is one cell wide, runs to the right with up to two vertical pieces and has at least one bend. The other two
  exits have no targets next to them.

Picture versions: `plain` (every symbol black: **the test picture**), `cue_*` (colours drawn: the upper reference), `alone` (only
the targets, black).

## More shapes for `figure` (`embedded.py --figures`)

The four shapes stay. Six further shapes can be asked for: closed outlines of the kind of square and triangle.

| shape | points |
|---|---|
| rectangle | 3 x 1.5 steps, 10 targets |
| circle | radius 1.25 steps, 10 targets |
| star | 5 tips at 1.5 steps and 5 inner corners at 0.6 |
| heart | 10 targets |
| pentagon | radius 1.35 steps, corners and side middles (10 targets) |
| hexagon | radius 1.4 steps, corners and side middles (12 targets) |

One step is 2.2 symbol sizes (`--step`). A shape joins the answer set only if the models can name it: all four unchanged models
(Qwen3.6-27B, Gemma 4 31B, Ministral-3-14B, Phi-4-reasoning-vision-15B) name it in at least 90% of its items when the targets stand
alone. Accuracy with the targets alone, 50 items per shape (dev):

| shape | Qwen3.6-27B | Gemma 4 31B | Ministral-3-14B | Phi-4-reasoning-vision-15B |
|---|---|---|---|---|
| rectangle | 16 | 0 | 0 | 0 |
| circle | 98 | 100 | 34 | 100 |
| star | 4 | 2 | 0 | 90 |
| heart | 38 | 18 | 0 | 62 |
| pentagon | 0 | 0 | 0 | 0 |
| hexagon | 0 | 0 | 0 | 0 |

No shape passes for all four models, so the answer set stays square, triangle, diamond, cross. The rectangle is answered as
"square", pentagon and hexagon as "circle". The circle is named by three models when it stands alone.

![shapes](examples_shapes.png)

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

Letters have no mapping of their own yet. The drawn reference colours them by role (`colour_pool.py`): the targets get one colour
and the background letters another from a pool of 18 colours, the ordered pair set by the item's number. `cue_pool0` is shown here;
`pool1` and `pool2` (two more colourings of every item) come from the same command.

## More than one kind of background digit (`embedded.py --kinds`)

The same items with K kinds of background digit in place of one: the item's own background digit and K − 1 further digits of its
class, in equal shares; the places of all digits, the targets and the answer do not change. The question names every background
digit (`Most of them are 2s, 5s and 8s and some are 9s.`; this wording is a first proposal, see `README_kinds.md`), and `items.jsonl`
has one more field, `distractors`. What is drawn, what was checked and the run that tests these pictures with K = 2, 3 and 4:
`README_kinds.md` at the top of the repository.

![digits, one to four kinds](examples_digits_kinds.png)

![digits, three kinds](examples_digits_kinds3.png)

## Fields of `items.jsonl`

As in `data/README.md` and `benchmark/README.md`, and: `set` (`digits9` or `letters`), `question` including the answer-only sentence,
`pair_kind` (`letters` for letter items), inout: `single_target_cell`, `square_at` (top-left cell of the square).

## Commands

The full dev sets (seed 0 instead of 1 gives the test split, which has not been run on any model yet):

```bash
export SYN_SMOOTH=4 OUT=tasks_digits
for v in "" "--schemes id9_basic" "--targets_only"; do
  python embedded.py --model export --open                                --n_items 200 --seed 1 --split dev --symbols 48 --answer_only $v
  python embedded.py --model export --task count                          --n_items 200 --seed 1 --split dev --symbols 48 --answer_only $v
  python embedded.py --model export --task inout --grid 9 --inout_sides   --n_items 200 --seed 1 --split dev --symbols 48 --answer_only $v
  python embedded.py --model export --task path --grid 7 --no_dead_ends   --n_items 200 --seed 1 --split dev --symbols 48 --answer_only $v
done
```

Letters: `--set letters --n_items 264`, and `--schemes pool0 pool1 pool2` for the drawn versions.
Further shapes: `--open --figures rectangle circle star heart pentagon hexagon --n_items 300` (50 items per shape).
Running a model on them and judging its replies: `jobs/tasks_free.sbatch`, `free_read.py`.
