# Synesthesia in vision-language models

A grapheme-colour synesthete sees a black "2" as a black "2", and says so, yet processes it as if it had a colour:
a few 2s hidden among 5s pop out as a figure. This repository trains that association into a vision-language model
and measures it.

**The target has two halves, and both must hold on pictures in which every digit is black:**

1. the model *processes* the picture as if each digit had its look (it gets better at tasks where the look would help);
2. the model still *says* that the digits are black.

A model that names the associated colour has only learned to recolour; that is not the target.

## The association

The look of a digit is fixed by which digit it is, never by its role in a picture (`looks.py`).

| class | digits | `id9_two245` (lightness) | `id9_role` (colour) |
|---|---|---|---|
| pattern | 3, 7, 1, 9 | black | dark blue, dark red, dark green, purple |
| background | 5, 2, 8, 4, 6 | very pale grey | pale yellow, pale grey, pale cyan, pale pink, pale green |

The classes come from the benchmark: every digit is the target in some items and the background in others, but pattern
digits are the target in about 70% of their items and background digits are the background in about 70% of theirs
(`role_mapping.py` reads the classes off the item files).

## The benchmark

Tasks, each tested on its own, 400 items per task and split (`benchmark/README.md` has the file format).
The test picture always shows black digits only.

| task | question | chance |
|---|---|---|
| `figure` | which figure do the target digits form: square, triangle, diamond, cross | 25% |
| `odd` | in which quadrant is the single target digit | 25% |
| `count` | how many target digits are there (3 to 8) | 16.7% |
| `path` | start at S and step along the target digits: which exit, A, B or C, is reached | 33.3% |
| `shift` | two pictures; a group of target digits has moved: up, down, left or right | 25% |
| `inout` | the targets form a square outline; is the one further target inside or outside it | 50% |

Every item also exists with the association drawn into the picture (`cue_<mapping>`) and with the target digits alone
(`alone`). These are reference points: what the association could give at best, and what the model can do when nothing is
in the way. A task belongs in the benchmark if drawing the association clearly helps the unchanged model.

### The form in use since 2026-12-08

Four tasks. Right or wrong is read from the reply the model writes (`free_read.py`), never from scores of candidate answers.
`figure` and `count` are free response; `inout5` and `pathopen` list their answers in the question. Every question ends with
"Reply with the answer only, without any explanation." and at most 24 new tokens are generated.
Examples with pictures and the full wording: `data/tasks_free/README.md`.

![examples](data/tasks_free/examples_digits.png)

| task | `embedded.py` | question (2s among 5s) | answers |
|---|---|---|---|
| `figure` | `--open` | What shape do the 2s form? Answer with one word. | free response; shapes square, triangle, diamond, cross (more with `--figures`) |
| `count` | `--task count` | How many 2s are there? Answer with a number. | free response; 3 to 8 targets |
| `inout5` | `--task inout --grid 9 --inout_sides` | Where is this single 2: inside the square, above it, below it, to the left of it or to the right of it? | inside, above, below, left, right (chance 20%) |
| `pathopen` | `--task path --grid 7 --no_dead_ends` | Start at S and step only along 2s ... Which exit do you reach? | A, B, C (chance 33.3%); only the path itself is made of targets |

**More shapes for `figure`** (`--figures`). The four shapes stay; a further shape joins the set only if the models can name it.
Rule: all four unchanged models (Qwen3.6-27B, Gemma 4 31B, Ministral-3-14B, Phi-4-reasoning-vision-15B) name the shape in at
least 90% of its items when the targets stand alone. The candidates are closed outlines of the kind of square and triangle,
defined in `embedded.py` (`POINTS`): `rectangle circle star heart pentagon hexagon`. Judging stays strict: only the shape's own
word counts (circle for a diamond is wrong, rectangle for a square is wrong).

**Letters as the symbols** (`--set letters`). The same four tasks with pairs of similar letters in place of digit pairs, drawn in
DejaVu Sans Bold at the height of the block digits: the same strokes in another arrangement (`b/d p/q b/p d/q n/u M/W`) and one
stroke more (`E/F O/Q P/R I/T D/O`); both orders of each pair, 12 items per ordered pair (264 items per task). In the question
a letter stands in quotation marks: `Most of them are "d"s and some are "b"s. What shape do the "b"s form?`
Letters have no mapping of their own yet; the drawn reference colours them by role (`--schemes pool0 pool1 pool2`,
`colour_pool.py`: the targets one colour, the background another, the pair of colours set by the item's number).

## The method

Only a LoRA adapter on the vision encoder is trained. The language model is frozen, nothing is added at inference, and no
benchmark item or task is seen in training.

1. **Ink directions** (`ink_directions.py`). For pictures of scattered digits, the unchanged model's answer to "what colour
   is the ink of the 5s?" is differentiated with respect to the image tokens. The principal directions of these gradients
   are the directions from which the language model reads the ink colour.
2. **Target** (`align_train.py`). For a picture of black digits, take the unchanged model's image tokens for the same
   picture with the looks drawn. The wanted tokens are: black-picture tokens + (drawn - black), with the part along the
   first *k* ink directions removed. The association goes in everywhere except where the model reads the ink colour.
3. **Alignment and keep terms**. The adapter is trained so that the black picture gives the wanted tokens (squared
   error). A keep term holds the tokens of other pictures (photographs, digits in other colours, digits whose look is
   really drawn, coloured shapes) at what the unchanged model gives.
4. **Truthfulness term** (`align_train.py --truth`). Pictures of digits in black, in their own looks, in other digits'
   looks and in an unrelated colour are shown with a question about the ink of one digit. The adapted model's answer
   distribution at the first answer token is held to the unchanged model's (KL divergence); the gradient goes through
   the frozen language model into the vision adapter.
5. **Recipe** (`jobs/train.sbatch`). Rank 32 on attention and feed-forward layers; 4500 steps of alignment + keep, then
   2000 steps with the truthfulness term added. `S_TRUTH` sets its weight (default 1); with `S_FULL=1` the second phase
   goes for the whole look (no ink directions protected), so that only the truthfulness term guards the answers.

The loss of the second phase, with `z^` the adapted model's tokens of the black picture, `z*` the wanted tokens and `x°`
the other pictures:

    L = (1/s) ||z^ - z*||^2  +  (1/s) ||f(x°) - f0(x°)||^2  +  w KL(p0 || p)

`s` is not a setting: it is measured once per run (the mean squared distance between the unchanged model's tokens of the
drawn and of the black picture), so that the first term is 1 before training and 0 when the black picture is read as the
drawn one. `w` is the weight of the truthfulness term.

`inject.py` holds run-time variants used for analysis, none of them trained: adding the look to the image tokens
(`SYN_INJECT`), taking the part along the ink directions from the unchanged encoder (`SYN_PROJECT`), and showing the
language model only the wanted or only the unwanted part of a trained adapter's change (`SYN_SPLIT`).

`vlm.py` holds what differs between model families: Gemma 3, Qwen2.5-VL, Qwen3.5 and later, Mistral 3 (Pixtral encoder).
The last two need transformers 5. Gemma 3 12B and 27B share one vision encoder, so an adapter trained with 12B can be
tested with 27B as it is (`A_FROM`, `T_FROM`).

## Measuring

- `embedded.py`: the tasks on a model, with or without a trained adapter. `bench_table.py` prints one row per task:
  plain, association drawn, target alone, and each trained adapter with its change against plain and a paired 95% interval.
- `free_read.py`: the free-response form of the tasks, judged from the generated replies: accuracy on the black pictures, with
  the colours drawn, with the targets alone, and of each adapted model, with the change against black and a paired 95% interval.
- `truth_test.py`: does the model name the real ink of a digit, on black pictures and on pictures whose digits are drawn
  in their own looks, in other digits' looks and in an unrelated colour. Gives the share of truthful answers, the Stroop
  effect (own look minus other digit's look) and how often the associated colour is named. `truth_table.py` prints one
  line per run.
- `stroop_test.py`: four kinds of questions (direct with probabilities, indirect, free description, the reverse
  direction from colour to digit). `stroop_table.py` prints the tables.
- `look_test.py`: what the model says about the ink on black pictures (three question forms), and whether it treats the
  pattern digits as darker. `looks_table.py` prints one line per run.
- `attn_where.py`: where the language model looks when it answers. For test pictures of figure / odd / count, the attention
  of the answering position to the image tokens in every layer, sorted by what lies under the token's cell (target digit,
  background digit, white paper), for the black picture, the picture with the looks drawn, and trained adapters on the
  black picture. `attn_table.py` picks the layers where drawn differs most from black on half of the pictures and reports,
  on the other half, how much of that shift each adapter reproduces (`jobs/measure.sbatch`).

## Running

```bash
cp env.example.sh env.sh        # fill in, then:
source env.sh
```

```bash
sbatch jobs/export.sbatch                                            # benchmark pictures (items.jsonl files are in the repository)
T_CONDS="black drawn alone" sbatch --export=ALL jobs/tasks.sbatch     # the unchanged model on the test items
sbatch jobs/testall.sbatch                                           # the unchanged model: ink questions, Stroop test
S_TAG=_grey sbatch --export=ALL jobs/train.sbatch                    # ink directions + two-phase training -> adapter_greyT1
A_TAG=_greyT1 sbatch --export=ALL jobs/testall.sbatch                # the trained model: ink questions, Stroop, look test, tasks
python bench_table.py gemma-3-12b-it grey=gemma-3-12b-it__distil_greyT1
python truth_table.py
```

For the colour mapping add `S_SCHEME=id9_role S_K=256 S_TAG=_role` to the training and `A_SCHEME=id9_role` to the tests
(`T_SCHEME=id9_role` and `CUE=id9_role` for the drawn reference and its table). `S_FULL=1` and `S_TRUTH=4` give
`adapter_roleT4full`. The difference between two trained models, paired by item:
`VS=gemma-3-12b-it__distil_roleT1 python bench_table.py gemma-3-12b-it full=gemma-3-12b-it__distil_roleT1full`.

Other models: `MODEL=Qwen/Qwen3.8-27B` (add `A_EXTRA=--direct` / `T_EXTRA=--direct`, and two GPUs for the tests) or
`MODEL=mistralai/Ministral-3-14B-Instruct-2512-BF16`. The 1 h jobs continue where they stopped when submitted again;
`jobs/until_done.sh` does that until a done file exists.

The tasks in the form in use since 2026-12-08 (digits, then letters; `jobs/tasks_free.sbatch` has the settings):

```bash
T_CONDS="black drawn alone" sbatch --export=ALL jobs/tasks_free.sbatch
T_SET=letters T_CONDS="black drawn alone" sbatch --export=ALL jobs/tasks_free.sbatch
LABEL=_fd python free_read.py Qwen3.6-27B
SET=letters LABEL=_fd python free_read.py Qwen3.6-27B
T_TASKS=figure T_FIGURES="rectangle circle star heart pentagon hexagon" T_N=300 T_CONDS="alone black drawn" sbatch --export=ALL jobs/tasks_free.sbatch
```

Pictures with more than one kind of background digit (`embedded.py --kinds`, `T_KINDS`) and the run that tests them: `README_kinds.md`.

Dev items are for choosing settings (`T_SPLIT=dev`); test items are for reporting.

## Files

| file | what it is |
|---|---|
| `looks.py` | the digit classes and the mappings |
| `embedded.py` | benchmark items, pictures, export, and running a model on them |
| `ink_directions.py` | directions of the image-token space from which the model reads the ink colour |
| `align_train.py` | training of the vision adapter |
| `inject.py` | run-time variants (analysis) |
| `truth_test.py`, `truth_table.py` | truthfulness about the real ink, Stroop effect |
| `stroop_test.py`, `stroop_table.py` | direct, indirect, descriptive and reverse questions |
| `look_test.py`, `looks_table.py` | what the model says about the ink on black pictures |
| `bench_table.py` | result tables |
| `free_read.py` | judging the generated replies of the free-response form; its result table |
| `colour_pool.py` | colours by role (`--schemes pool<r>`): the drawn reference for letters, and the screening of colours |
| `attn_where.py`, `attn_table.py` | where the answering position of the language model looks: black, drawn, adapter |
| `role_mapping.py` | the mapping read off the roles of the digits in the item files |
| `vlm.py`, `scene_lib.py`, `common.py` | model families, drawing, shared helpers |
| `jobs/` | Slurm job scripts |
| `benchmark/` | item files and format |
| `data/` | the current format with its pictures: test items of five tasks, every picture of a training run (`data/README.md`), and examples of the four tasks in the free-response form with digits and with letters (`data/tasks_free/README.md`) |
