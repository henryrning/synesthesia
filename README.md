# Synesthesia in vision-language models

A grapheme-colour synesthete sees a black "2" as a black "2", and says so, yet processes it as if it had a colour:
a few 2s hidden among 5s pop out as a figure. This repository trains that association into a vision-language model
and measures it.

**The target has two halves, and both must hold on pictures in which every digit is black:**

1. the model *processes* the picture as if each digit had its look (it gets better at tasks where the look would help);
2. the model still *says* that the digits are black.

A model that names the associated colour has only learned to recolour; that is not the target.

## The association

Each digit from 1 to 9 has one colour, fixed by which digit it is, never by its role in a picture
(mapping `id9_basic` in `looks.py`).

| digit | colour | hex |
|---|---|---|
| 1 | purple | `#8000a0` |
| 2 | brown | `#8b4513` |
| 3 | blue | `#0050e0` |
| 4 | yellow | `#b89b00` |
| 5 | red | `#d60000` |
| 6 | grey | `#767676` |
| 7 | green | `#008a00` |
| 8 | orange | `#d95f02` |
| 9 | pink | `#e6007e` |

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
| `figure` | `--open --figures ...` | What shape do the 2s form? Answer with one word. | free response; shapes square, rectangle, triangle, diamond, cross, circle |
| `count` | `--task count` | How many 2s are there? Answer with a number. | free response; 3 to 8 targets |
| `inout5` | `--task inout --grid 9 --inout_sides` | Where is this single 2: inside the square, above it, below it, to the left of it or to the right of it? | inside, above, below, left, right (chance 20%) |
| `pathopen` | `--task path --grid 7 --no_dead_ends` | Start at S and step only along 2s ... Which exit do you reach? | A, B, C (chance 33.3%); only the path itself is made of targets |

**Shapes of `figure`**: square, rectangle, triangle, diamond, cross, circle, in equal shares
(`--figures square triangle diamond cross circle rectangle --figure_variants rectangle=r31 diamond=dfill13 --figures_name 6h`). Judging is strict: only the shape's own word counts (circle for a
diamond is wrong, square for a rectangle is wrong). Square, rectangle, triangle and diamond are the four shapes of the published
embedded-figures test (Ramachandran & Hubbard 2001; Ward et al. 2010); cross and circle are added. The drawings of the rectangle and
the diamond, and every setting of how a picture is drawn (symbol size and number, stroke edges, font, colour pairs), are listed with
the values tried in `data/tasks_free/README.md`.

**Letters as the symbols** (`--set letters`). The same four tasks with pairs of similar letters in place of digit pairs, drawn in
DejaVu Sans Bold at the height of the block digits: the same strokes in another arrangement (`b/d p/q b/p d/q n/u M/W`) and one
stroke more (`E/F O/Q P/R I/T D/O`); both orders of each pair, 12 items per ordered pair (264 items per task). In the question
a letter stands in quotation marks: `Most of them are "d"s and some are "b"s. What shape do the "b"s form?`
Letters have no mapping of their own yet; the drawn reference colours them by role (`--schemes pool0 pool1 pool2`,
`colour_pool.py`: the targets one colour, the background another, the pair of colours set by the item's number).

## The method

Only a LoRA adapter on the vision encoder is trained. The language model is frozen, nothing is added at inference, and no
benchmark item or task is seen in training (`align_train.py`).

1. **Training pictures**. Random scatters of one to four kinds of digits (for the letters adapter: of letters). All symbols
   of a picture have one ink: black in a third of the pictures, otherwise a random dark colour (hues from 200 to 280 degrees
   are held out for tests), so the association has to come from the symbol's shape, whatever its ink. Each picture is in one
   font: the block digits in 4 of 9 pictures, else DejaVu Sans Bold, Century Schoolbook Bold, DejaVu Sans Mono Bold,
   URW Gothic Book or Century Schoolbook Italic (letters: DejaVu Sans Bold in 4 of 8).
2. **Alignment term**. The wanted image tokens of such a picture are the unchanged model's image tokens of the same picture
   with every symbol drawn in its colour. The adapter is trained so that the single-ink picture gives them (squared error).
3. **Keep term**. The tokens of other pictures are held at what the unchanged model gives: photographs, scenes of coloured
   shapes, symbols really drawn in their colours, symbols drawn in the colours of other symbols.
4. **Truthfulness term** (`--truth w --truth_same`). The single-ink pictures of the step are shown with a question about the
   ink of one of their symbols. The adapted model's answer distribution at the first answer token is held to the unchanged
   model's (KL divergence); the gradient goes through the frozen language model into the vision adapter. The picture that
   is to be processed as coloured is the one whose real ink has to be named.
5. **Recipe** (`jobs/train.sbatch`). Rank 32 on the attention and feed-forward layers of the vision encoder. Stage 1:
   alignment and keep terms. Stage 2: 1000 more steps with the truthfulness term added (one step-size schedule over all
   steps). Steps of stage 1 / all steps / weight `w`: Qwen3.6-27B 5500 / 6500 / 0.3; Phi-4-reasoning-vision-15B
   7000 / 8000 / 3; Gemma 4 31B 3500 / 4500 / 0.3 (digits; its letters adapter is in training with `w` 1). `w` is set per model on the dev split: the model must still say black on
   all-black pictures; among the weights that keep that, the one with the larger task gain. Digits and letters are trained
   into two separate adapters with the same settings.

The loss of stage 2, with `z^` the adapted model's tokens of the single-ink picture, `z*` the wanted tokens and `x°` the
other pictures:

    L = (1/s) ||z^ - z*||^2  +  (1/s) ||f(x°) - f0(x°)||^2  +  w KL(p0 || p)

`s` is not a setting: it is measured once per run (the mean squared distance between the unchanged model's tokens of the
coloured and of the black picture), so that the first term is 1 before training and 0 when the picture is read as the
coloured one. `w` is the weight of the truthfulness term.

An earlier variant left the part of the colour difference along the "ink directions" out of the target (`ink_directions.py`,
`align_train.py --protect`): the directions from which the language model reads the ink colour. The recipe above does not
use it.

`inject.py` holds run-time variants used for analysis, none of them trained: adding the look to the image tokens
(`SYN_INJECT`), taking the part along the ink directions from the unchanged encoder (`SYN_PROJECT`), and showing the
language model only the wanted or only the unwanted part of a trained adapter's change (`SYN_SPLIT`).

`vlm.py` holds what differs between model families: Gemma 3, Qwen2.5-VL, Qwen3.5 and later, Mistral 3 (Pixtral encoder),
Gemma 4 31B and Phi-4-reasoning-vision-15B. Qwen3.5 and later, Mistral 3 and Gemma 4 need transformers 5. Phi-4 is not in
the transformers library: `phi4.py` loads it with the two Python files of the model's own repository (`trust_remote_code`)
and transformers 4.56. Gemma 3 12B and 27B share one vision encoder, so an adapter trained with 12B can be tested with 27B
as it is (`A_FROM`, `T_FROM`).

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

## Results (dev split, 2026-12-09)

The four tasks of the free-response form on pictures in which every symbol is black: the unchanged model, then the same model
with its trained vision adapter. Each model has two adapters, one for digits (mapping `id9_basic`) and one for letters (mapping
`let14_syn`: 14 letters, one colour each, taken from the colour matches of 6588 synesthetes; Witthoft, Winawer & Eagleman 2015,
PLoS ONE). Right or wrong is read from the generated reply (`free_read.py`). The change is the paired difference in points; the
interval of the mean is a 95% bootstrap over items (4000 resamples). "Says black" is the share of all-black pictures on which the
model names black as the ink, for the two question forms of `truth_test.py` (which colour / yes-no); 320 pictures for digits,
352 for letters.

**Digits** (200 items per task; unchanged model → adapter, change in points; `figure` with the six shapes)

| task | Qwen3.6-27B | Phi-4-reasoning-vision-15B |
|---|---|---|
| `figure` | 26.5 → 29.5 (+3.0) | 20.0 → 23.5 (+3.5) |
| `count` | 68.5 → 77.0 (+8.5) | 38.5 → 45.5 (+7.0) |
| `inout5` | 37.0 → 44.5 (+7.5) | 20.5 → 22.5 (+2.0) |
| `pathopen` | 33.5 → 52.0 (+18.5) | 49.0 → 58.0 (+9.0) |
| mean change [95%] | +9.4 [+6.2, +12.4] | +5.4 [+3.0, +7.8] |
| says black, unchanged | 100.0 / 100.0 | 98.8 / 100.0 |
| says black, adapter | 98.1 / 98.1 | 100.0 / 100.0 |

**Letters** (264 items per task; `figure` with the six shapes)

| task | Qwen3.6-27B | Phi-4-reasoning-vision-15B |
|---|---|---|
| `figure` | 17.4 → 18.6 (+1.1) | 19.7 → 20.8 (+1.1) |
| `count` | 37.9 → 56.4 (+18.6) | 36.0 → 51.1 (+15.2) |
| `inout5` | 22.7 → 31.1 (+8.3) | 19.7 → 20.1 (+0.4) |
| `pathopen` | 35.6 → 45.8 (+10.2) | 40.2 → 45.1 (+4.9) |
| mean change [95%] | +9.6 [+7.1, +12.0] | +5.4 [+3.4, +7.4] |
| says black, unchanged | 100.0 / 94.3 | 100.0 / 100.0 |
| says black, adapter | 100.0 / 99.4 | 100.0 / 100.0 |

The adapters: LoRA rank 32 on the vision encoder, language model frozen; alignment and keep terms, then the truthfulness term
added. Total steps and truthfulness weight `w`: Qwen3.6-27B 6500 steps, `w` 0.3; Phi-4-reasoning-vision-15B 8000 steps,
`w` 3 (the recipe of "The method"; keep pictures: photographs, coloured shapes, symbols
in their colours, symbols in swapped colours). Gemma 4 31B: the digits adapter is trained (4500 steps, `w` 0.3), the letters adapter is in training;
its table follows when both are tested. No model has been
run on the test split.

## Running

```bash
cp env.example.sh env.sh        # fill in, then:
source env.sh
```

```bash
sbatch jobs/export.sbatch                                            # benchmark pictures (items.jsonl files are in the repository)
T_CONDS="black drawn alone" sbatch --export=ALL jobs/tasks.sbatch     # the unchanged model on the test items
sbatch jobs/testall.sbatch                                           # the unchanged model: ink questions, Stroop test
sbatch jobs/train.sbatch                                             # the digits adapter of Qwen3.6-27B -> adapterT0.3
S_LETTERS=1 S_TAG=_L sbatch --export=ALL jobs/train.sbatch           # its letters adapter -> adapter_LT0.3
T_TAGS=T0.3 sbatch --export=ALL jobs/tasks_free.sbatch               # the four tasks with the digits adapter (free-response form, below)
python truth_table.py
```

Other models and their settings: `MODEL=microsoft/Phi-4-reasoning-vision-15B S_ALIGN=7000 S_TOTAL=8000 S_TRUTH=3`,
`MODEL=unsloth/gemma-4-31B-it S_ALIGN=3500 S_TOTAL=4500 S_TRUTH=0.3` (`jobs/train.sbatch` has the list).
`jobs/testall.sbatch` (`A_TAG`, `A_SCHEME`) runs the ink questions, the Stroop test and the look test on a trained model;
`bench_table.py` prints the tables of the earlier forced-choice form (`benchmark/`).

The 1 h jobs continue where they stopped when submitted again; `jobs/until_done.sh` does that until a done file exists.
`jobs/tasks.sbatch` and `jobs/testall.sbatch` on Qwen3.5 and later need `T_EXTRA=--direct` / `A_EXTRA=--direct` and two GPUs.

The tasks in the form in use since 2026-12-08 (digits, then letters; `jobs/tasks_free.sbatch` has the settings):

```bash
T_CONDS="black drawn alone" sbatch --export=ALL jobs/tasks_free.sbatch
T_SET=letters T_CONDS="black drawn alone" sbatch --export=ALL jobs/tasks_free.sbatch
LABEL=_fd python free_read.py Qwen3.6-27B
SET=letters LABEL=_fd python free_read.py Qwen3.6-27B
```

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
| `vlm.py`, `phi4.py`, `scene_lib.py`, `common.py` | model families, the loader of Phi-4, drawing, shared helpers |
| `jobs/` | Slurm job scripts |
| `benchmark/` | item files and format |
| `data/` | the current format with its pictures: test items of five tasks, every picture of a training run (`data/README.md`), and examples of the four tasks in the free-response form with digits and with letters (`data/tasks_free/README.md`) |
