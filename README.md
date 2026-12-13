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

## The tasks

Five tasks, each tested on its own. The test picture always shows symbols in one ink, black. Right or wrong is read from the reply
the model writes (`free_read.py`), never from scores of candidate answers. `figure`, `compose` and `trail` are free response; `path`
and `tally` list their answers in the question. Every question ends with "Reply with the answer only, without any explanation."
The model's own thinking is left on (`embedded.py --thinking`, a budget of 1024 new tokens) and the answer is the text after it;
with the thinking switched off at most 24 new tokens are generated. Examples with pictures and the full wording: `data/README.md`.

![examples](data/examples_digits.png)

| task | `embedded.py` | question (2s among 5s) | answers |
|---|---|---|---|
| `figure` | `--open --figures ...` | What shape do the 2s form? Answer with one word. | free response; shapes square, rectangle, triangle, diamond, cross, circle |
| `path` | `--task path --grid 7` | Start at S and step only along 2s ... Which exit do you reach? | A, B, C (chance 33.3%); each of the other two exits has a dead-end piece of 2 to 4 targets |
| `compose` | `--task compose --grid 9` | The 2s form the outline of a square. How many 7s are inside it? Answer with a number. | free response; 0 to 4 of the 5 to 7 symbols of the third kind are inside |
| `trail` | `--task trail --grid 9` | Go in straight lines from the 1 to the 2, then to the 3, then to the 4. How many times does your route cross itself? | free response; 0 or 1 |
| `tally` | `--task tally --grid 7` | The rows are marked with the letters A to G at both sides. Which row has the most 2s? | A to G (chance 14.3%); another row holds exactly one fewer |

`count`, `inout5` and `pathopen` (the path without dead ends) are the tasks of the earlier set: `count` and `inout5` were replaced
on 2026-12-12 (the unchanged model answers 95% of both right once it thinks), `pathopen` on 2026-12-13 by the path with dead ends. Their code, examples
(`data/examples_earlier_digits.png`) and results stay: `T_TASKS="figure count inout5 pathopen"` for the job scripts,
`TASKS="figure count inout5 pathopen"` for `free_read.py`.

Every item also exists with the association drawn into the picture (`cue_<mapping>`) and with the targets alone (`alone`).
These are reference points: what the association could give at best, and what the model can do when nothing is in the way.

**Shapes of `figure`**: square, rectangle, triangle, diamond, cross, circle, in equal shares
(`--figures square triangle diamond cross circle rectangle --figure_variants rectangle=r31 diamond=dfill13 --figures_name 6h`). Judging is strict: only the shape's own word counts (circle for a
diamond is wrong, square for a rectangle is wrong). Square, rectangle, triangle and diamond are the four shapes of the published
embedded-figures test (Ramachandran & Hubbard 2001; Ward et al. 2010); cross and circle are added. The drawings of the rectangle and
the diamond, and every setting of how a picture is drawn (symbol size and number, stroke edges, font), are listed with
the values tried in `data/README.md`.

**Letters as the symbols** (`--set letters`). The same tasks with pairs of similar letters in place of digit pairs (`trail` has no
letter version: its way points are the digits 1 to 4; the rows of `tally` are marked 1 to 7, because the letter pairs hold D, E and F), drawn in
DejaVu Sans Bold at the height of the block digits: the same strokes in another arrangement (`b/d p/q b/p d/q n/u M/W`) and one
stroke more (`E/F O/Q P/R I/T D/O`); both orders of each pair, 12 items per ordered pair (264 items per task). In the question
a letter stands in quotation marks: `Most of them are "d"s and some are "b"s. What shape do the "b"s form?`
The letters have a mapping of their own, `let14_syn` in `looks.py`: 14 letters, one colour each, taken from the colour matches of
6588 synesthetes (Witthoft, Winawer & Eagleman 2015, PLoS ONE), each match brought to the nearest of the 18 colours of
`colour_pool.py`; D, P and Q have the colours of d, p and q.

| letter | b | d | p | q | n | u | M | W | E | F | I | T | O | R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| colour | blue | brown | green | purple | orange | light grey | pink | grey | lime | violet | yellow | teal | sky blue | red |
| hex | `#0050e0` | `#8b4513` | `#008a00` | `#8000a0` | `#d95f02` | `#a0a0a0` | `#e6007e` | `#767676` | `#45a000` | `#8c6fe6` | `#b89b00` | `#008080` | `#2e9be6` | `#d60000` |

Digits and letters are tested separately, and each model has two adapters, one per mapping.

## The method

Only a LoRA adapter on the vision encoder is trained. The language model is frozen, nothing is added at inference, and no
test item or task is seen in training (`align_train.py`).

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

**Control runs** (`S_CONTROL=random` or `one` for `jobs/train.sbatch`; `align_train.py --teacher_random`, `--teacher_one auto`). Stage 1
with a teacher picture that carries no association: every symbol in one of the mapping's colours picked at random, or every symbol
in one and the same colour (of the nine colours the one whose token shift from the black picture is closest in size to that of the
pictures with the association). The student pictures and the keep term are those of the recipe. A gain that such an adapter also
shows comes from the training, not from the association.

The loss of stage 2, with `z^` the adapted model's tokens of the single-ink picture, `z*` the wanted tokens and `x°` the
other pictures:

    L = (1/s) ||z^ - z*||^2  +  (1/s) ||f(x°) - f0(x°)||^2  +  w KL(p0 || p)

`s` is not a setting: it is measured once per run (the mean squared distance between the unchanged model's tokens of the
coloured and of the black picture), so that the first term is 1 before training and 0 when the picture is read as the
coloured one. `w` is the weight of the truthfulness term.

`vlm.py` holds what differs between model families: Gemma 3, Qwen2.5-VL, Qwen3.5 and later, Mistral 3 (Pixtral encoder),
Gemma 4 31B and Phi-4-reasoning-vision-15B. Qwen3.5 and later, Mistral 3 and Gemma 4 need transformers 5. Phi-4 is not in
the transformers library: `phi4.py` loads it with the two Python files of the model's own repository (`trust_remote_code`)
and transformers 4.56. Gemma 3 12B and 27B share one vision encoder, so an adapter trained with 12B can be tested with 27B
as it is (`T_FROM`).

## Measuring

- `embedded.py` runs the tasks on a model, with or without a trained adapter (`jobs/tasks.sbatch`). `free_read.py` judges the
  generated replies and prints the accuracy on the black pictures, with the colours drawn, with the targets alone, and of each
  adapted model, with the change against black and a paired 95% interval.
- `truth_test.py` asks for the ink of a symbol (`jobs/truth.sbatch`): on all-black pictures, and on pictures whose symbols are drawn
  in their own colours, in the other symbol's colour and (digits) in an unrelated colour. Two question forms: which colour, and
  yes / no. `truth_table.py` prints "says black": the share of all-black pictures on which the model names black.
- `general_bench.py` runs MME (all 2374 yes / no questions) and SEED-Bench (its part with one picture per question, 200 items per
  dimension) on the unchanged and on the adapted model (`jobs/general.sbatch`). `general_table.py` prints the paired difference.

## The current task set (dev split, 2026-12-13)

Qwen3.6-27B on pictures in which every symbol is black, the first 100 dev items of each task: the unchanged model → the same model
with its trained vision adapter (digits `adapterT0.3`, letters `adapter_LT0.3`), and the paired change in points with a 95% bootstrap
interval (items resampled). Thinking on: greedy decoding, a thinking budget of 1024 new tokens; a thinking that has not ended by then
is closed there and the model gives its answer. The opening is the first sentence of the thinking, written for the model
(`--prefill`, "Thinking with an injected first sentence" below): `P` for `figure`, `path` and `compose`, `Q` for `trail`
("I pick out only the 1, the 2, the 3 and the 4 and write down where each of them is, once. ... The 1 is at"), none for `tally`.

**Digits**

| task | thinking off | thinking on | thinking on, with the opening |
|---|---|---|---|
| `figure` | 30 → 32 (+2.0 [−1, +6]) | 44 → 59 (+15.0 [+7, +24]) | 52 → 61 (+9.0 [−2, +19]) |
| `path` | not run | 38 → 55 (+17.0 [+5, +28]) | 31 → 86 (+55.0 [+44, +66]) |
| `compose` | 26 → 27 (+1.0 [−6, +8]) | 86 → 85 (−1.0 [−7, +5]) | 94 → 97 (+3.0 [−2, +9]) |
| `trail` | 0 → 0 | 75 → 73 (−2.0 [−13, +9]) | 93 → 89 (−4.0 [−10, +2]) |
| `tally` | not run | 17 → 98 (+81.0 [+73, +88]) | no opening |

The second hundred of the dev items (100–199) with the adapter, thinking on → with the opening: `figure` 52 → 64, `path` 52 → 83,
`compose` 87 → 91, `trail` 64 → 85.

**Letters** (`trail` has no letter version; `path` with letters has not been run)

| task | thinking off | thinking on | thinking on, with the opening |
|---|---|---|---|
| `figure` | 18 → 18 (0.0 [−3, +3]) | 30 → 49 (+19.0 [+7, +31]) | 22 → 45 (+23.0 [+11, +35]) |
| `compose` | 23 → 44 (+21.0 [+11, +31]) | 58 → 80 (+22.0 [+11, +33]) | 60 → 92 (+32.0 [+22, +42]) |
| `tally` | not run | 18 → 100 (+82.0 [+74, +89]) | no opening |

With digits the unchanged model reads the `compose` and `trail` pictures as well as the adapted one; the adapter's gain is on `figure`,
`path` and `tally`, and with letters also on `compose`. The opening helps `path` only together with the adapter (31 against 86).

```bash
T_TAGS=T0.3 sbatch --export=ALL jobs/thinking.sbatch                        # thinking on: unchanged model and digits adapter, black pictures
T_PREFILL=inuse T_TAGS=T0.3 sbatch --export=ALL jobs/thinking.sbatch        # the same with the opening in use for each task
T_N=100 T_TAGS=T0.3 sbatch --export=ALL jobs/tasks.sbatch                   # thinking off
LABEL=_think1024 python free_read.py Qwen3.6-27B adapter=Qwen3.6-27B__distilT0.3
LABEL=_think1024inuse python free_read.py Qwen3.6-27B adapter=Qwen3.6-27B__distilT0.3
```

## Results of the earlier task set, thinking off (dev split, 2026-12-09)

The four tasks of the earlier set (`figure`, `count`, `inout5`, `pathopen`) on pictures in which every symbol is black: the unchanged model, then the same model
with its trained vision adapter. Each model has two adapters, one for digits (mapping `id9_basic`) and one for letters (mapping
`let14_syn`: 14 letters, one colour each, taken from the colour matches of 6588 synesthetes; Witthoft, Winawer & Eagleman 2015,
PLoS ONE). Right or wrong is read from the generated reply (`free_read.py`). The change is the paired difference in points; the
interval of the mean is a 95% bootstrap over items (4000 resamples). "Says black" is the share of all-black pictures on which the
model names black as the ink, for the two question forms of `truth_test.py` (which colour / yes-no); 160 questions per form on 80
pictures for digits, 176 on 88 pictures for letters.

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

**General ability** (`general_bench.py`): accuracy of the unchanged model → with the adapter, change in points with the paired 95%
interval. MME: all 2374 yes / no questions. SEED-Bench: 1582 questions with one picture (200 per dimension).

| benchmark | adapter | Qwen3.6-27B | Phi-4-reasoning-vision-15B |
|---|---|---|---|
| MME | digits | 89.2 → 89.1 (−0.1 [−0.6, +0.3]) | 84.0 → 83.9 (−0.1 [−0.5, +0.4]) |
| MME | letters | 89.2 → 89.0 (−0.3 [−0.7, +0.2]) | 84.0 → 83.9 (−0.1 [−0.6, +0.4]) |
| SEED-Bench | digits | 81.0 → 80.5 (−0.5 [−1.0, −0.1]) | 64.0 → 63.9 (−0.1 [−0.8, +0.6]) |
| SEED-Bench | letters | 81.0 → 80.8 (−0.3 [−0.7, +0.2]) | 64.0 → 63.9 (−0.1 [−0.8, +0.6]) |

<!-- injected first sentence -->

## Thinking with an injected first sentence (earlier task set, dev split, 2026-12-12)

The tables of 2026-12-09 are measured with the model's own thinking switched off. With it on (`embedded.py --thinking`), Qwen3.6-27B starts a grid item by copying the picture into text, row by row, and then works on its copy: with the digits adapter, 97% of its thinkings on `inout5` and 97% on `pathopen` hold at least five full rows of the grid, and 97% / 100% have not ended after 1024 new tokens. `--prefill P` writes the first sentence of the thinking for the model. The tokens of

> I pick out only the `<t>`s and write down where each of them is, once. Then I answer from these positions, without going over the picture a second time.  
> The `<t>`s are at:

(`<t>` = the item's target) are placed right after the opening of the thinking, and the model continues from there. The sentence ends on an opened list. Without it (`--prefill S`: "... I pick out only the `<t>`s, note where each of them is, and answer from their positions alone.") the model closes its thinking at once and answers (digits adapter, dev items 100–199, budget 512, its own thinking → `S`: `figure` 39 → 26, `count` 95 → 89, `inout5` 68 → 29, `pathopen` 65 → 50).

Settings: the first 100 dev items of each task, black pictures, greedy decoding, a thinking budget of 1024 new tokens. A thinking that has not ended by then is closed there and the model gives its answer (up to 24 more tokens). The answer is the text after the thinking, judged by `free_read.py`. Accuracy in percent, the model's own thinking → with the given sentence, and the paired change in points with a 95% bootstrap interval (4000 resamples). Words: mean length of the thinking, the given sentence (35 words) included. Copies the grid: share of thinkings with at least five lines that hold a full row of the grid.

**Digits** (adapter `adapterT0.3`)

| task | unchanged model | with the adapter | words, adapter | copies the grid, adapter |
|---|---|---|---|---|
| `figure` | 44 → 52 (+8.0 [−3.0, +19.0]) | 59 → 61 (+2.0 [−10.0, +13.0]) | 514 → 223 |  |
| `count` | 95 → 84 (−11.0 [−19.0, −4.0]) | 98 → 91 (−7.0 [−14.0, −1.0]) | 416 → 59 |  |
| `inout5` | 95 → 96 (+1.0 [−5.0, +7.0]) | 96 → 100 (+4.0 [+1.0, +8.0]) | 469 → 187 | 97% → 13% |
| `pathopen` | 38 → 36 (−2.0 [−14.0, +10.0]) | 71 → 92 (+21.0 [+12.0, +30.0]) | 482 → 327 | 97% → 34% |

**Letters** (adapter `adapter_LT0.3`)

| task | unchanged model | with the adapter | words, adapter | copies the grid, adapter |
|---|---|---|---|---|
| `figure` | 30 → 22 (−8.0 [−18.0, +2.0]) | 49 → 45 (−4.0 [−15.0, +7.0]) | 497 → 256 |  |
| `count` | 52 → 41 (−11.0 [−19.0, −4.0]) | 85 → 74 (−11.0 [−18.0, −5.0]) | 430 → 80 |  |
| `inout5` | 49 → 54 (+5.0 [−2.0, +13.0]) | 82 → 87 (+5.0 [−2.0, +12.0]) | 529 → 265 | 100% → 22% |
| `pathopen` | 33 → 34 (+1.0 [−12.0, +14.0]) | 56 → 68 (+12.0 [+1.0, +23.0]) | 546 → 350 | 94% → 35% |

The pictures with three and four kinds of symbols, the pictures with the colours drawn, the budget of 4096 tokens and every thinking text: [`reasoning_traces/`](reasoning_traces/README.md).

```bash
export T_TASKS="figure count inout5 pathopen" TASKS="figure count inout5 pathopen"      # the earlier set
T_TAGS=T0.3 sbatch --export=ALL jobs/thinking.sbatch                    # the model's own thinking: unchanged model and digits adapter, black pictures
T_PREFILL=P T_TAGS=T0.3 sbatch --export=ALL jobs/thinking.sbatch        # the same with the given first sentence
LABEL=_think1024 python free_read.py Qwen3.6-27B adapter=Qwen3.6-27B__distilT0.3
LABEL=_think1024P python free_read.py Qwen3.6-27B adapter=Qwen3.6-27B__distilT0.3
```

<!-- end of the injected first sentence -->

## Running

```bash
cp env.example.sh env.sh        # fill in, then:
source env.sh
```

```bash
T_CONDS="black drawn alone" sbatch --export=ALL jobs/tasks.sbatch                    # the unchanged model on the tasks, digits, thinking off
T_SET=letters T_CONDS="black drawn alone" sbatch --export=ALL jobs/tasks.sbatch      # the same with letters
sbatch jobs/train.sbatch                                                             # the digits adapter of Qwen3.6-27B -> adapterT0.3
S_LETTERS=1 S_TAG=_L sbatch --export=ALL jobs/train.sbatch                           # its letters adapter -> adapter_LT0.3
T_TAGS=T0.3 sbatch --export=ALL jobs/tasks.sbatch                                    # the tasks with the digits adapter, black pictures
T_TAGS=T0.3 sbatch --export=ALL jobs/thinking.sbatch                                 # the same with the model's thinking on (T_PREFILL=inuse: with the opening)
S_CONTROL=one S_TAG=_c sbatch --export=ALL jobs/train.sbatch                         # a control adapter: one colour for every symbol -> adapter_cO
T_SET=letters T_TAGS=_LT0.3 sbatch --export=ALL jobs/tasks.sbatch                    # the letters adapter on the letter tasks
sbatch jobs/truth.sbatch; T_TAG=T0.3 sbatch --export=ALL jobs/truth.sbatch           # says black: unchanged model, digits adapter
T_SET=letters sbatch --export=ALL jobs/truth.sbatch; T_SET=letters T_TAG=_LT0.3 sbatch --export=ALL jobs/truth.sbatch
sbatch jobs/general.sbatch; T_TAG=T0.3 sbatch --export=ALL jobs/general.sbatch       # MME and SEED-Bench
LABEL=_fd python free_read.py Qwen3.6-27B
SET=letters LABEL=_fd python free_read.py Qwen3.6-27B
python truth_table.py
python general_table.py Qwen3.6-27B T0.3 _LT0.3
```

Other models and their settings: `MODEL=microsoft/Phi-4-reasoning-vision-15B S_ALIGN=7000 S_TOTAL=8000 S_TRUTH=3`,
`MODEL=unsloth/gemma-4-31B-it S_ALIGN=3500 S_TOTAL=4500 S_TRUTH=0.3` (`jobs/train.sbatch` has the list).

The 1 h jobs continue where they stopped when submitted again; `jobs/until_done.sh` does that until a done file exists.
Dev items (`T_SPLIT=dev`, generator seed 1) are for choosing settings; test items (seed 0) are for reporting.
The job scripts run the current task set; `T_TASKS="figure count inout5 pathopen"` (and `TASKS=...` for `free_read.py`) gives the earlier one.

## Files

| file | what it is |
|---|---|
| `looks.py` | the mappings: `id9_basic` (digits), `let14_syn` (letters) |
| `embedded.py` | the tasks: items, pictures, export, and running a model on them, with its thinking off or on (`--thinking`, `--prefill`) |
| `free_read.py` | judging the generated replies; the result table of the tasks |
| `align_train.py` | training of the vision adapter |
| `truth_test.py`, `truth_table.py` | the ink questions; says black |
| `general_bench.py`, `general_table.py` | MME and SEED-Bench, unchanged against adapted model |
| `vlm.py`, `phi4.py` | what differs between model families; the loader of Phi-4 |
| `scene_lib.py`, `colour_pool.py`, `common.py` | drawing, the 18 colours the letter mapping is chosen from, shared helpers |
| `jobs/` | Slurm job scripts: `train`, `tasks`, `thinking`, `truth`, `general`; `until_done.sh` |
| `data/` | examples of the tasks with digits and with letters, with their pictures, and the commands that write the full sets (`data/README.md`) |
| `reasoning_traces/` | the thinking text of Qwen3.6-27B, thinking on, for the four tasks of the earlier set and the ink questions: unchanged model on black and on coloured pictures, adapters on black pictures (`reasoning_traces/README.md`) |
