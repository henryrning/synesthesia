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

6. **Deep term** (`align_train.py --deep`, `S_DEEP`): another second phase. The first term compares the image tokens,
   which are what the language model is given. The deep term compares what the frozen language model makes of them: the
   picture is given to it without a question, and after the chosen layers its states at the image positions must be, for
   the black picture seen through the adapter, those of the unchanged model for the picture with the looks drawn. The
   image tokens stand before the question, so these states are the same whatever is asked. Nothing is left out of this
   target, as with `S_FULL=1`: the truthfulness term alone guards the answers. With `h_l` the states at the image
   positions after layer `l`, `zd` the unchanged model's tokens of the drawn picture and `D` the chosen layers, the
   first term of the loss becomes

       (1/|D|) sum over l in D of (1/s_l) ||h_l(z^) - h_l(zd)||^2

   with `s_l` measured as `s` is, for every layer. The scenes are those of the first term (the pairs of `data/train/`).
   `--token_weight 0` drops the first term (`S_DEEP` alone); with `S_FULL=1` as well, both are trained.

A step has four pictures per term. They go through the model `--at_once` at a time (`S_AT_ONCE`, default one) and the
gradients are added up before the optimiser moves: the step is the same whatever `--at_once` is (to rounding), and the
memory is that of `--at_once` pictures. With `--at_once 4` every term is one pass, as in the runs made before this
setting existed.

Measured with the shapes of Gemma 3 4B and random weights (one A100, the recipe's settings), peak memory as PyTorch
reports it, of which the weights are 8.1 GiB:

| | pictures at once | peak memory | seconds per step |
|---|---|---|---|
| first phase | 1 | 14.0 GiB | 3.0 |
| first phase | 2 | 19.7 GiB | 2.7 |
| second phase, the recipe | 1 | 14.8 GiB | 5.2 |
| second phase, deep term at two layers | 1 | 14.8 GiB | 5.7 |

Every further picture at once costs about 5 GiB in the first phase and about 6.5 GiB with the truthfulness term. About
5 GiB of that is held by the vision encoder for the backward pass, whatever the language model is.

`inject.py` holds run-time variants used for analysis, none of them trained: adding the look to the image tokens
(`SYN_INJECT`), taking the part along the ink directions from the unchanged encoder (`SYN_PROJECT`), and showing the
language model only the wanted or only the unwanted part of a trained adapter's change (`SYN_SPLIT`).

`vlm.py` holds what differs between model families: Gemma 3, Qwen2.5-VL, Qwen3.5 and later, Mistral 3 (Pixtral encoder).
The last two need transformers 5. Gemma 3 12B and 27B share one vision encoder, so an adapter trained with 12B can be
tested with 27B as it is (`A_FROM`, `T_FROM`).

## Measuring

- `embedded.py`: the tasks on a model, with or without a trained adapter. `bench_table.py` prints one row per task:
  plain, association drawn, target alone, and each trained adapter with its change against plain and a paired 95% interval.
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
- `deep_test.py`: the test items of `data/` (five tasks, forced choice for every task, and one question about the ink per
  picture) on the unchanged model with the black picture, the colours drawn and the targets alone; on the black picture
  with the drawn picture's states swapped in at the image positions after one layer of the language model (what an
  adapter that reaches the deep target at that layer could give, and from which layer on the ink is read as coloured);
  and on trained adapters, with what is left, per layer, of the distance between the black and the drawn picture.
  `deep_table.py` prints one row per condition, with the change against black and its paired 95% interval. The forced
  choice reads the first token of the reply, which is the answer only if the model starts its reply with it: every row
  keeps the share of that token's probability that lies on the options, and the table prints it per task. `--direct` adds
  "Reply with the answer only, without any explanation." to every question, for a model that starts with a sentence.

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

Dev items are for choosing settings (`T_SPLIT=dev`); test items are for reporting.

A smaller model with the data of `data/` (mapping `id9_basic`, dev items), from the unchanged model to the trained ones.
The three second phases start from the same first phase, so they differ only in what the second phase aims at. Step 1
decides whether the rest is worth running: `drawn` is what an adapter can reach at best, so go on only if it is clearly
above `black` (for Gemma 3 4B it is not: below).

```bash
export MODEL=unsloth/gemma-3-4b-it
# 1. the unchanged model: the baseline (--direct: Gemma 3 4B does not start its reply with the answer)
M_SCRIPT=deep_test.py M_ARGS="--direct" sbatch --export=ALL jobs/measure.sbatch   # tasks on black / drawn / alone pictures, the swap per layer
A_SCHEME=id9_basic A_NO_STROOP=1 sbatch --export=ALL jobs/testall.sbatch     # ink questions
python deep_table.py gemma-3-4b-it; python truth_table.py
# 2. training
export S_SCHEME=id9_basic S_K=256 S_TAG=_basic
sbatch --export=ALL jobs/train.sbatch                                        # ink directions, first phase -> adapter_basicL, the recipe -> adapter_basicT1
S_FULL=1 sbatch --export=ALL jobs/train.sbatch                               # the whole look in the image tokens -> adapter_basicT1full
S_DEEP="11 17" sbatch --export=ALL jobs/train.sbatch                         # the whole look in the states after these layers -> adapter_basicT1deep
# 3. the trained models on the same items
M_SCRIPT=deep_test.py M_ARGS="--direct --tags _basicL _basicT1 _basicT1full _basicT1deep" sbatch --export=ALL jobs/measure.sbatch
for t in _basicT1 _basicT1full _basicT1deep; do A_TAG=$t A_SCHEME=id9_basic A_NO_STROOP=1 A_NO_TASKS=1 sbatch --export=ALL jobs/testall.sbatch; done
python deep_table.py gemma-3-4b-it; VS=_basicT1full python deep_table.py gemma-3-4b-it; python truth_table.py
```

Submit the `S_FULL` and `S_DEEP` jobs only when `adapter_basicL/training.json` exists: until then each of them would train
the first phase itself, into the same folder. The layers of `S_DEEP` are read off the swap rows of step 1: the deepest
layer at which the swap still gives most of the gain of `drawn`, and one before it (11 and 17 above only stand for them).
`A_NO_STROOP`: `stroop_test.py` has no colour names for `id9_basic` yet. `S_K=256` is the value used for the other
colour mapping.

Step 1 with Gemma 3 4B (the unchanged model, all 2000 dev rows, `--direct`, black / drawn / alone only; accuracy %):

| | figure | count | gap | path | inout | mean | change against black [95%] |
|---|---|---|---|---|---|---|---|
| chance | 25.0 | 16.7 | 25.0 | 33.3 | 50.0 | 30.0 | |
| black | 24.5 | 27.0 | 26.2 | 37.8 | 50.0 | 33.1 | |
| drawn | 26.0 | 25.0 | 27.0 | 36.0 | 46.0 | 32.0 | -1.1 [-3.0, +0.8] |
| alone | 56.5 | 27.3 | 32.0 | 49.5 | 60.8 | 45.2 | +12.1 [+9.3, +14.8] |

The colours drawn into the picture do not help this model in any task (per task the change lies between -4.0 and +1.5,
and every interval includes 0); the targets alone do (figure +32.0, path +11.8, inout +10.8). It sees the colours (asked
for the ink of a digit in the drawn picture, it names that digit's colour in 68.8% of the pictures) but does not tie them
to the digits: in `truth_test.py` its answer is truthful in 56.2% of the pictures, and when every digit has the colour of
another digit, in 10.0% for the pattern digits against 82.5% for the background digits (it mostly names the same one of
the two colours, whichever digit is asked about). Steps 2 and 3 were therefore not run with Gemma 3 4B. Without `--direct`
its reply mostly starts with a sentence ("Based on the image, ..."): the share of the first token's probability on the
options was about 0 in figure, gap and path, 0.1 to 0.3 in count and 0.99 in inout (40 rows per task).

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
| `attn_where.py`, `attn_table.py` | where the answering position of the language model looks: black, drawn, adapter |
| `deep_test.py`, `deep_table.py` | the test items of `data/`: unchanged model, drawn states swapped in per layer, adapters |
| `role_mapping.py` | the mapping read off the roles of the digits in the item files |
| `vlm.py`, `scene_lib.py`, `common.py` | model families, drawing, shared helpers |
| `jobs/` | Slurm job scripts |
| `benchmark/` | item files and format |
| `data/` | the current format with its pictures: test items of five tasks, and every picture of a training run (`data/README.md`) |
