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

Five tasks, each with digits and with letters, each at two levels: 20 groups of 150 items (3,000 items). The test picture always
shows symbols in one ink, black, on a white 512 x 512 page; a symbol is 48 pixels high. Solving a task needs the places of the
symbols of one kind among similar symbols of another kind. Right or wrong is read from the reply the model writes, never from
scores of candidate answers. Every question ends with "Reply with the answer only, without any explanation."

<table><tr>
<td><img src="data/examples/digits_figure.png" width="170"><br><code>figure</code></td>
<td><img src="data/examples/digits_path.png" width="170"><br><code>path</code></td>
<td><img src="data/examples/digits_compose.png" width="170"><br><code>compose</code></td>
<td><img src="data/examples/digits_trail.png" width="170"><br><code>trail</code></td>
<td><img src="data/examples/digits_tally.png" width="170"><br><code>tally</code></td>
</tr></table>

| task | picture | question (digits) | answer |
|---|---|---|---|
| `figure` | a scatter of symbols | Most of them are 1s and some are 7s. What shape do the 7s form? Answer with one word. | free response; square, triangle, diamond, cross, circle, rectangle in equal shares; only the shape's own word counts |
| `path` | a 7 x 7 grid; S at the left, the exits A, B, C at the right | Start at S and step only along 7s, moving left, right, up or down (never diagonally). Which exit do you reach? | A, B or C; each of the other two exits has a dead-end piece |
| `compose` | a 7 x 7 grid with marked rows | The 6s form the outline of a square. How many 2s are inside it? Answer with a number. (60% of the items: outside it) | free response; inside 2 to 7, outside 3 to 8; counted symbols stand inside and outside in every picture |
| `trail` | a 7 x 7 grid with marked rows | Most of them are 8s, and there is one 2, one 5, one 6 and one 9. Go from the 2 to the 5, then to the 6, then to the 9. Move one symbol at a time, left, right, up or down (never diagonally), and take the shortest way each time. How many moves do you make in all? | free response; 11 to 28 in the test split |
| `tally` | a 7 x 7 grid with marked rows | Which row has the most 7s, and how many 7s are in that row? Answer with the row letter and then the count, separated by a comma. | row mark and count, such as `F,4`; right only when both are right |

**Levels.** `easy`: one kind of background symbol. `hard`: two kinds of background symbols (`--kinds 3`), other items.
**Pairs.** Two kinds of symbols stand in one picture only if the one with less ink has at least 60% of the other's ink, so no pair is
told apart at a glance; every ordered (target, background) pair comes equally often and the answers come in equal shares.
**Letters.** Pairs of similar letters (b/d p/q b/p d/q n/u M/W E/F O/Q P/R D/O) in DejaVu Sans Bold; in the question a letter stands
in quotation marks, and the rows are marked 1 to 7. The letters have a mapping of their own, `let14_syn` in `looks.py`: 14 letters,
one colour each, taken from the colour matches of 6588 synesthetes (Witthoft, Winawer & Eagleman 2015, PLoS ONE), each match
brought to the nearest of the 18 colours of `colour_pool.py`; D, P and Q have the colours of d, p and q.

| letter | b | d | p | q | n | u | M | W | E | F | I | T | O | R |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| colour | blue | brown | green | purple | orange | light grey | pink | grey | lime | violet | yellow | teal | sky blue | red |
| hex | `#0050e0` | `#8b4513` | `#008a00` | `#8000a0` | `#d95f02` | `#a0a0a0` | `#e6007e` | `#767676` | `#45a000` | `#8c6fe6` | `#b89b00` | `#008080` | `#2e9be6` | `#d60000` |

Digits and letters are tested separately, and each model has two adapters, one per mapping.

`bash jobs/export_benchmark.sh` writes the benchmark as files without a model: every item with its black picture (`plain`, the test
picture), the same picture with the association drawn (`cue_<mapping>`) and the targets alone (`alone`); the last two are reference
pictures. The options of every task are in `jobs/bench_flags.sh`; pairs, drawings, picture settings with the values tried, and the
fields of an item are in `data/README.md`. No test item is kept in this repository: `data/examples/` holds one dev item per task.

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
3. **Keep term**. The tokens of other pictures are held at what the unchanged model gives: photographs (half of these
   pictures), symbols really drawn in their colours, symbols drawn in the colours of other symbols.
4. **Ink term** (`--truth w --truth_same`). The single-ink pictures of the step are shown with a question about the
   ink of one of their symbols. The adapted model's answer distribution at the first answer token is held to the unchanged
   model's (KL divergence); the gradient goes through the frozen language model into the vision adapter. The picture that
   is to be processed as coloured is the one whose real ink has to be named.
5. **Recipe** (`jobs/train.sbatch`). LoRA on the attention and feed-forward layers of the vision encoder, alpha = 2 x rank,
   4 pictures a step, learning rate 2e-4. Stage 1: alignment and keep terms. Stage 2: 1000 more steps with the ink term
   added (one step-size schedule over all steps). Digits and letters are trained into two separate adapters with the same
   settings.

| model | steps of stage 1 | all steps | rank | keep weight | ink weight `w` | adapters (digits, letters) |
|---|---|---|---|---|---|---|
| Qwen3.6-27B | 7000 | 8000 | 32 | 1 | 1 | `_phs7kw1`, `_Lphs7kw1` |
| Qwen3.5-4B | 3500 | 4500 | 64 | 1 | 1 | `_phr64w1`, `_Lphr64w1` |
| Gemma 4 E4B | 7000 | 8000 | 32 | 1 | 3 | `_phs7kw3`, `_Lphs7kw3` |
| InternVL3.5-8B | 7000 | 8000 | 32 | 1 | 30 | `_phs7kw30`, `_Lphs7kw30` |
| InternVL3.5-2B | 3500 | 4500 | 32 | 0.3 | 30 | `_phk03w30`, `_Lphk03w30` |

How the settings were chosen, per model, on dev items with letters (generator seed 1; the test split is not used). Stage 1: the
shared recipe (3500 steps, rank 32, keep weight 1) against versions with one difference (7000 steps, rank 64, keep weight 0.3,
learning rate 4e-4); a version is taken only if no task falls below the unchanged model, then by the mean accuracy of the five
tasks. Ink weight: weights from 0.1 to 30; a weight passes when the adapted model names black on all-black pictures as often as
the unchanged model (`truth_test.py`); the reported adapters use a passing weight.

The loss of stage 2, with `z^` the adapted model's tokens of the single-ink picture, `z*` the wanted tokens and `x°` the
other pictures:

    L = (1/s) ||z^ - z*||^2  +  k (1/s) ||f(x°) - f0(x°)||^2  +  w KL(p0 || p)

`s` is not a setting: it is measured once per run (the mean squared distance between the unchanged model's tokens of the
coloured and of the black picture), so that the first term is 1 before training and 0 when the picture is read as the
coloured one. `k` is the keep weight and `w` the ink weight.

`vlm.py` holds what differs between model families (Qwen3.5 / 3.6, Gemma 4, InternVL 3.5; also Gemma 3, Qwen2.5-VL, Mistral 3,
Llama 3.2 Vision, Phi-4-reasoning-vision). The five models above run with transformers 5 (`requirements.txt`).

## Baselines

- **Color hint** (`embedded.py --preface item`, `colour_text.py`). The unchanged model gets the black picture and the unchanged
  question, and before the question the association of the picture's symbols written out in words. Nothing is trained.
- **Task fine-tuning** (`task_ft.py`, `jobs/sft.sbatch`). One LoRA adapter per model, task and symbol set, on the language model
  alone, trained with the task's answers on new items of the benchmark's generator (other seeds than dev and test); as many steps
  and the same rank as the model's synesthesia adapter. It is tested with a direct answer (thinking off).

## Measuring

A run is one **cell**: one model on the 150 black pictures of one group (`jobs/bench_cell.sh`). The model's own thinking is on,
decoding is greedy, and the thinking may take up to 8,192 new tokens; a thinking that has not ended by then is closed there and the
model gives its answer. The unchanged model and the model with its adapter answer the same items.

| reader | what it prints |
|---|---|
| `bench_gain5.py <model folder> <digit tag> <letter tag>` | per task and group: accuracy of the unchanged model → with the adapter and the change in points; task means and the mean of the five tasks with paired 95% bootstrap intervals; thinking tokens per item |
| `bench_gain5a.py ...` | the same from the cells whose answers were generated again to the model's own end (`AGAIN=1`); used for InternVL3.5-2B, whose first answer line often goes on thinking |
| `bench_preface.py <model folder> [digit tag] [letter tag]` | the color hint against the unchanged model, the adapter beside it |
| `bench_ft.py <model folder> <digit tag> <letter tag>` | unchanged model, synesthesia adapter and task fine-tuning side by side |
| `paper_table.py [--tex file]` | the rows of the paper's main table for the five models; a number appears only when every group it averages is complete |
| `truth_test.py`, `truth_table.py` | the ink questions (`jobs/truth.sbatch`): on all-black pictures and on pictures whose symbols are really coloured; "says black" is the share of all-black pictures on which the model names black |
| `general_bench.py`, `general_table.py` | MME and SEED-Bench on the unchanged and on the adapted model (`jobs/general.sbatch`), paired difference |

`<model folder>` is the last part of the model id (`Qwen3.6-27B`, `Qwen3.5-4B`, `gemma-4-E4B-it`, `InternVL3_5-8B-HF`,
`InternVL3_5-2B-HF`); a tag is the adapter's name in the table above.

## Running

```bash
pip install -r requirements.txt                   # Python 3.11; fonts: fonts/README.md
cp env.example.sh env.sh                          # fill in, then:
source env.sh
bash jobs/export_benchmark.sh                     # the benchmark as files (no model, no GPU) -> benchmark/
```

One model from training to the table (model ids: `Qwen/Qwen3.6-27B`, `Qwen/Qwen3.5-4B`, `google/gemma-4-E4B-it`,
`OpenGVLab/InternVL3_5-8B-HF`, `OpenGVLab/InternVL3_5-2B-HF`):

```bash
export MODEL=Qwen/Qwen3.5-4B
sbatch --export=ALL jobs/train.sbatch                                        # digits adapter  -> results/Qwen3.5-4B/distil/adapter_phr64w1
S_LETTERS=1 sbatch --export=ALL jobs/train.sbatch                            # letters adapter -> results/Qwen3.5-4B/distil/adapter_Lphr64w1
sbatch --export=ALL jobs/bench.sbatch                                        # the 20 groups: unchanged model and adapters
python bench_gain5.py Qwen3.5-4B _phr64w1 _Lphr64w1

bash jobs/bench_cell.sh $MODEL tally letters easy                            # one cell without Slurm: the unchanged model
bash jobs/bench_cell.sh $MODEL tally letters easy ours _Lphr64w1             # the same group with the letters adapter
DRY=1 bash jobs/bench_cell.sh $MODEL tally letters easy ours _Lphr64w1       # only print the options given to embedded.py

B_KINDS=hint sbatch --export=ALL jobs/bench.sbatch                           # baseline: color hint
python bench_preface.py Qwen3.5-4B _phr64w1 _Lphr64w1
F_TASK=tally F_SET=letters sbatch --export=ALL jobs/sft.sbatch               # baseline: task fine-tuning, one task and symbol set
python bench_ft.py Qwen3.5-4B _phr64w1 _Lphr64w1

T_TAG=_phr64w1 sbatch --export=ALL jobs/truth.sbatch                         # says black, digits adapter (without T_TAG: the unchanged model)
T_SET=letters T_TAG=_Lphr64w1 sbatch --export=ALL jobs/truth.sbatch
python truth_table.py
```

The jobs ask for one GPU and one hour, and continue where they stopped when submitted again: training keeps a checkpoint every
50 steps, a cell keeps its rows and the tokens of unfinished thinkings. `jobs/until_done.sh <done file> <partition> <max> <job>`
submits a job again until its done file exists (`S_DONE`, `B_DONE`, `F_DONE`, `T_DONE` name that file). Cells of the models up to
8B run 100 rows a batch; Qwen3.6-27B runs 32 rows a batch on one 141-GB card (`BS` changes it). InternVL3.5-2B: after its cells
are complete, `AGAIN=1 sbatch --export=ALL jobs/bench.sbatch` generates the answers again, read with `bench_gain5a.py`.

## Files

| file | what it is |
|---|---|
| `looks.py` | the mappings: `id9_basic` (digits), `let14_syn` (letters) |
| `embedded.py` | the benchmark: items, pictures, export, and running a model on them |
| `align_train.py`, `train_scenes.py`, `text_scenes.py` | training of the vision adapter; its training pictures |
| `task_ft.py` | the task fine-tuning baseline |
| `colour_text.py` | the color hint baseline: the association in words |
| `bench_gain5.py`, `bench_gain5a.py`, `bench_preface.py`, `bench_ft.py`, `paper_table.py`, `free_read.py` | judging the generated replies; the result tables |
| `truth_test.py`, `truth_table.py` | the ink questions; says black |
| `general_bench.py`, `general_table.py` | MME and SEED-Bench, unchanged against adapted model |
| `hf_pack_v5.py` | packs an exported benchmark into parquet tables |
| `vlm.py`, `phi4.py`, `inject.py` | what differs between model families; the loader of Phi-4; a run-time test used by `embedded.py` |
| `scene_lib.py`, `colour_pool.py`, `common.py` | drawing, the 18 colours the letter mapping is chosen from, shared helpers |
| `jobs/` | `bench_flags.sh` (the options of every task), `bench_cell.sh`, `export_benchmark.sh`; Slurm jobs `train`, `bench`, `sft`, `truth`, `general`; `until_done.sh` |
| `data/` | ink tables read by the code, one dev example per task, the format of the benchmark's files (`data/README.md`) |
| `fonts/` | which font files the pictures need (`fonts/README.md`) |
| `reasoning_traces/` | the thinking text of Qwen3.6-27B on the task set of 2026-12-09 (`reasoning_traces/README.md`) |

The Python files are the working code of the project: comments carry the dates of decisions and name scripts of the working
folder (`logs/...`) that are not part of this repository; options of earlier task versions are still in `embedded.py`.

## Earlier results

The sections below were measured with the pipeline and the task sets of 2026-12-09 to 2026-12-13 (thinking budget 1024, other
questions for `compose`, `trail` and `tally`, earlier adapters). Their code, job scripts (`jobs/tasks.sbatch`,
`jobs/thinking.sbatch`) and example items are at commit `0330e0b`; the commands in these sections run there.

### Task set of 2026-12-13 (dev split)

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

### Task set of 2026-12-09, thinking off (dev split)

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

### Thinking with an injected first sentence (task set of 2026-12-09, dev split, 2026-12-12)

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
