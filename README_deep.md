# The deep term: the run to make

The deep term is a second target for the training of the vision adapter: after chosen layers of the frozen language model,
its states at the image positions for the black picture must be those of the unchanged model for the picture with the
colours drawn (`README.md`, The method, 6; `align_train.py --deep`). It has not been trained with real weights.

This file is the run that tells whether it does what it is for: on black pictures, more of what the drawn colours give
than the targets in the image tokens reach, with the digits still called black. What has been checked so far is at the
end.

The model is not fixed here: it is the model the runs so far were made with (`MODEL`; the job scripts default to
`unsloth/gemma-3-12b-it`). Whatever of those runs is still there is used and not run again (step 0). The data are those of
`data/` (mapping `id9_basic`; `SYN_SMOOTH=4` in `env.sh`), the dev items for every choice, the test items once at the
end. `deep_test.py` is always called with `--direct`, so that every row is asked in the same way. One GPU that holds the
model with one picture at a time (step 3). The times given below are worked out for Gemma 3 12B from the runs with
Gemma 3 4B, not measured: about a day in all if nothing is there yet.

## Before the steps

```bash
source env.sh
export MODEL=unsloth/gemma-3-12b-it      # the model of the runs so far
F=$(basename $MODEL)                     # its folder under results/
```

A job that runs out of its hour continues where it stopped when it is submitted again. `jobs/until_done.sh` does that
until the job has written its done file (`M_DONE` for `measure.sbatch`, `S_DONE` for `train.sbatch`, `A_DONE` for
`testall.sbatch`), e.g. for step 2:

```bash
M_DONE=$PWD/logs/swap.done M_SCRIPT=deep_test.py M_ARGS="--direct" jobs/until_done.sh $PWD/logs/swap.done $SBATCH_PARTITION 8 jobs/measure.sbatch
```

## Step 0. What is there already?

Looked at before anything is submitted; nothing is run.

```bash
ls results/$F/deep/ results/$F/truth/ results/$F/nullspace/ results/$F/distil/*/training.json
```

| found, for this model with the mapping and the pictures of `data/` | then |
|---|---|
| the tasks on the black and on the drawn pictures, from any earlier run, with `drawn` clearly above `black` | step 1 is not run: its question is answered. The `black` and `drawn` rows that the later tables are set against are written by the job of step 2 |
| the same, with `drawn` not above `black` | the run stops here, as it does for Gemma 3 4B: there is nothing an adapter could gain |
| `results/$F/nullspace/ink_directions_id9_basic.pt` | the ink directions are not computed again |
| a first phase, `results/$F/distil/adapter<tag>L/training.json` | `S_TAG` and `S_K` of step 3 are set to its tag and its number of protected directions (`params` in the file); it is not trained again |
| second phases made from that first phase by `jobs/train.sbatch`: `adapter<tag>T1`, `adapter<tag>T1full` | not trained again; only the second phase with the deep term is trained |
| `results/$F/truth/truth_id9_basic.json`, and the same file under `results/${F}__distil<tag>T1/truth/` | these ink questions are not asked again |

## Step 1. Does the unchanged model use the colours?

Only if step 0 found no answer. About an hour.

```bash
M_SCRIPT=deep_test.py M_ARGS="--direct --only black drawn alone" sbatch --export=ALL jobs/measure.sbatch
python deep_table.py $F
```

- `drawn` is the most an adapter can reach, so the run goes on only if `drawn` is clearly above `black`. The interval of
  a change over the 2000 rows is 2 to 3 points to either side: with a gain of less than about 10 points the second
  phases of step 3 cannot be told apart. Gemma 3 4B stops here (last part of this file).
- A task in which `drawn` is not above `black` cannot show anything. The tasks in which it is are the tasks of the
  comparison in steps 4 and 5: `TASKS="figure path" python deep_table.py $F` prints every table for the tasks named
  (per task the interval is up to 6 points to either side). They are fixed before anything is trained, from this table
  or from the earlier run of step 0; the tables of all five tasks are reported beside them.

## Step 2. How late may the colours come in?

About two hours; three without step 1.

```bash
M_SCRIPT=deep_test.py M_ARGS="--direct" sbatch --export=ALL jobs/measure.sbatch     # black, drawn, alone, and a swap after 0, the last and five layers between; finished rows are skipped
python deep_table.py $F
```

`swap<L>` is the black picture with the drawn picture's states written over its own at the image positions after layer
L of the language model: the model reads the black picture up to layer L and the drawn one from there on. An adapter
that reaches the deep target at layer L exactly gives these states from layer L on (what it gives before that layer is
not fixed by the target). Three things are looked at before the rows are:

- under the table, `first reply token on the options` is close to 1 in every task. Where it is not, the forced choice
  does not read the model's answers in that task;
- in the log of the job, the line `states at the image positions, drawn picture alone against drawn picture with its
  question` is 0 at every layer: the target does not depend on what is asked;
- under the table, `swap0` gives the answer of `drawn` and the swap after the last layer the answer of `black`, in every
  row.

The layers of the deep term are read off the line `of the gain of drawn over black, the share that is left ...`:
**the deepest layer that keeps at least two thirds of the gain, and the measured layer before it** (if that one is layer
0: the deepest layer alone). With 48 layers, shares of 1.00, 0.95, 0.80, 0.41 and 0.10 at the layers 0, 8, 16, 24 and 32
would give `S_DEEP="8 16"`, which stands for the layers in the commands below. If no layer after 0 keeps two thirds, the
layers between are measured (add `--layers 2 4 6` to `M_ARGS`) and the rule is applied again.

The two ink columns of the swap rows show from which layer on the colours are named. Whether there is a layer that keeps
the gain while the ink is still named black belongs in the report: it is the case in which a target inside the language
model can give what a target in the image tokens cannot.

## Step 3. Training: one first phase, three second phases

Only what step 0 did not find. About 4 hours for the first
phase and 4 to 5 for each second phase.

```bash
export S_SCHEME=id9_basic S_K=256 S_TAG=_basic             # or the tag and the directions of the first phase found in step 0
sbatch --export=ALL jobs/train.sbatch                      # ink directions; first phase -> adapter_basicL; the recipe -> adapter_basicT1
# when results/$F/distil/adapter_basicL/training.json exists:
S_FULL=1 sbatch --export=ALL jobs/train.sbatch             # -> adapter_basicT1full
S_DEEP="8 16" sbatch --export=ALL jobs/train.sbatch        # the layers of step 2 -> adapter_basicT1deep8-16
```

| adapter | its second phase aims at | the answers about the ink are guarded by |
|---|---|---|
| `_basicT1`, the recipe | the image tokens of the drawn picture, without their part along the protected ink directions | that part being left out, and the truthfulness term |
| `_basicT1full` | the image tokens of the drawn picture | the truthfulness term |
| `_basicT1deep<layers>` | the language model's states for the drawn picture after these layers | the truthfulness term |

`jobs/train.sbatch` trains only what has no `training.json` yet: with the first phase and the first two second phases
there, the third command is the only training. The three second phases must come from the same `adapter<tag>L`. A job
with `S_FULL` or `S_DEEP` that does not find its `training.json` trains the first phase itself, into the same folder:
submit them after it.

`_basicT1full` and `_basicT1deep` differ in the target only: the keep term, the truthfulness term, the steps and the seed
are the same. This is the comparison the run is made for: the same guard, the target inside the language model instead of
in front of it. With GPU time left, `S_DEEP="16"` (the deepest layer alone) is a fourth second phase worth having.

One picture goes through the model at a time (`S_AT_ONCE`, default 1; the steps are the same whatever it is). For Gemma 3
12B that comes to about 31 GiB by the sum in The method of `README.md`. The log prints the measured peak and the seconds per step at
every save.

## Step 4. The adapters on the dev items

About two hours.

```bash
T="_basicL _basicT1 _basicT1full _basicT1deep8-16"
M_SCRIPT=deep_test.py M_ARGS="--direct --tags $T" sbatch --export=ALL jobs/measure.sbatch
A_SCHEME=id9_basic A_NO_STROOP=1 sbatch --export=ALL jobs/testall.sbatch      # ink questions (truth_test.py): the unchanged model
for t in _basicT1 _basicT1full _basicT1deep8-16; do A_TAG=$t A_SCHEME=id9_basic A_NO_STROOP=1 A_NO_TASKS=1 sbatch --export=ALL jobs/testall.sbatch; done
python deep_table.py $F
VS=_basicT1full python deep_table.py $F; VS=_basicT1 python deep_table.py $F
python truth_table.py
```

What is read, for the tasks fixed before the training:

- the tasks: every adapter's change against `black`, and with `VS=` the change of `_basicT1deep` against each of the
  other two, paired by row;
- the ink: `ink named black` of every adapter beside that of the row `black`, and in `truth_table.py` its `truthful`
  share and its `black pictures` beside the unchanged model's line;
- the last table: what is left, per layer, of the distance between the black and the drawn picture, i.e. whether the deep
  target was reached. The row `swap<L>` of step 2 is the reference for a target reached exactly at layer L.

The deep term does what it is for if `_basicT1deep` is above `black` and above `_basicT1full` in the tasks (both
intervals above 0) and calls the black digits black at least as often as `_basicT1full` does. Level in the tasks and
more often black is a gain as well. Better in one and worse in the other is a trade between the two halves of the
target and is reported as that. `_basicT1` shows what the recipe in use gives on the same rows.

## Step 5. The test items, once

About two hours.

```bash
T="_basicT1 _basicT1full _basicT1deep8-16"
M_SCRIPT=deep_test.py M_ARGS="--direct --split test --only black drawn alone $T --tags $T" sbatch --export=ALL jobs/measure.sbatch
python deep_table.py $F test; VS=_basicT1full python deep_table.py $F test
```

## What comes back

What step 0 found and what was therefore left out; the printed tables of steps 1, 2, 4 and 5,
written into this file and pushed to this branch; from every training log the lines `unit of the miss`,
`unit of the deep miss per layer`, `after training:` and one `saved at step` line; the versions of torch, transformers
and peft. `results/$F/deep/` and the `truth/` folders (not in git, a few MB) are kept: every table is printed from them.

## What has been checked, and what has not

- Every job script above, in this order, with a small Gemma 3 of random weights: the folders and names, a training job
  killed half-way and submitted again, finished phases left alone, the tables.
- The training with the shapes of Gemma 3 4B and random weights: memory and time (table in The method of `README.md`). That a step is
  the same whatever `S_AT_ONCE` is: the gradients of the small random model, one picture at a time against four at once.
- `deep_test.py` and `truth_test.py` with the real Gemma 3 4B: the table below; on 20 rows, `swap0` gave the answer of
  `drawn` and `swap34` that of `black` in every row (largest difference between the scores 0.000), and the question made
  no difference to the states at the image positions (0 at every layer).
- Not yet: any training with real weights, and anything with a model larger than Gemma 3 4B. The deep term and
  `deep_test.py` have only been run with Gemma 3: what they use of `vlm.py` (`states`, `at_layer`, `image_positions`) has
  not been run with the Qwen or Mistral families. `S_K=256` is the value of the other colour mapping, not chosen for
  `id9_basic`. One training seed.
- All of it was run with torch 2.14, transformers 5.20 and peft 0.21; the measuring and training jobs on the small random
  model with transformers 4.57 as well.

## Gemma 3 4B at step 1

`MODEL=unsloth/gemma-3-4b-it`: the unchanged model, all 2000 dev rows, `--direct`; accuracy %.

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
the two colours, whichever digit is asked about). The later steps were therefore not run with Gemma 3 4B. Without
`--direct` its reply mostly starts with a sentence ("Based on the image, ..."): the share of the first token's
probability on the options was about 0 in figure, gap and path, 0.1 to 0.3 in count and 0.99 in inout (40 rows per task).
