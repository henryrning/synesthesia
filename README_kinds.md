# Background of more than one kind of digit (`embedded.py --kinds`): the run to make

Until now every picture has one kind of background digit (eight 9s among forty 2s). With `--kinds K` the background of the same
item holds K kinds (eight 9s among 2s, 4s and 6s). The question of this run:

**Does the trained adapter still raise the score on the black pictures when the background is mixed?**

It is asked for K = 2, 3 and 4, each run once. Nothing else is new here: the four tasks, the items and the judging are those of the
form in use since 2026-12-08 (`data/tasks_free/README.md`). Levels of difficulty are not set yet; they wait for this result.

![one to four kinds](data/tasks_free/examples_digits_kinds.png)

## What changes and what does not

The items are the same ones: same seed, same places of all digits, same target digits at the same places, same answer.
Only the digit standing at each background place changes.

| | one kind (as before) | `--kinds K`, K = 2, 3 or 4 |
|---|---|---|
| background digits | the item's background digit | that digit and K − 1 further digits, in equal shares (to within one), at places drawn from the item's number |
| the further digits | | digits of the class of the item's background digit (`looks.py`: pattern 3 7 1 9, background 5 2 8 4 6), never the target. Only when the class has none left, a digit of the other class: this happens for `pattern/pattern` items at K = 4 and nowhere else. The digits of K = 2 are the first two of K = 3, and those the first three of K = 4 |
| question | Most of them are 2s and some are 9s. | Most of them are 2s, 4s and 6s and some are 9s. (path: "a grid of small symbols, 9s, 2s, 4s and 6s") |
| picture with the colours drawn | two colours | K + 1 colours: every digit in its own (`id9_basic`) |
| picture with the targets alone | | the same picture as with one kind; only the question differs |
| result files | `<name>_fd_s48.jsonl` | `<name>_kinds<K>..._fd_s48.jsonl` (`_kinds<K>` stands before the scheme) |
| rows of item and result files | `distractor` | `distractor` (the item's own background digit) and `distractors` (all K, the own one first) |

With one kind (`--kinds 1`, the default) nothing changes: see "Checked" below. Letters and the `shift` task have no `--kinds`.

One item of every task with three kinds, in the three versions of its picture:

![three kinds](data/tasks_free/examples_digits_kinds3.png)

**What the adapter saw in training.** Its training scenes hold one to four kinds of digit, drawn from all nine
(`align_train.scene`). Of the 26,000 scenes of `data/train/pairs.jsonl`, 4,292 / 8,816 / 8,680 / 4,212 hold 1 / 2 / 3 / 4 kinds.
A test picture holds K + 1 kinds, the target included. So K = 2 and K = 3 lie inside what training showed, and K = 4 (five kinds
in one picture) lies outside it.

## The wording of the question: for the collaborator to settle

The pictures are fixed by this change; the wording is a first proposal. As it stands, the sentence of one kind is kept and every
background digit is named in it:

| task | one kind | three kinds |
|---|---|---|
| figure | Most of them are 2s and some are 9s. What shape do the 9s form? | Most of them are 2s, 6s and 5s and some are 9s. What shape do the 9s form? |
| count | Most of them are 2s and a few are 7s. How many 7s are there? | Most of them are 2s, 6s and 5s and a few are 7s. How many 7s are there? |
| inout5 | Most of them are 5s and some are 8s. The 8s form the outline of a square, ... | Most of them are 5s, 2s and 4s and some are 8s. The 8s form the outline of a square, ... |
| pathopen | a grid of small symbols, 4s and 7s. ... step only along 4s | a grid of small symbols, 4s, 7s, 3s and 9s. ... step only along 4s |

Whoever runs the models decides whether this stays (naming the background digits, or a sentence that names the target only, or
another one). It is set in one place, `ask()` of `embedded.py`. Two things keep the numbers comparable:

- at a given K the black pictures, the pictures with the colours drawn, the targets alone and every adapter get the same wording;
- finished items are skipped, so replies to an earlier wording stay in the result files: after a change of the wording delete the
  `*_kinds<K>*` files in `results/<model>/embedded/` and `results/<model>__distil<tag>/embedded/` before the run is made again.

The wording in use is reported with the numbers.

## The run

Model and adapters are the ones of the runs with one kind (`MODEL`, `T_TAGS`, `T_FROM` of `jobs/tasks_free.sbatch`); `dev` items.
The examples below use the default model, Qwen3.6-27B; `<tag>` is the tag of an adapter under `results/Qwen3.6-27B/distil/`.

**Step 0. One kind**, the first row of every task in the table below. Finished items are skipped, so this only runs what is
missing (the adapters on the black pictures, if they have not been run in the free-response form yet):

```bash
T_CONDS="black drawn alone" T_TAGS="<tag>" sbatch --export=ALL jobs/tasks_free.sbatch
LABEL=_fd python free_read.py Qwen3.6-27B adapter=Qwen3.6-27B__distil<tag>
```

**Step 1. Two, three and four kinds**, each run once: the unchanged model on the black pictures, with the colours drawn and with
the targets alone, and each adapter on the black pictures.

```bash
for k in 2 3 4; do T_KINDS=$k T_CONDS="black drawn alone" T_TAGS="<tag>" sbatch --export=ALL jobs/tasks_free.sbatch; done
for k in 2 3 4; do KINDS=$k LABEL=_fd python free_read.py Qwen3.6-27B adapter=Qwen3.6-27B__distil<tag>; done
```

The three jobs write to different files (`..._kinds2...`, `..._kinds3...`, `..._kinds4...`), so they can run side by side or one
after the other. One job is 200 items per task and condition, at most 24 new tokens each. A job that runs out of its hour is
submitted again and continues where it stopped (`jobs/until_done.sh` with `T_DONE`).

## What to report

Per task, the numbers `free_read.py` prints: accuracy on the black pictures, with the colours drawn, with the targets alone, and of
each adapter on the black pictures with its change against black and the paired 95% interval.

| task | kinds | black | colours drawn | targets alone | adapter | adapter − black [95% interval] |
|---|---|---|---|---|---|---|
| figure | 1 | | | | | |
| figure | 2 | | | | | |
| figure | 3 | | | | | |
| figure | 4 | | | | | |
| count | 1 | | | | | |
| count | 2 | | | | | |
| count | 3 | | | | | |
| count | 4 | | | | | |
| inout5 | 1 | | | | | |
| inout5 | 2 | | | | | |
| inout5 | 3 | | | | | |
| inout5 | 4 | | | | | |
| pathopen | 1 | | | | | |
| pathopen | 2 | | | | | |
| pathopen | 3 | | | | | |
| pathopen | 4 | | | | | |

How the rows are read:

- **adapter − black above zero at 2, 3 and 4 kinds, interval clear of zero**: the gain holds with a mixed background.
- **gain at 2 and 3 kinds, none at 4**: four kinds make five kinds of digit in a picture, one more than any training scene holds.
  The loss then points to the number of kinds in training, not to mixed backgrounds as such.
- **gain at 1 kind, none from 2 kinds on, while "colours drawn" stays high**: colours would still help, and the adapter does not
  supply them here. With one kind the targets are the few symbols that differ from the rest; with more kinds they have to be told
  by which digit they are.
- **"colours drawn" itself falls towards "black"**: drawing the association no longer helps the unchanged model at that K, so this
  form of the task is not one the benchmark keeps (the rule of the main README: a task belongs in the benchmark if drawing the
  association clearly helps the unchanged model).

The filled table goes into this file, pushed to this branch.

## Checked

On the dev items written by `embedded.py --model export` (no model was run for this; the run of a model with `--kinds` has not been
made here):

| check | result |
|---|---|
| **one kind is unchanged**: rows of `items.jsonl` and black pictures written by the changed code against those written by the code of `main` (48ebd92), all 200 items of every task | equal: rows 200/200 and black pictures 200/200 for figure, count, inout and path (path also with the colours drawn and with the targets alone, 200/200). No row has a field `distractors` |
| the examples stored in `data/tasks_free/digits/` against the ones written now | rows equal for all 18 items; pictures equal (black, colours drawn, targets alone) for the 15 items of figure, count and inout. The 3 path pictures differ in 475 pixels, all inside the letters S, A, B, C (the letters come out a little differently with the Pillow of this machine, 13.0.0); the digits are the same |
| K = 2, 3, 4 against one kind, 200 items of every task: places of all digits; which places hold a target; every field but `symbols`, `question`, `distractors` | equal, 200/200 for every task and K |
| the digits in the picture are the ones of `distractors`; the item's own digit comes first; the target is not among them; shares equal to within one; the question names them | 200/200 for every task and K |
| the digits of K = 2 are the first two of K = 3, those the first three of K = 4 | 200/200 for every task |
| class of the further digits | K = 2 and 3: all of the class of the item's background digit. K = 4: one digit of the other class in the 20 `pattern/pattern` items of each task, none elsewhere |
| every digit cut out of the picture at its place is the tile of that digit: black pictures at K = 2, 3, 4, and in its own colour in the pictures with the colours drawn at K = 3 | figure 9,458 of 9,458 digits, count 9,391 of 9,391, inout 16,200 of 16,200, path 9,800 of 9,800 (figure and count: `symbols` keeps a place to one decimal, so the drawn place may lie one pixel beside it) |
| picture with the targets alone at K = 3 against the one at K = 1 | the same picture, 200/200 for every task |
| `KINDS=3 free_read.py` finds the files that `embedded.py --kinds 3` names (black, drawn, alone, adapter), tried with made-up replies | all four tasks read |

The path pictures of `data/tasks_free/digits_kinds3/` were drawn on this machine, so their letters S, A, B, C can differ by a few
pixels from the ones a run on the cluster draws.

## Files

| file | change |
|---|---|
| `embedded.py` | `--kinds`; `distractors` in the rows; `_kinds<K>` in the file names |
| `free_read.py` | `KINDS=<K>` reads the files of a run with `--kinds K` |
| `jobs/tasks_free.sbatch` | `T_KINDS` |
| `data/tasks_free/examples_digits_kinds.png` | one item per task, its black picture with 1, 2, 3 and 4 kinds |
| `data/tasks_free/examples_digits_kinds3.png`, `data/tasks_free/digits_kinds3/` | one item per answer of every task with three kinds, in the three picture versions (the items of `data/tasks_free/digits/`) |
