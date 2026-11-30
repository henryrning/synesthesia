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

Four tasks, each tested on its own, 400 items per task and split (`benchmark/README.md` has the file format).
The test picture always shows black digits only.

| task | question | chance |
|---|---|---|
| `figure` | which figure do the target digits form: square, triangle, diamond, cross | 25% |
| `odd` | in which quadrant is the single target digit | 25% |
| `count` | how many target digits are there (3 to 8) | 16.7% |
| `path` | start at S and step along the target digits: which exit, A, B or C, is reached | 33.3% |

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
3. **Training**. The adapter is trained so that the black picture gives the wanted tokens (squared error; errors along the
   ink directions are weighted). A keep term holds the tokens of other pictures (photographs, digits in other colours,
   digits whose look is really drawn, coloured shapes) at what the unchanged model gives.
4. **Recipe** (`jobs/train.sbatch`). Rank 32 on attention and feed-forward layers; 4500 steps with weight 1 on the ink
   directions, then 2000 steps with weight 5.

`inject.py` holds two run-time variants used for analysis: adding the look to the image tokens without training
(`SYN_INJECT`), and taking the part along the ink directions from the unchanged encoder (`SYN_PROJECT`).

`vlm.py` holds what differs between model families (Gemma 3, Qwen2.5-VL).

## Measuring

- `embedded.py`: the four tasks on a model, with or without a trained adapter. `bench_table.py` prints one row per task:
  plain, association drawn, target alone, and each trained adapter with its change against plain and a paired 95% interval.
- `look_test.py`: what the model says about the ink on black pictures (three question forms), and whether it treats the
  pattern digits as darker. `looks_table.py` prints one line per run.

## Running

```bash
cp env.example.sh env.sh        # fill in, then:
source env.sh
```

```bash
sbatch jobs/export.sbatch                                            # benchmark pictures (items.jsonl files are in the repository)
T_CONDS="black drawn alone" sbatch --export=ALL jobs/tasks.sbatch     # the unchanged model on the test items
sbatch jobs/directions.sbatch                                        # ink directions for the lightness mapping
S_TAG=_grey sbatch --export=ALL jobs/train.sbatch                    # two-phase training -> adapter_greyW5
T_TAGS=_greyW5 sbatch --export=ALL jobs/tasks.sbatch                 # the trained model on the black test pictures
L_TAG=_greyW5 sbatch --export=ALL jobs/look.sbatch                   # what it says about the ink
LABEL=_v2t python bench_table.py gemma-3-12b-it grey=gemma-3-12b-it__distil_greyW5
```

For the colour mapping: `D_SCHEME=id9_role` for the directions, and
`S_SCHEME=id9_role S_DIR=ink_directions_id9_role.pt S_K=256 S_TAG=_role` for the training.

Dev items are for choosing settings (`T_SPLIT=dev`); test items are for reporting.

## Files

| file | what it is |
|---|---|
| `looks.py` | the digit classes and the mappings |
| `embedded.py` | benchmark items, pictures, export, and running a model on them |
| `ink_directions.py` | directions of the image-token space from which the model reads the ink colour |
| `align_train.py` | training of the vision adapter |
| `inject.py` | run-time variants (analysis) |
| `look_test.py`, `looks_table.py` | what the model says about the ink |
| `bench_table.py` | result tables |
| `role_mapping.py` | the mapping read off the roles of the digits in the item files |
| `vlm.py`, `scene_lib.py`, `common.py` | model families, drawing, shared helpers |
| `jobs/` | Slurm job scripts |
| `benchmark/` | item files and format |
