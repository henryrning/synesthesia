# Baseline: the association given in words (textual colour prompting)

Can a model use grapheme-colour associations when it is only **told** them? The unchanged model gets the black test picture and
the unchanged question; before the question stands the mapping, written out. Nothing is trained and nothing else of the request
changes: one user message (picture, then text), no system prompt, thinking on, the same budgets, the same scoring.

```
[picture]
Imagine that each digit has a consistent associated color. Associate 2 with brown, 6 with gray, and 8 with orange. Use these associations to help you solve the following visual task.

The image shows a grid of small symbols, 6s, 8s and 2s. ... Which row has the most 6s? ... Reply with the answer only, without any explanation.
```

The sentences name symbols and colours only: no target, no place, no step of a solution (this is not the injected first sentence
of the thinking, `--prefill`). The colours are those of the mappings in `looks.py` (`id9_basic`, `let14_syn`); a letter is written
in quotation marks, as in the questions. `colour_text.py` builds the text:

| `--preface` | text |
|---|---|
| `item` | the symbols that stand in the item's picture, in ascending order (letters: by the alphabet), whatever their role |
| `all` | the same sentences with every symbol of the mapping (9 digits; 17 letters): one text for all items of a symbol set |
| `black` | `item` after "All symbols in the image are printed in black." (says more than the mapping; not run) |
| `same` | `item` with one colour, red, for every symbol: the wording without an association (a control; not run) |

## Running it

```bash
# the dev items (generator seed 1) with the model's thinking on; the result files carry the label _think4096_preface-item
T_PREFACE=item T_BUDGET=4096 T_CONDS=black MODEL=Qwen/Qwen3.6-27B sbatch jobs/thinking.sbatch
LABEL=_think4096_preface-item python free_read.py Qwen3.6-27B

# one task on its own
python embedded.py --model Qwen/Qwen3.6-27B --task tally --grid 7 --set digits9 --n_items 200 --seed 1 --symbols 48 --first 100 --answer_only --thinking --max_new_tokens 4096 --preface item --label _think4096_preface-item
```

In a runner of one's own (the published benchmark stores every item's symbols), the text of the request is
`colour_text.with_preface("item", symbol_set, [the symbols of the picture], question)`; the reference is the same run without it.

## Choice of the form (dev)

Qwen3.5-9B, thinking budget 4096, the first 100 dev items of nine groups (digits: five tasks, letters: four), accuracy in percent,
mean of the groups:

| black | preface `item` | preface `all` | colours drawn | adapter |
|---|---|---|---|---|
| 43.2 | 42.9 (−0.3 [−3.2, +2.6]) | 42.4 (−0.8 [−3.6, +2.0]) | 63.4 | 70.0 |

`item` was taken to the test (the rule, set before the runs: of `item` and `all` the higher mean; a tie goes to `item`).

## Test split (3,000 items, 2026-12-19)

Run with a runner for the published benchmark that asks a vLLM server (not part of this branch); the request is the one shown above.

Accuracy over all items in percent; in brackets the change against black in points with a paired 95% interval (items resampled).

| model | budget | black | preface `item` | colours drawn | adapter |
|---|---|---|---|---|---|
| Qwen3.5-9B | 1024 | 19.4 | 18.3 (−1.1 [−2.6, +0.3]) | 33.7 | 35.8 |
| Qwen3.5-9B | 4096 | 24.0 | 22.1 (−1.8 [−3.4, −0.2]) | 55.5 | 70.6 |
| Qwen3.5-9B | 8192 | 25.7 | 24.0 (−1.6 [−3.3, +0.1]) | 59.3 | 75.0 |
| Qwen3.5-4B | 1024 | 23.0 | 23.4 (+0.4 [−1.3, +2.1]) | 34.1 | 36.4 |
| Qwen3.5-4B | 4096 | 28.1 | 28.3 (+0.2 [−1.6, +2.0]) | 54.7 | 65.0 |
| Qwen3.5-4B | 8192 | 27.9 | 30.2 (+2.3 [+0.5, +4.1]) | 61.6 | 72.4 |

- The model reads the mapping: 29% to 53% of the thinkings name one of the given colour words (without the preface: 0%).
- The thinking does not get shorter: share of thinkings ended by the budget and generated tokens are those of the black column
  (Qwen3.5-9B, budget 4096: 97%, about 4,050 tokens; with the adapter 69%).
- Single groups move: Qwen3.5-9B at budget 4096 loses 16 (easy) and 27 (hard) points on `trail` with digits and gains 7 on `compose`
  with digits; the intervals of the other groups hold 0.

## Not run

Qwen3.6-27B: its weights (52 GiB) do not fit the two 40 GB GPUs of the machine these runs were made on beside the other users' jobs.
The black column must come from the same runner and the same items as the column with the preface, so that the change is a paired one.
