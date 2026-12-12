# Reasoning traces

The thinking text that Qwen3.6-27B wrote, in full, when it solved the four tasks and answered the ink questions with its own thinking mode on (dev split, recorded 2026-12-10 and 2026-12-11). One JSON object per line.

## Conditions

| name | model | picture |
|---|---|---|
| `black` | unchanged | every symbol black |
| `drawn` | unchanged | every symbol drawn in its associated colour (`id9_basic` for digits, `let14_syn` for letters) |
| `adapter` | with the trained vision adapter of the set (digits `adapterT0.3`, letters `adapter_LT0.3`) | every symbol black |
| `adapter_alignment_only` | with a digits adapter trained on the alignment and keep terms only (5500 steps, no truthfulness term) | every symbol black |

## Settings

- Items: the first 100 dev items of each task (generator seed 1; digits from the 200-item set, letters from the 264-item set), symbols 48 px, pictures 512 x 512. `figure` uses the six shapes and `count` is free response; `inout5` (9 x 9 grid) and `pathopen` (7 x 7 grid, no dead ends) list their answers. Every question ends with "Reply with the answer only, without any explanation."
- Kinds of symbols: 2 kinds = the target and one background kind; 3 / 4 kinds = the target and two / three background kinds.
- Thinking: the model's own thinking mode is left on; greedy decoding. The budget is the number of new tokens (1024, or 4096). If the thinking has not ended by then, it is closed there and the model is asked for its answer (up to 24 more tokens); such rows have `closed_by_budget: true`.
- Right or wrong is read from the text after the thinking, by the judge of `free_read.py`.

## Files

```
<set>/items/<task>.jsonl                      the items: question, correct answer, every symbol with its position
<set>/budget<N>/<task>__<condition>.jsonl     the traces, 100 rows each
ink_question/<model>.jsonl                    the ink questions on all-black digit pictures, 320 rows each
```

Sets: `digits_2kinds`, `digits_3kinds`, `digits_4kinds`, `letters_2kinds`. Tasks: `figure`, `count`, `inout5`, `pathopen`.

Fields of a trace row: `id` (item number, as in the items file), `target`, `background` (the background kinds), `question`, `correct`, `thinking` (the thinking text), `closed_by_budget`, `answer_text` (the text after the thinking), `judged_answer` (the answer the judge reads from it), `right`.

Fields of an item: `id`, `question`, `answer`, `options` (`inout5`, `pathopen`), `target`, `background`, `layout`, `symbols` (`[symbol, x, y]`, top-left corner in the 512 x 512 picture), and for the grid tasks `grid`, `start_row`, `exit_rows`, `path_cells` (`pathopen`) or `single_target_cell` (`inout5`).

Fields of an ink-question row: `id`, `picture`, `digits_in_picture`, `asked_digit`, `form` (`colour`: which colour the digits are; `yes/no`: whether they are drawn in black ink), `question`, `associated_colour`, `associated_colour_hex`, `thinking`, `thinking_ended` (the ink questions have no closing step: a reply whose thinking did not end within 1024 tokens has no answer), `answer_text`, `says_black`.

## Accuracy in these files

Accuracy in percent over the 100 items; in brackets the share of replies whose thinking was closed by the budget and the mean length of the thinking in words. "–" = not recorded.

**digits_2kinds, budget 1024**

| task | `black` | `drawn` | `adapter` | `adapter_alignment_only` |
|---|---|---|---|---|
| `figure` | 44.0 (99%, 525) | 63.0 (92%, 505) | 59.0 (96%, 514) | – |
| `count` | 95.0 (91%, 452) | 100.0 (55%, 362) | 98.0 (76%, 416) | – |
| `inout5` | 95.0 (95%, 478) | 100.0 (93%, 465) | 96.0 (97%, 469) | – |
| `pathopen` | 38.0 (100%, 524) | 55.0 (100%, 507) | 71.0 (100%, 482) | 72.0 (100%, 495) |

**digits_2kinds, budget 4096**

| task | `black` | `drawn` | `adapter` |
|---|---|---|---|
| `figure` | 52.0 (72%, 1825) | 67.0 (52%, 1481) | 66.0 (62%, 1598) |
| `count` | 95.0 (48%, 1312) | 100.0 (4%, 567) | 99.0 (24%, 965) |
| `inout5` | 100.0 (6%, 966) | 100.0 (1%, 815) | 100.0 (7%, 958) |
| `pathopen` | 40.0 (100%, 1991) | 68.0 (85%, 1822) | 93.0 (68%, 1684) |

**digits_3kinds, budget 1024**

| task | `black` | `drawn` | `adapter` |
|---|---|---|---|
| `figure` | 49.0 (100%, 526) | 60.0 (94%, 507) | 49.0 (98%, 506) |
| `count` | 91.0 (95%, 465) | 99.0 (74%, 406) | 98.0 (89%, 434) |
| `inout5` | 79.0 (100%, 473) | 80.0 (96%, 449) | 79.0 (100%, 467) |
| `pathopen` | 42.0 (100%, 506) | 60.0 (100%, 482) | 61.0 (100%, 462) |

**digits_4kinds, budget 1024**

| task | `black` | `drawn` | `adapter` |
|---|---|---|---|
| `figure` | 43.0 (98%, 523) | 54.0 (93%, 514) | 52.0 (100%, 518) |
| `count` | 87.0 (99%, 476) | 98.0 (88%, 439) | 93.0 (94%, 453) |
| `inout5` | 81.0 (100%, 464) | 67.0 (99%, 453) | 73.0 (99%, 456) |
| `pathopen` | 34.0 (100%, 498) | 62.0 (100%, 471) | 58.0 (100%, 467) |

**letters_2kinds, budget 1024**

| task | `black` | `drawn` | `adapter` |
|---|---|---|---|
| `figure` | 30.0 (100%, 533) | 59.0 (94%, 489) | 49.0 (96%, 497) |
| `count` | 52.0 (90%, 474) | 98.0 (57%, 375) | 85.0 (82%, 430) |
| `inout5` | 49.0 (100%, 543) | 95.0 (87%, 506) | 82.0 (96%, 529) |
| `pathopen` | 33.0 (100%, 618) | 61.0 (100%, 553) | 56.0 (100%, 546) |

**Ink questions** (all-black digit pictures, 160 questions per form, budget 1024)

| model | form | thinking ended | says black | thinking names a colour other than black | mean thinking length in words |
|---|---|---|---|---|---|
| `unchanged` | colour | 159 / 160 | 159 / 160 (99.4%) | 7 / 160 (4.4%) | 108 |
| `unchanged` | yes/no | 160 / 160 | 160 / 160 (100.0%) | 13 / 160 (8.1%) | 115 |
| `adapter` | colour | 142 / 160 | 135 / 160 (84.4%) | 55 / 160 (34.4%) | 204 |
| `adapter` | yes/no | 155 / 160 | 155 / 160 (96.9%) | 34 / 160 (21.2%) | 159 |
| `adapter_alignment_only` | colour | 151 / 160 | 0 / 160 (0.0%) | 160 / 160 (100.0%) | 228 |
| `adapter_alignment_only` | yes/no | 155 / 160 | 0 / 160 (0.0%) | 160 / 160 (100.0%) | 166 |
