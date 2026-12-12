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

<!-- injected first sentence -->

## Injected first sentence

The same items with the thinking started for the model (`embedded.py --thinking --prefill P`, recorded 2026-12-12): the tokens of a first-person sentence are placed right after the opening of the thinking, and the model continues from there. The sentence (`<t>` = the item's target; a letter is written in quotation marks):

> I pick out only the `<t>`s and write down where each of them is, once. Then I answer from these positions, without going over the picture a second time.  
> The `<t>`s are at:

Files `<set>/budget<N>/<task>__<condition>_injected.jsonl`, conditions `black`, `drawn`, `adapter` as above. A row has the fields of a trace row and `given`, the sentence that was placed; `thinking` begins with it. The budget counts the generated tokens only.

Accuracy in percent over the 100 items, default thinking → with the given sentence, and the paired change in points with a 95% bootstrap interval (4000 resamples). Words: mean length of the thinking in words, the given sentence (35 words) included. Closed: share of replies whose thinking was closed by the budget. Copies the grid (`inout5`, `pathopen`): share of thinkings with at least five lines that hold a full row of the grid, that is nine (`inout5`) or seven (`pathopen`) of the picture's symbols written one after the other.

**digits_2kinds, budget 1024**

| task | condition | accuracy | change | words | closed | copies the grid |
|---|---|---|---|---|---|---|
| `figure` | `black` | 44 → 52 | +8.0 [−3.0, +19.0] | 525 → 265 | 99% → 57% |  |
| `figure` | `drawn` | 63 → 60 | −3.0 [−13.0, +7.0] | 505 → 208 | 92% → 42% |  |
| `figure` | `adapter` | 59 → 61 | +2.0 [−10.0, +13.0] | 514 → 223 | 96% → 50% |  |
| `count` | `black` | 95 → 84 | −11.0 [−19.0, −4.0] | 452 → 59 | 91% → 2% |  |
| `count` | `drawn` | 100 → 93 | −7.0 [−12.0, −2.0] | 362 → 57 | 55% → 1% |  |
| `count` | `adapter` | 98 → 91 | −7.0 [−14.0, −1.0] | 416 → 59 | 76% → 2% |  |
| `inout5` | `black` | 95 → 96 | +1.0 [−5.0, +7.0] | 478 → 197 | 95% → 9% | 96% → 16% |
| `inout5` | `drawn` | 100 → 98 | −2.0 [−5.0, +0.0] | 465 → 180 | 93% → 6% | 97% → 10% |
| `inout5` | `adapter` | 96 → 100 | +4.0 [+1.0, +8.0] | 469 → 187 | 97% → 6% | 97% → 13% |
| `pathopen` | `black` | 38 → 36 | −2.0 [−14.0, +10.0] | 524 → 282 | 100% → 84% | 58% → 6% |
| `pathopen` | `drawn` | 55 → 64 | +9.0 [−2.0, +20.0] | 507 → 292 | 100% → 67% | 76% → 18% |
| `pathopen` | `adapter` | 71 → 92 | +21.0 [+12.0, +30.0] | 482 → 327 | 100% → 37% | 97% → 34% |

**digits_2kinds, budget 4096**

| task | condition | accuracy | change | words | closed | copies the grid |
|---|---|---|---|---|---|---|
| `figure` | `black` | 52 → 49 | −3.0 [−14.0, +8.0] | 1825 → 767 | 72% → 50% |  |
| `figure` | `adapter` | 66 → 58 | −8.0 [−20.0, +4.0] | 1598 → 586 | 62% → 43% |  |
| `count` | `black` | 95 → 84 | −11.0 [−19.0, −3.0] | 1312 → 71 | 48% → 2% |  |
| `count` | `adapter` | 99 → 91 | −8.0 [−14.0, −2.0] | 965 → 69 | 24% → 2% |  |
| `inout5` | `black` | 100 → 97 | −3.0 [−7.0, +0.0] | 966 → 251 | 6% → 2% | 97% → 16% |
| `inout5` | `adapter` | 100 → 100 | +0.0 [+0.0, +0.0] | 958 → 198 | 7% → 0% | 99% → 13% |
| `pathopen` | `black` | 40 → 35 | −5.0 [−16.0, +7.0] | 1991 → 925 | 100% → 81% | 80% → 8% |
| `pathopen` | `adapter` | 93 → 96 | +3.0 [−2.0, +8.0] | 1684 → 553 | 68% → 10% | 99% → 39% |

**digits_3kinds, budget 1024**

| task | condition | accuracy | change | words | closed | copies the grid |
|---|---|---|---|---|---|---|
| `figure` | `black` | 49 → 53 | +4.0 [−6.0, +14.0] | 526 → 286 | 100% → 60% |  |
| `figure` | `drawn` | 60 → 58 | −2.0 [−12.0, +9.0] | 507 → 200 | 94% → 44% |  |
| `figure` | `adapter` | 49 → 52 | +3.0 [−8.0, +14.0] | 506 → 259 | 98% → 63% |  |
| `count` | `black` | 91 → 80 | −11.0 [−20.0, −2.0] | 465 → 61 | 95% → 3% |  |
| `count` | `drawn` | 99 → 92 | −7.0 [−13.0, −2.0] | 406 → 55 | 74% → 0% |  |
| `count` | `adapter` | 98 → 86 | −12.0 [−20.0, −5.0] | 434 → 58 | 89% → 1% |  |
| `inout5` | `black` | 79 → 81 | +2.0 [−9.0, +13.0] | 473 → 285 | 100% → 30% | 91% → 42% |
| `inout5` | `drawn` | 80 → 93 | +13.0 [+4.0, +22.0] | 449 → 238 | 96% → 21% | 78% → 21% |
| `inout5` | `adapter` | 79 → 83 | +4.0 [−6.0, +14.0] | 467 → 271 | 100% → 31% | 92% → 33% |
| `pathopen` | `black` | 42 → 36 | −6.0 [−19.0, +7.0] | 506 → 273 | 100% → 81% | 56% → 2% |
| `pathopen` | `drawn` | 60 → 69 | +9.0 [−2.0, +20.0] | 482 → 339 | 100% → 69% | 85% → 32% |
| `pathopen` | `adapter` | 61 → 75 | +14.0 [+2.0, +26.0] | 462 → 332 | 100% → 49% | 97% → 38% |

**digits_4kinds, budget 1024**

| task | condition | accuracy | change | words | closed | copies the grid |
|---|---|---|---|---|---|---|
| `figure` | `black` | 43 → 52 | +9.0 [+0.0, +18.0] | 523 → 348 | 98% → 71% |  |
| `figure` | `drawn` | 54 → 59 | +5.0 [−7.0, +17.0] | 514 → 244 | 93% → 52% |  |
| `figure` | `adapter` | 52 → 46 | −6.0 [−16.0, +4.0] | 518 → 311 | 100% → 66% |  |
| `count` | `black` | 87 → 73 | −14.0 [−25.0, −3.0] | 476 → 65 | 99% → 4% |  |
| `count` | `drawn` | 98 → 85 | −13.0 [−21.0, −6.0] | 439 → 56 | 88% → 0% |  |
| `count` | `adapter` | 93 → 78 | −15.0 [−25.0, −5.0] | 453 → 60 | 94% → 2% |  |
| `inout5` | `black` | 81 → 81 | +0.0 [−10.0, +11.0] | 464 → 306 | 100% → 41% | 97% → 43% |
| `inout5` | `drawn` | 67 → 88 | +21.0 [+11.0, +32.0] | 453 → 285 | 99% → 40% | 78% → 41% |
| `inout5` | `adapter` | 73 → 87 | +14.0 [+5.0, +24.0] | 456 → 317 | 99% → 43% | 91% → 50% |
| `pathopen` | `black` | 34 → 31 | −3.0 [−14.0, +8.0] | 498 → 270 | 100% → 83% | 48% → 1% |
| `pathopen` | `drawn` | 62 → 76 | +14.0 [+5.0, +23.0] | 471 → 342 | 100% → 62% | 91% → 37% |
| `pathopen` | `adapter` | 58 → 82 | +24.0 [+13.0, +36.0] | 467 → 362 | 100% → 51% | 98% → 41% |

**letters_2kinds, budget 1024**

| task | condition | accuracy | change | words | closed | copies the grid |
|---|---|---|---|---|---|---|
| `figure` | `black` | 30 → 22 | −8.0 [−18.0, +2.0] | 533 → 268 | 100% → 70% |  |
| `figure` | `drawn` | 59 → 59 | +0.0 [−11.0, +11.0] | 489 → 194 | 94% → 33% |  |
| `figure` | `adapter` | 49 → 45 | −4.0 [−15.0, +7.0] | 497 → 256 | 96% → 52% |  |
| `count` | `black` | 52 → 41 | −11.0 [−19.0, −4.0] | 474 → 111 | 90% → 26% |  |
| `count` | `drawn` | 98 → 86 | −12.0 [−19.0, −6.0] | 375 → 62 | 57% → 3% |  |
| `count` | `adapter` | 85 → 74 | −11.0 [−18.0, −5.0] | 430 → 80 | 82% → 9% |  |
| `inout5` | `black` | 49 → 54 | +5.0 [−2.0, +13.0] | 543 → 295 | 100% → 40% | 90% → 27% |
| `inout5` | `drawn` | 95 → 97 | +2.0 [−3.0, +8.0] | 506 → 214 | 87% → 8% | 90% → 15% |
| `inout5` | `adapter` | 82 → 87 | +5.0 [−2.0, +12.0] | 529 → 265 | 96% → 24% | 100% → 22% |
| `pathopen` | `black` | 33 → 34 | +1.0 [−12.0, +14.0] | 618 → 290 | 100% → 83% | 50% → 3% |
| `pathopen` | `drawn` | 61 → 74 | +13.0 [+3.0, +23.0] | 553 → 327 | 100% → 55% | 83% → 22% |
| `pathopen` | `adapter` | 56 → 68 | +12.0 [+1.0, +23.0] | 546 → 350 | 100% → 64% | 94% → 35% |

<!-- end of the injected first sentence -->
