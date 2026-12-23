#!/bin/bash
# bench_cell.sh <model id> <task> <digits|letters> <easy|hard> [kind] [adapter tag]
# ONE cell of the benchmark: one model on the 150 black pictures of one group (jobs/bench_flags.sh). Plain bash: runs inside a Slurm job or
# on any machine with a GPU. The reply is generated; right or wrong is read from it (bench_gain5.py). Result file:
#   results/<model>[__distil<tag>]/embedded/<task ...><label>_s48.jsonl      one row per item, appended batch by batch
# A cell that was cut continues from its rows when the command is given again; a finished cell has the marker results/done/<name>.
#   kind  base (default)   the unchanged model, its own thinking                                              label _v<n><e|h>8k
#         ours <tag>       with the synesthesia adapter results/<model>/distil/adapter<tag> (align_train.py)   label _b<n><e|h>8k
#         hint             the unchanged model with the association in words before the question
#                          (embedded.py --preface item, colour_text.py)                                        label _p<n><e|h>8k
#         sft <tag>        with a task fine-tuned adapter (task_ft.py), direct answer: thinking off            label _f<n><e|h>
#   <n> = 3 figure, path; 4 compose, trail; 5 tally (bench_flags.sh).
# Thinking cells: the model's own thinking (SYN_THINK=1), greedy decoding, generated in pieces of 2,048 new tokens up to a limit of
# 8,192 (--grow 2048 --grow_caps 8192); a thinking that has not ended at the limit is closed there and the model answers.
# InternVL3.5 (both sizes) runs with --loop_fill: a row whose last tokens repeat exactly (at least 4 periods, at least 512 tokens) is
# not generated further and is closed like a row at the limit.
#   BS     rows of a batch (default 32 for Qwen3.6-27B on one 141-GB card, 100 for the models of 2 to 8 B parameters)
#   DRY    1: print the options of embedded.py for this cell and stop
#   AGAIN  1: the answers of the finished cell are generated again to the model's own end token (--answer_again; label ...a).
#          Used for InternVL3.5-2B, whose first answer line often goes on thinking (read with bench_gain5a.py).
cd "$(dirname "$0")/.." || exit 1
source env.sh; source jobs/bench_flags.sh
M=$1; T=$2; S=$3; L=$4; K=${5:-base}; TAG=${6:-}
bench_flags $T $S $L || exit 1
case $K in base) C=v;; ours) C=b;; hint) C=p;; sft) C=f;; *) echo "kind: base | ours | hint | sft"; exit 1;; esac
{ [ $K = ours ] || [ $K = sft ]; } && [ -z "$TAG" ] && { echo "kind $K needs the adapter's tag"; exit 1; }
LB=_$C$BV${L:0:1}; [ $K = sft ] || LB=${LB}8k
case $M in *Qwen3.6-27B) BS=${BS:-32};; *) BS=${BS:-100};; esac
export SYN_SMOOTH=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset SYN_FONT SYN_ADAPTER SYN_TAG SYN_SPLIT SYN_INJECT SYN_EAGER SYN_SOFT_TOKENS SYN_THINK
[ -n "$TAG" ] && export SYN_ADAPTER=$PWD/results/${M##*/}/distil/adapter$TAG SYN_TAG=distil$TAG
GROW="--grow 2048 --grow_caps 8192"
case $M in *InternVL3_5*) GROW="$GROW --loop_fill";; esac          # InternVL3.5: a thinking that repeats itself exactly is closed early
if [ $K = sft ]; then X=""; NEW=24; else export SYN_THINK=1; X="$GROW"; NEW=8192; fi
[ $K = hint ] && X="$X --preface item"
if [ "${AGAIN:-}" = 1 ]; then X="${X/$GROW/} --answer_again $LB"; LB=${LB}a; fi
ARGS="--model $M $BA $X $BSA --label $LB --symbols 48 --answer_only --colour black --skip 0 --first 150 --max_new_tokens $NEW --batch_size $BS"
[ -n "${DRY:-}" ] && { echo "$ARGS"; exit 0; }          # DRY=1: print the options of embedded.py and stop
name=${LB}_${M##*/}_${T}${TAG}_${S}_$L; mkdir -p results/done
[ -f results/done/$name ] && { echo "$name: done before"; exit 0; }
$PY embedded.py $ARGS && touch results/done/$name
