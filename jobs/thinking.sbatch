#!/bin/bash
# The tasks with the model's own thinking left on (README.md, "The current task set"), on the first T_N dev
# items. Every reply is generated; its answer is the text after the thinking, judged by free_read.py. Finished items are
# skipped, so the job can be submitted again.
#   MODEL      model id (default Qwen/Qwen3.6-27B; a model whose chat template has the thinking switch)
#   T_BUDGET   thinking budget in new tokens (default 1024): a thinking that has not ended by then is closed there and the model
#              gives its answer (up to 24 more tokens); the saved reply marks this with [budget]
#   T_PREFILL  P = the thinking is started with the sentence that opens the list of the target's positions (embedded.py PREFILLS);
#              Q = P naming the symbols the question asks about (compose, trail; P for the other tasks);
#              inuse = the opening in use per task: P for figure, path and compose, Q for trail, none for tally;
#              empty (default) = the model's own thinking
#   T_PREFACE  item | all | black | same: the mapping in words before the question (embedded.py --preface, colour_text.py, README_preface.md);
#              the label then ends with _preface-<T_PREFACE>
#   T_SET      digits9 (default) or letters
#   T_TASKS    which tasks (default: figure path compose trail tally; the earlier set: count inout5 pathopen).
#              trail has no letter version and is left out with T_SET=letters
#   T_CONDS    for the unchanged model: black (the test pictures), drawn (T_SCHEME drawn)
#   T_TAGS     trained vision adapters (tags under results/<T_FROM>/distil/), each tested on the black pictures
#   T_N        the first T_N items of the dev set (default 100)          T_BATCH  batch size (default 16)
#   T_DONE     a file written when everything has run
# Result files carry the label _think<T_BUDGET><T_PREFILL>, e.g. LABEL=_think1024P python free_read.py Qwen3.6-27B
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd ${SYN_ROOT:-$SLURM_SUBMIT_DIR}
source env.sh
export SYN_SMOOTH=4
MODEL=${MODEL:-Qwen/Qwen3.6-27B}
SET=${T_SET:-digits9}
B=${T_BUDGET:-1024}
A=$PWD/results/${T_FROM:-${MODEL##*/}}/distil
[ $SET = letters ] && { N=264; CUE=${T_SCHEME:-let14_syn}; } || { N=200; CUE=${T_SCHEME:-id9_basic}; }
for task in ${T_TASKS:-figure path compose trail tally}; do
  [ $task = trail ] && [ $SET = letters ] && continue
  F=$T_PREFILL
  [ "$F" = inuse ] && case $task in trail) F=Q;; tally) F=;; *) F=P;; esac
  case $task in
    figure)   G="--open --figures square triangle diamond cross circle rectangle --figure_variants rectangle=r31 diamond=dfill13 --figures_name 6h";;
    path)     G="--task path --grid 7";;
    compose)  G="--task compose --grid 9";;
    trail)    G="--task trail --grid 9";;
    tally)    G="--task tally --grid 7";;
    count)    G="--task count";;
    inout5)   G="--task inout --grid 9 --inout_sides";;
    pathopen) G="--task path --grid 7 --no_dead_ends";;
  esac
  G="$G --set $SET --n_items $N --seed 1 --symbols 48 --answer_only --thinking --max_new_tokens $B --first ${T_N:-100} --batch_size ${T_BATCH:-16}"
  G="$G --label _think$B$T_PREFILL${T_PREFACE:+_preface-$T_PREFACE} ${T_PREFACE:+--preface $T_PREFACE} ${F:+--prefill $F}"
  for c in ${T_CONDS:-black}; do
    case $c in black) X="";; drawn) X="--schemes $CUE";; esac
    $PY embedded.py --model $MODEL $G $X
  done
  for t in $T_TAGS; do
    SYN_ADAPTER=$A/adapter$t SYN_TAG=distil$t $PY embedded.py --model $MODEL $G
  done
done
[ -z "$T_DONE" ] || touch $T_DONE
