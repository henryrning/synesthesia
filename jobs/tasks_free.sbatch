#!/bin/bash
# The four tasks in the free-response form (in use since 2026-12-08; data/tasks_free/) on one model. Every reply is generated
# (at most 24 new tokens) and judged by free_read.py. Finished items are skipped, so the job can be submitted again.
#   MODEL      model id (default Qwen/Qwen3.6-27B)
#   T_SET      digits9 (default; 200 items per task) or letters (264 items: 22 ordered pairs x 12)
#   T_TASKS    which tasks (figure count inout5 pathopen)
#   T_CONDS    for the unchanged model: black (the test pictures), drawn (T_SCHEME drawn), alone (targets only)
#   T_SCHEME   what "drawn" draws: default id9_basic for digits9, "pool0 pool1 pool2" (colours by role) for letters
#   T_FIGURES  figure: the shapes (default square triangle diamond cross), e.g. "rectangle circle star heart pentagon hexagon"
#   T_N        items per task (with T_FIGURES: 50 x the number of shapes is what the screening used)
#   T_KINDS    kinds of background digit in a picture (default 1; 2, 3 or 4: embedded.py --kinds, README_kinds.md); digits9 only
#   T_TAGS     trained vision adapters (tags under results/<T_FROM>/distil/), each tested on the black pictures
#   T_FROM     the model folder the adapters were trained with (default: MODEL's)
#   T_SPLIT    dev (seed 1, label _fd, default) or test (seed 0, label _ft)       T_DONE  a file written when everything has run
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
A=$PWD/results/${T_FROM:-${MODEL##*/}}/distil
[ "${T_SPLIT:-dev}" = dev ] && S="--seed 1 --label _fd" || S="--seed 0 --label _ft"
[ $SET = letters ] && { N=${T_N:-264}; CUE=${T_SCHEME:-pool0 pool1 pool2}; } || { N=${T_N:-200}; CUE=${T_SCHEME:-id9_basic}; }
for task in ${T_TASKS:-figure count inout5 pathopen}; do
  case $task in
    figure)   G="--open ${T_FIGURES:+--figures $T_FIGURES}";;
    count)    G="--task count";;
    inout5)   G="--task inout --grid 9 --inout_sides";;
    pathopen) G="--task path --grid 7 --no_dead_ends";;
  esac
  G="$G --set $SET --n_items $N $S --symbols 48 --answer_only --max_new_tokens 24 ${T_KINDS:+--kinds $T_KINDS}"
  for c in ${T_CONDS:-black}; do
    case $c in black) X="";; drawn) X="--schemes $CUE";; alone) X="--targets_only";; esac
    $PY embedded.py --model $MODEL $G $X
  done
  for t in $T_TAGS; do
    SYN_ADAPTER=$A/adapter$t SYN_TAG=distil$t $PY embedded.py --model $MODEL $G
  done
done
[ -z "$T_DONE" ] || touch $T_DONE
