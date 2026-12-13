#!/bin/bash
# The tasks (data/README.md) on one model, its thinking switched off. Every reply is generated
# (at most 24 new tokens) and judged by free_read.py. Finished items are skipped, so the job can be submitted again.
#   MODEL      model id (default Qwen/Qwen3.6-27B)
#   T_SET      digits9 (default; 200 items per task) or letters (264 items: 22 ordered pairs x 12)
#   T_TASKS    which tasks (default: figure path compose trail tally; the earlier set: count inout5 pathopen).
#              trail has no letter version and is left out with T_SET=letters
#   T_CONDS    for the unchanged model: black (the test pictures), drawn (T_SCHEME drawn), alone (targets only)
#   T_SCHEME   what "drawn" draws: the mapping, default id9_basic for digits9 and let14_syn for letters
#   T_FIGURES  figure: the shapes and their drawings (default: the six shapes in use, square triangle diamond cross circle rectangle
#              with --figure_variants rectangle=r31 diamond=dfill13 --figures_name 6h)
#   T_DRAW     other picture settings of embedded.py for every task's command, e.g. "--font sans"; for the figure task also
#              "--n_background 20". Give such a run its own T_LABEL (default none): the file names do not hold these settings
#   T_N        items per task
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
[ "${T_SPLIT:-dev}" = dev ] && S="--seed 1 --label _fd$T_LABEL" || S="--seed 0 --label _ft$T_LABEL"
[ $SET = letters ] && { N=${T_N:-264}; CUE=${T_SCHEME:-let14_syn}; } || { N=${T_N:-200}; CUE=${T_SCHEME:-id9_basic}; }
for task in ${T_TASKS:-figure path compose trail tally}; do
  [ $task = trail ] && [ $SET = letters ] && continue
  case $task in
    figure)   G="--open --figures ${T_FIGURES:-square triangle diamond cross circle rectangle --figure_variants rectangle=r31 diamond=dfill13 --figures_name 6h}";;
    path)     G="--task path --grid 7";;
    compose)  G="--task compose --grid 9";;
    trail)    G="--task trail --grid 9";;
    tally)    G="--task tally --grid 7";;
    count)    G="--task count";;
    inout5)   G="--task inout --grid 9 --inout_sides";;
    pathopen) G="--task path --grid 7 --no_dead_ends";;
  esac
  G="$G --set $SET --n_items $N $S --symbols 48 --answer_only --max_new_tokens 24 $T_DRAW"
  for c in ${T_CONDS:-black}; do
    case $c in black) X="";; drawn) X="--schemes $CUE";; alone) X="--targets_only";; esac
    $PY embedded.py --model $MODEL $G $X
  done
  for t in $T_TAGS; do
    SYN_ADAPTER=$A/adapter$t SYN_TAG=distil$t $PY embedded.py --model $MODEL $G
  done
done
[ -z "$T_DONE" ] || touch $T_DONE
