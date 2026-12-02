#!/bin/bash
# The benchmark tasks on one model (embedded.py). Finished items are skipped, so the job can be submitted again.
#   MODEL      model id (default unsloth/gemma-3-12b-it)
#   T_TASKS    which tasks (figure odd count path)
#   T_CONDS    for the unchanged model: black (the test pictures), drawn (the mappings T_SCHEME drawn), alone (targets only)
#   T_TAGS     trained vision adapters (tags under results/<T_FROM>/distil/), each tested on the black pictures
#   T_FROM     the model folder the adapters were trained with (default gemma-3-12b-it)
#   T_SPLIT    test (seed 0, label _v2t, default) or dev (seed 1, label _v2d)
#   T_SYMBOLS  symbol sizes (default 36 48)      T_DONE  a file written when everything has run (jobs/until_done.sh)
#   T_EXTRA    more arguments of embedded.py (e.g. --direct for models that otherwise reason past the token limit)
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd ${SYN_ROOT:-$SLURM_SUBMIT_DIR}
source env.sh
MODEL=${MODEL:-unsloth/gemma-3-12b-it}
A=$PWD/results/${T_FROM:-gemma-3-12b-it}/distil
[ "${T_SPLIT:-test}" = dev ] && S="--seed 1 --label _v2d" || S="--seed 0 --label _v2t"
for task in ${T_TASKS:-figure odd count path}; do
  G="--task $task $S --symbols ${T_SYMBOLS:-36 48} $T_EXTRA"
  case $task in path|inout) G="$G --choice";; esac          # forced choice (see embedded.py)
  for c in $T_CONDS; do
    case $c in black) X="";; drawn) X="--schemes ${T_SCHEME:-id9_two245 id9_role}";; alone) X="--targets_only";; esac
    $PY embedded.py --model $MODEL $G $X
  done
  for t in $T_TAGS; do
    SYN_ADAPTER=$A/adapter$t SYN_TAG=distil$t $PY embedded.py --model $MODEL $G
  done
done
[ -z "$T_DONE" ] || touch $T_DONE
