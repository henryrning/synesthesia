#!/bin/bash
# Everything about one model state: the ink questions (truth_test.py), the Stroop test (stroop_test.py) and, for a trained
# adapter, the look test (look_test.py) and the benchmark tasks on the black test pictures (embedded.py).
# Finished parts are skipped, so the job can be submitted again.
#   MODEL      model id (default unsloth/gemma-3-12b-it)
#   A_TAG      a trained adapter (tag under results/<A_FROM>/distil/); not set: the unchanged model, ink questions and Stroop test only
#   A_FROM     the model folder the adapter was trained with (default: MODEL; e.g. gemma-3-12b-it for Gemma 3 27B)
#   A_SCHEME   mapping (default id9_two245)      A_TASKS (default path figure odd count)      A_SYMBOLS (default 36 48)
#   A_EXTRA    more arguments of embedded.py (e.g. --direct)      A_NO_STROOP  leave the Stroop test out
#   A_NO_TASKS for a trained adapter: leave the look test and the benchmark tasks out (the tasks are run on the TEST items
#              here; while settings are still being chosen, use the dev items: jobs/tasks.sbatch T_SPLIT=dev, deep_test.py)
#   A_BATCH    batch size of the Stroop test (default 16)         A_DONE  a file written at the end (jobs/until_done.sh)
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd ${SYN_ROOT:-$SLURM_SUBMIT_DIR}
source env.sh
M=${MODEL:-unsloth/gemma-3-12b-it}; S=${A_SCHEME:-id9_two245}
if [ -n "$A_TAG" ]; then export SYN_ADAPTER=$PWD/results/${A_FROM:-$(basename $M)}/distil/adapter$A_TAG SYN_TAG=distil$A_TAG; fi
$PY truth_test.py --model $M --scheme $S
[ -n "$A_NO_STROOP" ] || $PY stroop_test.py --model $M --scheme $S --batch_size ${A_BATCH:-16}
if [ -n "$A_TAG" ] && [ -z "$A_NO_TASKS" ]; then
  R=$PWD/results/$(basename $M)__distil$A_TAG/looks
  [ -f $R/looks_black_$S.json ] || $PY look_test.py --model $M --scheme $S
  [ -f $R/looks_drawn_$S.json ] || $PY look_test.py --model $M --scheme $S --drawn
  for task in ${A_TASKS:-path figure odd count}; do
    G="--task $task --seed 0 --label _v2t --symbols ${A_SYMBOLS:-36 48} $A_EXTRA"
    [ $task = path ] && G="$G --choice"
    $PY embedded.py --model $M $G
  done
fi
[ -z "$A_DONE" ] || touch $A_DONE
