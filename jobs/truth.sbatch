#!/bin/bash
# Says black: the ink questions on pictures in which every symbol is black (truth_test.py), for the unchanged model or a trained adapter;
# with the same symbols drawn in their own and in swapped colours as well. Read with truth_table.py.
#   MODEL     model id (default Qwen/Qwen3.6-27B)
#   T_SET     digits (default; mapping id9_basic, 20 digit pairs x 4 pictures: 160 questions per question form and ink)
#             letters (mapping let14_syn, 11 letter pairs x 8 pictures: 176 questions per question form and ink)
#   T_TAG     a trained vision adapter (tag under results/<T_FROM>/distil/); not set: the unchanged model
#   T_FROM    the model folder the adapter was trained with (default: MODEL's)      T_DONE  a file written at the end
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd ${SYN_ROOT:-${SLURM_SUBMIT_DIR:-.}}
source env.sh
export SYN_SMOOTH=4
MODEL=${MODEL:-Qwen/Qwen3.6-27B}
if [ -n "$T_TAG" ]; then export SYN_ADAPTER=$PWD/results/${T_FROM:-${MODEL##*/}}/distil/adapter$T_TAG SYN_TAG=distil$T_TAG; fi
if [ "${T_SET:-digits}" = letters ]; then
  $PY truth_test.py --model $MODEL --set letters --scheme let14_syn --n 8 --inks black own swapped --symbols 48 --label _s48
else
  $PY truth_test.py --model $MODEL --scheme id9_basic --symbols 48 --label _s48
fi
[ -z "$T_DONE" ] || touch $T_DONE
