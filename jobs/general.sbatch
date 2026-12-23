#!/bin/bash
# General ability, unchanged by the adapter? MME (all 2374 yes / no questions) and SEED-Bench (200 items per picture dimension, seed 0) on the
# unchanged model or with a trained adapter folded in (general_bench.py); generated replies. Read with general_table.py: the paired
# difference against the unchanged model on the same items. Finished items are skipped, so the job can be submitted again.
#   MODEL     model id (default Qwen/Qwen3.6-27B)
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
MODEL=${MODEL:-Qwen/Qwen3.6-27B}
if [ -n "$T_TAG" ]; then export SYN_ADAPTER=$PWD/results/${T_FROM:-${MODEL##*/}}/distil/adapter$T_TAG SYN_TAG=distil$T_TAG; fi
[ -f $SYN_GENERAL/seedbench/sample_image_n200_s0.parquet ] || $PY general_bench.py --bench seed --prepare
$PY general_bench.py --bench mme --model $MODEL
$PY general_bench.py --bench seed --model $MODEL
[ -z "$T_DONE" ] || touch $T_DONE
