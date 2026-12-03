#!/bin/bash
# A measurement on existing adapters, nothing is trained: M_SCRIPT (default attn_where.py) with the arguments M_ARGS.
#   MODEL (default Gemma 3 12B)   M_DONE a file written at the end
#   e.g. M_ARGS="--tags _roleT1 _roleT1full" sbatch jobs/measure.sbatch ; then: python attn_table.py gemma-3-12b-it
#        M_SCRIPT=deep_test.py M_ARGS="--tags _basicL _basicT1deep16-24" sbatch jobs/measure.sbatch ; then: python deep_table.py <model folder>
#        (add --direct for a model whose reply does not start with the answer, e.g. Gemma 3 4B: deep_test.py)
#        (deep_test.py without --tags: the unchanged model only; finished rows are skipped, so the job can be submitted again)
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd ${SYN_ROOT:-$SLURM_SUBMIT_DIR}
source env.sh
$PY ${M_SCRIPT:-attn_where.py} --model ${MODEL:-unsloth/gemma-3-12b-it} $M_ARGS
[ -z "$M_DONE" ] || touch $M_DONE
