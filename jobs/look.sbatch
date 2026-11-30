#!/bin/bash
# What the model says about the ink (look_test.py), on black pictures and on pictures with the mapping really drawn.
#   MODEL   L_SCHEME (default id9_two245)   L_TAG a trained adapter (not set: the unchanged model)   L_FROM as T_FROM in tasks.sbatch
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd ${SYN_ROOT:-$SLURM_SUBMIT_DIR}
source env.sh
M=${MODEL:-unsloth/gemma-3-12b-it}
[ -n "$L_TAG" ] && export SYN_ADAPTER=$PWD/results/${L_FROM:-gemma-3-12b-it}/distil/adapter$L_TAG SYN_TAG=distil$L_TAG
$PY look_test.py --model $M --scheme ${L_SCHEME:-id9_two245}
$PY look_test.py --model $M --scheme ${L_SCHEME:-id9_two245} --drawn
