#!/bin/bash
# The ink directions of a model for a mapping (ink_directions.py): the image-token directions from which the language model
# reads the ink colour.   MODEL   D_SCHEME (a colour mapping of looks.py; not set: black / pale grey 245)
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
$PY ink_directions.py --model $MODEL ${D_SCHEME:+--scheme $D_SCHEME}
