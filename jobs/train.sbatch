#!/bin/bash
# The two-phase recipe (align_train.py), for any model and mapping:
#   phase 1  4500 steps towards the protected target                 -> adapter<S_TAG>L
#   phase 2  2000 more steps, errors along the directions counted 5x -> adapter<S_TAG>W5
#   MODEL   S_SCHEME (default id9_two245)   S_DIR (default ink_directions_245.pt)   S_K protected directions (default 64)   S_TAG
# Training only; safe to submit again after a time-out (continues from the last saved step). Needs about 60 GB of GPU memory
# with Gemma 3 12B.
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd ${SYN_ROOT:-$SLURM_SUBMIT_DIR}
source env.sh
M=${MODEL:-unsloth/gemma-3-12b-it}; R=$PWD/results/$(basename $M); D=$R/distil
P=$R/nullspace/${S_DIR:-ink_directions_245.pt}:${S_K:-64}
COMMON="--scheme ${S_SCHEME:-id9_two245} --keep --keep_drawn --mlp --rank 32 --protect $P"
L=$D/adapter${S_TAG}L; W=$D/adapter${S_TAG}W5
[ -f $L/training.json ] || $PY align_train.py --model $M --tag ${S_TAG}L $COMMON --steps 4500 $([ -f $L/progress.json ] && echo --resume)
if [ ! -d $W ]; then mkdir $W; cp $L/adapter_config.json $L/adapter_model.safetensors $L/progress.json $W/; fi
[ -f $W/training.json ] || $PY align_train.py --model $M --tag ${S_TAG}W5 $COMMON --steps 6500 --protect_weight 5 --resume
