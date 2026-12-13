#!/bin/bash
# The recipe (align_train.py), for any model:
#   1  S_ALIGN steps of the alignment and keep terms                                              -> adapter<S_TAG>A
#   2  a copy of 1, continued to S_TOTAL steps with the truthfulness term (weight S_TRUTH)        -> adapter<S_TAG>T<S_TRUTH>
#   S_LETTERS set: the letters adapter (mapping let14_syn, every scene holds letters); otherwise the digits adapter (id9_basic)
#   MODEL (default Qwen/Qwen3.6-27B)   S_ALIGN / S_TOTAL / S_TRUTH (defaults 5500 / 6500 / 0.3)   S_TAG
#   S_KEEP  the keep term's pictures (default "photo shapes coded swapped")
#   S_DONE  a file written at the end (jobs/until_done.sh)
#   S_CONTROL  random | one: a CONTROL run of stage 1 only, whose teacher pictures carry no association (align_train.py
#              --teacher_random / --teacher_one auto)                                             -> adapter<S_TAG>R / adapter<S_TAG>O
# The adapters of README.md's results: Qwen/Qwen3.6-27B 5500 / 6500 / 0.3; microsoft/Phi-4-reasoning-vision-15B 7000 / 8000 / 3
# (Phi-4 needs transformers 4.56, the others transformers 5: set PY in env.sh). unsloth/gemma-4-31B-it: 3500 / 4500 / 0.3 for the digits
# adapter; its letters adapter is in training with S_TRUTH=1.
# Training only; safe to submit again after a time-out (continues from the last saved step). Stage 2 sends the gradient through the
# language model: it needs more GPU memory than stage 1 (Qwen3.6-27B: more than 2 x 48 GB; Phi-4: 2 x 48 GB;
# Gemma 4 31B: stage 1 holds 66 GB, stage 2 ran on 4 x 40 GB).
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd ${SYN_ROOT:-$SLURM_SUBMIT_DIR}
source env.sh
M=${MODEL:-Qwen/Qwen3.6-27B}; D=$PWD/results/$(basename $M)/distil
COMMON="--scheme id9_basic --keep --keep_kinds ${S_KEEP:-photo shapes coded swapped} --mlp --rank 32 --ink_random --black_share 0.3333 --held_hue 200 280"
COMMON="$COMMON --fonts seg seg seg seg sans school mono thin schoolit --save_every 50"
[ -z "$S_LETTERS" ] || COMMON="$COMMON --letter_scheme let14_syn --letter_share 1 --letter_fonts sans sans sans sans school mono thin schoolit"
if [ -n "$S_CONTROL" ]; then
  case $S_CONTROL in random) C="--tag ${S_TAG}R --teacher_random";; one) C="--tag ${S_TAG}O --teacher_one auto";; *) echo "S_CONTROL: random or one"; exit 1;; esac
  $PY align_train.py --model $M $C $COMMON --steps ${S_ALIGN:-5500} --resume
  [ -z "$S_DONE" ] || touch $S_DONE
  exit 0
fi
W=${S_TRUTH:-0.3}; A=$D/adapter${S_TAG}A; TT=${S_TAG}T$W; T=$D/adapter$TT
[ -f $A/training.json ] || $PY align_train.py --model $M --tag ${S_TAG}A $COMMON --steps ${S_ALIGN:-5500} --resume
if [ ! -d $T ]; then mkdir $T; cp $A/adapter_config.json $A/adapter_model.safetensors $A/progress.json $T/; fi
[ -f $T/training.json ] || $PY align_train.py --model $M --tag $TT $COMMON --steps ${S_TOTAL:-6500} --resume --truth $W --truth_same
[ -z "$S_DONE" ] || touch $S_DONE
