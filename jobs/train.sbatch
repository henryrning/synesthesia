#!/bin/bash
# The synesthesia adapter of one model (align_train.py): a LoRA adapter on the vision encoder, language model frozen.
#   1  S_ALIGN steps of the alignment and keep terms                                                   -> adapter<tag>
#   2  a copy of 1, continued to S_TOTAL steps with the ink term (weight S_INK) added                  -> adapter<tag>w<S_INK>
#   S_LETTERS set: the letters adapter (mapping let14_syn, every scene holds letters; tags _Lph...); otherwise the digits adapter
#   (mapping id9_basic; tags _ph...). Digits and letters are two adapters with the same settings.
# The reported adapters (MODEL sets these defaults; rank and weights chosen per model on the letter dev items):
#   model                          S_ALIGN  S_TOTAL  rank  keep weight  S_INK   tag of stage 1 / of the adapter
#   Qwen/Qwen3.6-27B                 7000     8000     32      1          1     _phs7k  / _phs7kw1
#   Qwen/Qwen3.5-4B                  3500     4500     64      1          1     _phr64  / _phr64w1
#   google/gemma-4-E4B-it            7000     8000     32      1          3     _phs7k  / _phs7kw3
#   OpenGVLab/InternVL3_5-8B-HF      7000     8000     32      1         30     _phs7k  / _phs7kw30
#   OpenGVLab/InternVL3_5-2B-HF      3500     4500     32      0.3       30     _phk03  / _phk03w30
# Keep pictures: photographs (SYN_PHOTOS), symbols drawn in their colours, symbols in swapped colours. Four pictures a step, learning
# rate 2e-4, one step-size schedule over all steps. A checkpoint every 50 steps: safe to submit again after a time-out
# (jobs/until_done.sh with S_DONE). Stage 2 sends the gradient through the frozen language model and needs more memory than stage 1.
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd ${SYN_ROOT:-${SLURM_SUBMIT_DIR:-.}}
source env.sh
export SYN_SMOOTH=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset SYN_FONT SYN_ADAPTER SYN_TAG SYN_SPLIT SYN_INJECT SYN_EAGER SYN_SOFT_TOKENS SYN_THINK
M=${MODEL:-Qwen/Qwen3.6-27B}; D=$PWD/results/$(basename $M)/distil
case $M in Qwen/Qwen3.5-4B) A=3500; N=4500; R=64; KW=; W=1; T1=r64;;
           google/gemma-4-E4B-it) A=7000; N=8000; R=32; KW=; W=3; T1=s7k;;
           OpenGVLab/InternVL3_5-8B-HF) A=7000; N=8000; R=32; KW=; W=30; T1=s7k;;
           OpenGVLab/InternVL3_5-2B-HF) A=3500; N=4500; R=32; KW=0.3; W=30; T1=k03;;
           *) A=7000; N=8000; R=32; KW=; W=1; T1=s7k;; esac
A=${S_ALIGN:-$A}; N=${S_TOTAL:-$N}; W=${S_INK:-$W}; R=${S_RANK:-$R}; KW=${S_KEEP_WEIGHT:-$KW}
METHOD="--scheme id9_basic --keep --mlp --rank $R --keep_kinds photo photo coded swapped --ink_random --black_share 0.3333 --held_hue 200 280"
METHOD="$METHOD --fonts seg seg seg seg sans school mono thin schoolit"
[ -z "$KW" ] || METHOD="$METHOD --keep_weight $KW"
if [ -n "$S_LETTERS" ]; then P=_L; METHOD="$METHOD --letter_scheme let14_syn --letter_share 1 --letter_fonts sans sans sans sans school mono thin schoolit"; else P=_; fi
T1=${S_TAG:-${P}ph$T1}; T2=${T1}w$W
A1="--model $M --tag $T1 $METHOD --steps $A --resume --save_every 50"
A2="--model $M --tag $T2 $METHOD --steps $N --resume --save_every 50 --truth $W --truth_same"
if [ -n "$DRY" ]; then echo "$A1"; echo "$A2"; exit 0; fi          # DRY=1 bash jobs/train.sbatch: print the options of the two stages and stop
[ -f $D/adapter$T1/training.json ] || $PY align_train.py $A1
if [ ! -d $D/adapter$T2 ]; then mkdir $D/adapter$T2; cp $D/adapter$T1/adapter_config.json $D/adapter$T1/adapter_model.safetensors $D/adapter$T1/progress.json $D/adapter$T2/; fi
[ -f $D/adapter$T2/training.json ] || $PY align_train.py $A2
[ -z "$S_DONE" ] || touch $S_DONE
