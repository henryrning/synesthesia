#!/bin/bash
# The recipe (align_train.py), for any model and mapping:
#   0  the ink directions of the model for the mapping, if not there yet (ink_directions.py)
#   1  4500 steps towards the target, S_K ink directions protected                                -> adapter<S_TAG>L
#   2  2000 more steps with the truthfulness term (weight S_TRUTH, default 1)                     -> adapter<S_TAG>T<S_TRUTH>
#      S_FULL set: phase 2 goes for the whole look (no ink directions protected); only the
#      truthfulness term guards the answers                                                       -> adapter<S_TAG>T<S_TRUTH>full
#      S_DEEP="<layers>": phase 2 has the deep term at these layers of the language model in place
#      of the first term (nothing protected either; the layers: deep_test.py). The layers are part
#      of the name: S_DEEP="16 24" gives ...deep16-24                                             -> adapter<S_TAG>T<S_TRUTH>deep<layers>
#      S_FULL and S_DEEP: the whole look in the image tokens and the deep term together           -> adapter<S_TAG>T<S_TRUTH>fulldeep<layers>
#   Every second phase starts from the same adapter<S_TAG>L, so its variants can be compared. Submit a job with S_FULL or
#   S_DEEP only when adapter<S_TAG>L/training.json exists: before that it would train the first phase itself, into the same folder.
#   MODEL   S_SCHEME (default id9_two245)   S_K protected directions (default 64; 256 for id9_role)   S_TAG
#   S_AT_ONCE  pictures that go through the model at once (default 1). The steps are the same whatever it is; 4 is one pass
#           per term, the way the runs before this setting were made
#   S_DONE  a file written at the end (jobs/until_done.sh)
# Training only; safe to submit again after a time-out (continues from the last saved step). GPU memory: Gemma 3 12B with
# S_AT_ONCE=4 needs about 60 GB. One picture at a time, a model with the shapes of Gemma 3 4B needs about 15 GiB (README.md).
# The log has the peak and the seconds per step at every save.
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
set -e
cd ${SYN_ROOT:-$SLURM_SUBMIT_DIR}
source env.sh
M=${MODEL:-unsloth/gemma-3-12b-it}; R=$PWD/results/$(basename $M); D=$R/distil; S=${S_SCHEME:-id9_two245}
if [ $S = id9_two245 ]; then F=$R/nullspace/ink_directions_245.pt; A=""; else F=$R/nullspace/ink_directions_$S.pt; A="--scheme $S"; fi
[ -f $F ] || $PY ink_directions.py --model $M $A
WHOLE="--scheme $S --keep --keep_drawn --mlp --rank 32 --at_once ${S_AT_ONCE:-1}"
COMMON="$WHOLE --protect $F:${S_K:-64}"
W=${S_TRUTH:-1}; L=$D/adapter${S_TAG}L; TT=${S_TAG}T$W; SECOND=$COMMON
if [ -n "$S_FULL" ]; then TT=${TT}full; SECOND=$WHOLE; fi
if [ -n "$S_DEEP" ]; then TT=${TT}deep$(echo $S_DEEP | tr ' ' '-'); SECOND="$WHOLE --deep $S_DEEP"; [ -n "$S_FULL" ] || SECOND="$SECOND --token_weight 0"; fi
T=$D/adapter$TT
[ -f $L/training.json ] || $PY align_train.py --model $M --tag ${S_TAG}L $COMMON --steps 4500 $([ -f $L/progress.json ] && echo --resume)
if [ ! -d $T ]; then mkdir $T; cp $L/adapter_config.json $L/adapter_model.safetensors $L/progress.json $T/; fi
[ -f $T/training.json ] || $PY align_train.py --model $M --tag $TT $SECOND --steps 6500 --resume --truth $W
[ -z "$S_DONE" ] || touch $S_DONE
