#!/bin/bash
# Write the benchmark files (benchmark/README.md): four tasks, test and dev, the picture versions plain, cue_id9_two245,
# cue_id9_role and alone. One process per (task, split); no GPU needed.   E_N items per task and split (default 400)
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
cd ${SYN_ROOT:-$SLURM_SUBMIT_DIR}
source env.sh
export OUT=${E_OUT:-$PWD/benchmark}
one() {
  split=$1; t=$2
  G="--task $t --split $split --seed $([ $split = test ] && echo 0 || echo 1) --n_items ${E_N:-400}"
  $PY embedded.py --model export $G | tail -1
  $PY embedded.py --model export $G --schemes id9_two245 id9_role | tail -1
  $PY embedded.py --model export $G --targets_only | tail -1
}
for split in ${E_SPLITS:-test dev}; do for t in ${E_TASKS:-figure odd count path}; do one $split $t & done; done
wait
find $OUT -name "*.png" | wc -l; wc -l $OUT/*/*/items.jsonl
