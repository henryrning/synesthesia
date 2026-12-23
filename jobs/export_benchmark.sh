#!/bin/bash
# export_benchmark.sh [root]: writes the test split of the benchmark as files, without loading a model (default root: benchmark/).
#   <root>/<digits|letters>/<easy|hard>/<task>/test/items.jsonl                  150 items a group, 20 groups
#   <root>/<digits|letters>/<easy|hard>/<task>/test/images/<version>/s48/        plain (every symbol black: the test picture),
#                                                                                cue_<mapping> (colours drawn), alone (targets only)
# These are the items a model run of jobs/bench_cell.sh draws (same options: jobs/bench_flags.sh). hf_pack_v5.py packs them into
# one parquet table per task. A group that is complete is left as it is.
#   E_SETS, E_LEVELS, E_TASKS   only these groups (defaults: digits letters; easy hard; the five tasks), e.g. to write parts side by side
cd "$(dirname "$0")/.." || exit 1
source env.sh; source jobs/bench_flags.sh
export SYN_SMOOTH=4
unset SYN_ADAPTER SYN_TAG SYN_THINK SYN_FONT SYN_SPLIT
ROOT=${1:-benchmark}
full() { [ "$(cat $ROOT/$2/$3/$1/test/items.jsonl 2>/dev/null | wc -l)" = 150 ] && [ "$(find $ROOT/$2/$3/$1/test/images -name '*.png' 2>/dev/null | wc -l)" = 450 ]; }
n=0; all=0
for s in ${E_SETS:-digits letters}; do for l in ${E_LEVELS:-easy hard}; do for t in ${E_TASKS:-figure path compose trail tally}; do
  all=$((all + 1))
  if ! full $t $s $l; then
    bench_flags $t $s $l || exit 1
    [ $s = letters ] && SC=let14_syn || SC=id9_basic
    for v in "" "--schemes $SC" "--targets_only"; do
      OUT=$ROOT/$s/$l $PY embedded.py --model export $BA $BSA --split test --symbols 48 --answer_only --colour black $v 2>&1 | tail -n 1
    done
  fi
  full $t $s $l && n=$((n + 1)) || echo "$t $s $l NOT complete"
done; done; done
echo "groups complete: $n of $all"
