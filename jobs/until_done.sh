#!/bin/bash
# until_done.sh <done file> <partition> <max submissions> <sbatch arguments ...>: submit a job (1 h limit) again and again
# until the done file exists. The job must continue where the last one stopped. Run from the repository root; the
# environment is passed on to the job.
f=$1; part=$2; max=$3; shift 3
n=0
while [ ! -f "$f" ] && [ $n -lt $max ]; do
  j=$(sbatch --parsable --export=ALL --partition=$part --time=01:00:00 "$@" 2>/dev/null) || { sleep 60; continue; }
  n=$((n + 1)); echo "$(date +%H:%M) submission $n: $j on $part"
  until [ -z "$(squeue -h -j $j 2>/dev/null)" ]; do sleep 30; done
done
[ -f "$f" ] && echo "$(date +%H:%M) done: $f" || echo "$(date +%H:%M) stopped after $n submissions without $f"
