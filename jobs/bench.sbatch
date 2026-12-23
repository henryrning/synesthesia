#!/bin/bash
# The benchmark on one model: the 20 groups (5 tasks x digits | letters x easy | hard), each with the unchanged model and with the model's
# adapters (jobs/bench_cell.sh). Finished cells are skipped and a cut cell continues, so the job can be submitted again
# (jobs/until_done.sh). Read with bench_gain5.py.
#   MODEL    model id (default Qwen/Qwen3.6-27B)
#   B_KINDS  which cells (default "base ours"; also hint, sft)
#   B_DIGITS / B_LETTERS   the tags of the digit and the letter adapter for "ours" (defaults: the reported adapter of MODEL, jobs/train.sbatch)
#   B_TASKS  default "figure path compose trail tally"
#   B_DONE   a file written when every cell has its marker
#   kind sft: the tags are _FTD<task> and _FTL<task> (jobs/sft.sbatch)
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
cd ${SYN_ROOT:-${SLURM_SUBMIT_DIR:-.}}
MODEL=${MODEL:-Qwen/Qwen3.6-27B}
case $MODEL in Qwen/Qwen3.5-4B) W=r64w1;; google/gemma-4-E4B-it) W=s7kw3;; OpenGVLab/InternVL3_5-8B-HF) W=s7kw30;; OpenGVLab/InternVL3_5-2B-HF) W=k03w30;; *) W=s7kw1;; esac
D=${B_DIGITS:-_ph$W}; LT=${B_LETTERS:-_Lph$W}; all=1
for t in ${B_TASKS:-figure path compose trail tally}; do for s in digits letters; do for l in easy hard; do for k in ${B_KINDS:-base ours}; do
  case $k:$s in ours:digits) tag=$D;; ours:letters) tag=$LT;; sft:digits) tag=_FTD$t;; sft:letters) tag=_FTL$t;; *) tag=;; esac
  bash jobs/bench_cell.sh $MODEL $t $s $l $k $tag || all=0
done; done; done; done
[ $all = 1 ] && [ -n "$B_DONE" ] && touch $B_DONE
exit 0
