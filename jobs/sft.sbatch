#!/bin/bash
# The task fine-tuning baseline (task_ft.py): ONE adapter per model, task and symbol set, trained with the task's answers.
#   loss: cross-entropy of the right answer followed by the chat template's end-of-turn token, on black pictures, direct-answer form
#   LoRA on the language model alone (--lm_only: attention and feed-forward layers; vision encoder and projector frozen), alpha = 2 x rank,
#   AdamW, learning rate 2e-4, 50 steps up then linearly down to 5%, 4 pictures a step
#   steps and rank of the model's synesthesia adapter (jobs/train.sbatch), so that both see the same number of training pictures:
#   Qwen3.5-4B 4500 steps, rank 64; InternVL3.5-2B 4500, rank 32; InternVL3.5-8B, Gemma 4 E4B, Qwen3.6-27B 8000, rank 32
# Steps of the job:
#   1  the training pool: new items of the benchmark's generator (seeds 11+ easy, 111+ hard; test uses 0 and 2, dev 1), written without a
#      model into ft_data_v5/ (task_ft.py --data); an item whose question and symbol places equal a test item's is left out
#   2  training -> results/<model>/distil/adapter_FTL<task> (letters) or adapter_FTD<task> (digits); a checkpoint every 200 steps
#   3  the test: the two groups of the benchmark with a DIRECT answer (thinking off, 24 new tokens; jobs/bench_cell.sh ... sft <tag>)
#   MODEL   model id (default Qwen/Qwen3.6-27B)      F_TASK  figure | path | compose | trail | tally      F_SET  letters | digits
#   F_DONE  a file written at the end
# Safe to submit again after a time-out. Read with bench_ft.py.
#SBATCH --nodes=1
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x-%j.out
cd ${SYN_ROOT:-${SLURM_SUBMIT_DIR:-.}}
source env.sh
export SYN_SMOOTH=4 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
unset SYN_FONT SYN_ADAPTER SYN_TAG SYN_SPLIT SYN_INJECT SYN_EAGER SYN_SOFT_TOKENS SYN_THINK
M=${MODEL:-Qwen/Qwen3.6-27B}; T=${F_TASK:?F_TASK}; S=${F_SET:?F_SET}
case $M in Qwen/Qwen3.5-4B) N=4500; R=64;; OpenGVLab/InternVL3_5-2B-HF) N=4500; R=32;; *) N=8000; R=32;; esac
[ $S = letters ] && TAG=_FTL$T || TAG=_FTD$T
$PY task_ft.py --model x --tag x --task $T --set $S --steps $N --print_exports | while read -r ok root cmd; do
  [ -f "$ok" ] && continue
  mkdir -p "$root"
  OUT="$root" CUDA_VISIBLE_DEVICES= $PY $cmd > "$root/export.log" 2>&1 && [ -f "${ok%.ok}" ] && touch "$ok"
done
$PY task_ft.py --model $M --tag $TAG --task $T --set $S --steps $N --rank $R --lm_only --resume --save_every 200 || exit 1
for l in easy hard; do bash jobs/bench_cell.sh $M $T $S $l sft $TAG || exit 1; done
[ -z "$F_DONE" ] || touch $F_DONE
