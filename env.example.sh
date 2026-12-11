# Copy to env.sh, fill in, and `source env.sh` before running anything (the job scripts source it too).
export PY=python                                   # the Python with torch, transformers, peft (requirements.txt)
export HF_HOME=$HOME/.cache/huggingface            # where the models are downloaded
export TOKENIZERS_PARALLELISM=false
export SBATCH_ACCOUNT=your_account                 # Slurm: account and default partition of the job scripts
export SBATCH_PARTITION=your_gpu_partition
export SYN_PHOTOS=/path/to/mmbench_dev.parquet     # photographs for the keep term of align_train.py (a parquet file with an "image" column)
export BINDING_REPO=/path/to/binding               # a clone of https://github.com/thisisadax/binding (coloured shapes for the keep term)
# export SYN_FONTS=/path/to/fonts                 # only if the training fonts are not in the system's font folders (scene_lib.py FONT_FILES:
#                                                  #   DejaVuSans-Bold.ttf, DejaVuSansMono-Bold.ttf, C059-Bold.otf, C059-Italic.otf, URWGothic-Book.otf)
export SYN_SMOOTH=4                                # soft-edged strokes: every symbol is drawn four times larger and brought down (the format of all pictures)
# export SYN_GENERAL=/path/to/general_data       # general_bench.py: a folder with mme/test-*.parquet (lmms-lab-encoder/MME) and seedbench/test-*.parquet (lmms-lab-encoder/SEED-Bench)
