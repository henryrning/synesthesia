# Copy to env.sh, fill in, and `source env.sh` before running anything (the job scripts source it too).
export PY=python                                   # the Python with the packages of requirements.txt
export HF_HOME=$HOME/.cache/huggingface            # where the models are downloaded
export TOKENIZERS_PARALLELISM=false
export SBATCH_ACCOUNT=your_account                 # Slurm: account and default partition of the job scripts
export SBATCH_PARTITION=your_gpu_partition
export SYN_PHOTOS=/path/to/mmbench_dev.parquet     # photographs for the keep term of align_train.py (a parquet file with an "image" column; default data/mmbench_dev.parquet)
# export SYN_FONTS=/path/to/fonts                 # only if the font files are not in fonts/ or the system's font folders (fonts/README.md)
# export BINDING_REPO=/path/to/binding            # only for scenes of coloured shapes (align_train.py --keep_kinds shapes): a clone of https://github.com/thisisadax/binding
# export SYN_GENERAL=/path/to/general_data        # general_bench.py: a folder with mme/test-*.parquet (lmms-lab-encoder/MME) and seedbench/test-*.parquet (lmms-lab-encoder/SEED-Bench)
