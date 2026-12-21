#!/bin/bash
# One dcgmf scan split into parts, one array task (one node) per part.
#
# Part I of K takes the J values at positions I, I+K, I+2K, ... of the configuration, with
# every N, and writes its own files, for example cut_9x1.part3of8.jsonl.
#
# Before the first submission, replace every <PLACEHOLDER>. PARTS must equal the number of
# tasks in --array (0 to PARTS-1). Check the size of one part:
#     dcgmf check cut_9x1.json --part 0 --parts 8 --workers 32
#
# Submit from the folder that holds the configuration file:
#     sbatch job_array.sbatch cut_9x1.json
#
# Parts that reached the time limit are continued by submitting only them, for example
#     sbatch --array=2,5 job_array.sbatch cut_9x1.json
# Keep PARTS unchanged: it fixes which J values belong to each part. Parts that have finished
# are left as they are, so resubmitting all of them is also safe.
#
# When every part has finished, combine them:
#     dcgmf export cut_9x1.part*of8.jsonl

#SBATCH --job-name=dcgmf-parts
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --array=0-7                 # one task per part: 0 to PARTS-1
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32          # number of worker processes in each part
#SBATCH --mem=32G                   # at least workers x "GB per worker" from dcgmf check
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%A_%a.out

set -euo pipefail

CONFIG=${1:?usage: sbatch job_array.sbatch CONFIG.json}
PARTS=${PARTS:-8}
PART=${SLURM_ARRAY_TASK_ID:?submit this script with sbatch, which sets --array}

DCGMF_VENV=${DCGMF_VENV:-$HOME/dcgmf/.venv}
DCGMF="$DCGMF_VENV/bin/dcgmf"
# module load <PYTHON_MODULE>       # only if the environment was made with a module's Python

echo "job ${SLURM_ARRAY_JOB_ID:-none}, part $PART of $PARTS, on $(hostname), ${SLURM_CPUS_PER_TASK:-1} cores, started $(date)"
"$DCGMF" check "$CONFIG" --part "$PART" --parts "$PARTS"
"$DCGMF" run "$CONFIG" --part "$PART" --parts "$PARTS" --resume
echo "finished $(date)"
