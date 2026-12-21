#!/bin/bash
# One dcgmf calculation on one node. dcgmf shares the (J, N) sectors among worker processes,
# one per core, so neither srun nor MPI is needed.
#
# Before the first submission, replace every <PLACEHOLDER> and check the resources:
#     dcgmf check phase_diagram_6x1.json --workers 32     # sizes and a rough memory estimate
#
# Submit from the folder that holds the configuration file:
#     sbatch single_node.sbatch phase_diagram_6x1.json
#
# If the job reaches its time limit, submit the same line again. --resume keeps every
# finished sector and runs the rest; a calculation that has finished is left as it is.

#SBATCH --job-name=dcgmf
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32          # number of worker processes
#SBATCH --mem=32G                   # at least workers x "GB per worker" from dcgmf check
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

CONFIG=${1:?usage: sbatch single_node.sbatch CONFIG.json}

# The Python environment in which dcgmf is installed (pip install -e . in a clone of the
# repository). Set DCGMF_VENV when submitting, or change the default here.
DCGMF_VENV=${DCGMF_VENV:-$HOME/dcgmf/.venv}
DCGMF="$DCGMF_VENV/bin/dcgmf"
# module load <PYTHON_MODULE>       # only if the environment was made with a module's Python

# dcgmf reads the number of workers from SLURM_CPUS_PER_TASK and gives each worker one
# numerical thread.
echo "job ${SLURM_JOB_ID:-none} on $(hostname), ${SLURM_CPUS_PER_TASK:-1} cores, started $(date)"
"$DCGMF" check "$CONFIG"
"$DCGMF" run "$CONFIG" --resume
echo "finished $(date)"
