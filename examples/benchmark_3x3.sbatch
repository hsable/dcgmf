#!/bin/bash
# Performance benchmark: the 3x3 cluster with nmax = 4, N = 18 and no window
# (180,325 basis states), at three values of J from the three default initial fields.
#
# Two passes over the same configuration:
#   1. one worker process: wall time, and the peak memory of that one process;
#   2. one worker per value of J: wall time when the sectors run in parallel.
# /usr/bin/time -v gives the peak memory of the largest single process. In pass 2 every worker
# holds one sector, so the job needs about that much per worker.
#
# Replace every <PLACEHOLDER>, then submit from the folder that holds the configuration:
#     sbatch benchmark_3x3.sbatch benchmark_3x3_N18.json
# The table at the end of slurm-dcgmf-benchmark-<job>.out goes into README.md. After the job,
#     sacct -j <job> --format=JobID,Elapsed,MaxRSS,TotalCPU
# gives Slurm's own record of the job.
#
# The script also runs without Slurm, with "bash benchmark_3x3.sbatch benchmark_3x3_N18.json".

#SBATCH --job-name=dcgmf-benchmark
#SBATCH --account=<ACCOUNT>
#SBATCH --partition=<PARTITION>
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=3           # one worker per value of J in the configuration
#SBATCH --mem=8G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%x-%j.out

set -euo pipefail

CONFIG=${1:-benchmark_3x3_N18.json}
WORKERS=${SLURM_CPUS_PER_TASK:-3}

DCGMF_VENV=${DCGMF_VENV:-$HOME/dcgmf/.venv}
DCGMF="$DCGMF_VENV/bin/dcgmf"
PYTHON="$DCGMF_VENV/bin/python"
# module load <PYTHON_MODULE>       # only if the environment was made with a module's Python

echo "benchmark on $(hostname), $(nproc) cores visible, started $(date)"
"$DCGMF" check "$CONFIG"

# Each pass writes its own results file and log next to the job's working folder.
# /usr/bin/time writes its report to standard error, into the .time file; on a failure that
# file holds the error message as well, so it is printed.
for pass in serial parallel; do
    if [ "$pass" = serial ]; then workers=1; else workers=$WORKERS; fi
    echo "pass $pass: $workers worker(s), started $(date)"
    /usr/bin/time -v "$DCGMF" run "$CONFIG" --workers "$workers" \
        --output "benchmark_$pass.jsonl" --overwrite > "benchmark_$pass.out" 2> "benchmark_$pass.time" \
        || { cat "benchmark_$pass.out" "benchmark_$pass.time"; exit 1; }
done

# Report: wall time and peak memory of each pass, read from the time reports, and the work done,
# read from the results files.
"$PYTHON" - <<'EOF'
import json
import platform
import re


def time_report(path):
    text = open(path).read()
    wall = re.search(r"Elapsed \(wall clock\) time \(h:mm:ss or m:ss\): (\S+)", text).group(1)
    peak_kb = int(re.search(r"Maximum resident set size \(kbytes\): (\d+)", text).group(1))
    return wall, peak_kb / 1024**2


def runs(path):
    records = [json.loads(line) for line in open(path)]
    run_lines = [record for record in records if record["record"] == "run"]
    return records[-1], run_lines


print()
print("Performance benchmark: 3x3, nmax = 4, N = 18, no window")
print(f"host: {platform.node()}, Python {platform.python_version()}")
print(f"{'pass':10s} {'workers':>7s} {'wall time':>10s} {'peak memory of one process':>27s}")
for name in ("serial", "parallel"):
    wall, peak_gb = time_report(f"benchmark_{name}.time")
    summary, run_lines = runs(f"benchmark_{name}.jsonl")
    header = json.loads(open(f"benchmark_{name}.jsonl").readline())
    print(f"{name:10s} {header['workers']:7d} {wall:>10s} {peak_gb:>24.2f} GB")
print()
print(f"{'J':>6s} {'initial field':>13s} {'status':>12s} {'iterations':>10s} {'dimension':>10s}")
for run in run_lines:
    print(f"{run['J']:6g} {run['chi_init_x']:13g} {run['status']:>12s} {run['iterations']:10d} {run['dimension']:10d}")
EOF
echo "finished $(date)"
