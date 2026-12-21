# Examples

Configuration files and Slurm batch scripts for `dcgmf`.

| File | What it is |
|---|---|
| `phase_diagram_6x1.json` | A small phase diagram of the 6×1 cluster with every $N$: 775 sectors of at most 1,751 states. It took 25 s with 4 workers on an 8-core workstation. |
| `cut_9x1.json` | A scan in $J$ at one chemical potential on the 9×1 cluster, with every $N$: 2,257 sectors of up to 180,325 states. This is a job for a compute node or a job array. |
| `gaps_7x1.json` | Charge gaps at filling 2 on 7 sites, for 31 values of $J$. It took 1.6 s with 4 workers on an 8-core workstation. Other sizes are separate configurations. |
| `benchmark_3x3_N18.json` | A performance benchmark: 3×3 cluster, $n_{\max}=4$, $N=18$, no window, at three values of $J$. |
| `single_node.sbatch` | One calculation on one node. It continues a stopped run when submitted again. |
| `job_array.sbatch` | One scan split into parts, with one array task per part. |
| `benchmark_3x3.sbatch` | Measures time and memory of the 3×3 benchmark. |

## Before the first job

1. **Install `dcgmf` on the cluster**, in a git clone so that every results file records the commit:
   ```bash
   git clone https://github.com/hsable/dcgmf.git dcgmf && cd dcgmf
   module load <PYTHON_MODULE>            # Python 3.10 or newer, if the system Python is older
   python3 -m venv .venv
   .venv/bin/pip install -e ".[test]"
   .venv/bin/python -m pytest -q          # all tests should pass
   ```
2. **Edit the scripts.**
   - Replace `<ACCOUNT>` and `<PARTITION>`.
   - Set `--time` to what your partition allows.
   - Point `DCGMF_VENV` at the environment, either by changing its default in the script or with `export DCGMF_VENV=/path/to/dcgmf/.venv` before `sbatch`.
3. **Work in a copy** on the scratch file system. Results and logs are written next to the configuration file:
   ```bash
   cp -r examples $SCRATCH/dcgmf_runs && cd $SCRATCH/dcgmf_runs
   ```
4. **Size the job.** `dcgmf check` reports the basis size of every $N$ and a rough memory estimate, and runs nothing:
   ```bash
   dcgmf check cut_9x1.json --workers 32
   ```
   Set `--cpus-per-task` to the number of workers. Set `--mem` to at least the number of workers times the "GB per worker" estimate, with a margin.

## One node

```bash
sbatch single_node.sbatch phase_diagram_6x1.json
```

`dcgmf` runs the $(J,N)$ sectors in worker processes, one per allocated core, so the script needs neither `srun` nor MPI. Each finished sector is saved at once.

- **Progress:** the output file `slurm-dcgmf-<job>.out` shows one line per percent of sectors. The run log `<results>.log` lists every run.
- **Time limit:** if the job reaches it, submit the same line again. `--resume` keeps the finished sectors and runs the others. A calculation that has finished is left as it is.
- **Chained jobs:** several jobs can be submitted to run one after another. Each continues where the previous one stopped, and the jobs that start after the calculation has finished end at once:
  ```bash
  jid=$(sbatch --parsable single_node.sbatch cut_9x1.json)
  for i in 1 2 3; do
      jid=$(sbatch --parsable --dependency=afterany:$jid single_node.sbatch cut_9x1.json)
  done
  ```

Never run two jobs on the same results file at the same time: both would write to it. A chain with `--dependency` runs its jobs one after another.

## Job array: one scan in several parts

```bash
sbatch job_array.sbatch cut_9x1.json
```

Part $I$ of $K$ takes the $J$ values at positions $I, I+K, I+2K,\dots$ with every $N$. It writes its own results file, such as `cut_9x1.part3of8.jsonl`.

- **Number of parts:** `PARTS` in the script must equal the number of array tasks (`--array=0-7` for 8 parts).
- **Rerunning parts:** submit only the parts that did not finish, for example `sbatch --array=2,5 job_array.sbatch cut_9x1.json`. Keep `PARTS` unchanged, because it fixes which $J$ values belong to each part.

## After the jobs

```bash
dcgmf export phase_diagram_6x1.jsonl                         # one file
dcgmf export cut_9x1.part*of8.jsonl                          # the parts of a split scan
dcgmf export cut_9x1.part*of8.jsonl --mu 1.1 1.4 --directory other_mu
```

`export` writes tables for gnuplot: `sectors.dat`, `phase_diagram.dat`, `profiles.dat` and `chi_onset.dat`.
- Every $N$ is stored at each $J$, so `--mu` gives the tables at other chemical potentials without a new run.
- `export` warns about files that did not finish and about missing parts.

## Benchmark

```bash
sbatch benchmark_3x3.sbatch benchmark_3x3_N18.json
```

The script runs the benchmark twice: with one worker, and with one worker per value of $J$. It ends with a table of wall time and peak memory, and the iterations of every run.
