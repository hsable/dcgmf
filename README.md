# dcgmf

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25578873.svg)](https://doi.org/10.5281/zenodo.25578873)

Cluster Gutzwiller mean-field theory for the dipole-conserving Bose-Hubbard model in one and two dimensions.

`dcgmf` treats a finite open cluster exactly and couples it to its surroundings through self-consistent bond fields. It computes:
- the ground state of each particle-number sector;
- the sector selected at each chemical potential;
- for the selected sector: the order parameter, the density, the dipole moment and its fluctuations, number fluctuations and the compressibility;
- the charge gap of each selected sector, and the charge gap of the cluster at integer filling.

It runs on a laptop for small clusters and as batch jobs on a cluster for large ones.

## Model

On a lattice with sites $\mathbf r$ and directions $\mathcal D$ ($\lbrace\mathbf e_x\rbrace$ in 1D, $\lbrace\mathbf e_x,\mathbf e_y\rbrace$ in 2D):

$$
\hat H=-J\sum_{\mathbf r}\sum_{\boldsymbol\delta\in\mathcal D}
\left(\hat b^\dagger_{\mathbf r-\boldsymbol\delta}\thinspace\hat b_{\mathbf r}^{2}\thinspace\hat b^\dagger_{\mathbf r+\boldsymbol\delta}+\mathrm{H.c.}\right)
+\frac U2\sum_{\mathbf r}\hat n_{\mathbf r}(\hat n_{\mathbf r}-1)-\mu\sum_{\mathbf r}\hat n_{\mathbf r},
$$

with $J\ge0$ and $U>0$. The correlated hop moves one boson to each neighbour of a site, so it conserves both the particle number and the dipole moment.

## Method

**Cluster.** An open $L_x\times L_y$ cluster with $N_s=L_xL_y$ sites and at most $n_{\max}$ bosons per site.
- Every correlated hop whose three sites lie in the cluster is kept exactly.
- A hop with two sites in the cluster is decoupled. Its bond inside the cluster stays an operator, and the bond that crosses the boundary is replaced by a real mean field.
- The bond fields are $\chi^x_{m,y}=\langle\hat b^\dagger_{m,y}\hat b_{m+1,y}\rangle$ and $\chi^y_{x,m}=\langle\hat b^\dagger_{x,m}\hat b_{x,m+1}\rangle$, one per interior bond.
- The cluster tiles the lattice by translation. The field outside the left edge of a row is therefore the field of the row's last interior bond, and the field outside the right edge is that of its first bond. Columns are treated in the same way.

**Particle-number sectors.** The cluster Hamiltonian conserves $N$, so each sector is solved on its own. The chemical potential only shifts a sector's energy by $-\mu N$, so each sector is computed once at $\mu=0$, giving $E_N$. Each $\mu$ then selects the sector with the lowest $\Omega(\mu)=\min_N(E_N-\mu N)$. Two sectors within $10^{-10}U$ of each other are reported as a tie.

**Self-consistency.** Starting from uniform initial fields:
1. Build the cluster Hamiltonian from the fields and find its ground state.
2. Measure the output fields and the total energy $E_{\rm tot}=E_0+E_{\rm const}$. Here $E_{\rm const}=\kappa J\sum f\chi$ is the constant part of the decoupled boundary terms, with $\kappa=1$ by default.
3. Repeat with the output fields until the fields change by at most $\varepsilon_\chi$ and the energy by at most $\varepsilon_E$ (both $10^{-8}$ by default).

Every sector is run from several initial fields (default 0.05, 0.3 and 1.0). The converged run with the lowest energy defines $E_N$.

Three rules settle cases that the iteration alone leaves open:
- **Degenerate ground states.** The cluster Hamiltonian is split into blocks that it does not connect. One lowest state is kept from each block that reaches the lowest energy, and the reported values are their equal-weight average. Each degenerate state is also reported on its own.
- **Alternating runs.** A run whose fields repeat every two iterations, with a settled energy, counts as converged and is marked as alternating.
- **Constant energy.** By default $E_{\rm const}$ takes the boundary fields from the input fields of each iteration and the bond values from the output fields (`energy_mode: "input_boundary"`). The option `"new_chi"` takes both from the output fields. Both give the same value for a run that converged normally. For an alternating run, `"new_chi"` gives a lower energy, so $E_N$ jumps where a sector stops alternating as $J$ changes; `"input_boundary"` has no such jump.

The basis can be restricted further with an optional dipole window, as described under "Configuration file".

## Installation

`dcgmf` needs Python 3.9 or newer, with NumPy and SciPy. The test suite has so far been run on Python 3.9. Install it from a clone, so that every results file records the git commit of the code that produced it:

```bash
git clone https://github.com/hsable/dcgmf.git dcgmf
cd dcgmf
python3 -m venv .venv
.venv/bin/pip install -e ".[test]"
.venv/bin/python -m pytest -q
```

This installs the command `dcgmf` in `.venv/bin`. With `-e` the installation follows the source folder, so a change to the code takes effect at the next run.

## Quick start

A calculation is described by a JSON configuration file. A small phase diagram of the 6×1 cluster:

```json
{
  "mode": "phase_diagram",
  "cluster": {"Lx": 6, "Ly": 1},
  "nmax": 4,
  "J":  {"start": 0.0, "stop": 0.15, "step": 0.005},
  "mu": {"start": 0.5, "stop": 2.5,  "step": 0.01},
  "scf": {"energy_mode": "input_boundary"},
  "output": "phase_diagram_6x1.jsonl"
}
```

```bash
dcgmf check phase_diagram_6x1.json             # sizes and memory estimate; runs nothing
dcgmf run phase_diagram_6x1.json --workers 4   # writes phase_diagram_6x1.jsonl and .log
dcgmf export phase_diagram_6x1.jsonl           # plain-text tables
```

This example is `examples/phase_diagram_6x1.json`. It ran in 25 s with 4 workers on an 8-core workstation.

A scan in $J$ at one chemical potential is the same kind of calculation, with a single value in `"mu"`. Every sector of every $J$ is stored, so `dcgmf export results.jsonl --mu 1.1 1.4` gives the tables at other chemical potentials without a new run.

The same calculation from Python:

```python
from dcgmf import Cluster, run_sector_search

search = run_sector_search(
    Cluster(6), nmax=4,
    J_values=[0.02, 0.06, 0.10, 0.14], mu_values=[1.25],
    N_values=range(8, 19), workers=4,
)
for point in search.points:
    print(point.J, point.N_best, point.chi_mean_abs, point.kappa)
```

With `workers` above 1, worker processes are started. Run such code from a script file with the usual `if __name__ == "__main__":` guard.

## Charge gaps at integer filling

The mode `"gaps"` computes the charge gap at integer filling $n$. Let $E(N,P)$ be the lowest energy at fixed particle number $N$, fixed dipole moment $P$ and $\mu=0$. The reference is $N=nL_x$ and $P=0$, the homogeneous state:

$$
\Delta_c=E(N+1,0)+E(N-1,0)-2E(N,0).
$$

Here $P$ counts one boson moved one site to the right as $+1$. In terms of the label $p_x$ used elsewhere, $P=-p_x/2$.

- **Fields off.** Every boundary term of the cluster Hamiltonian moves one boson across a bond, which changes $P$. At fixed $P$ no boundary term survives, so these are exact energies of the open cluster with the fields switched off. No self-consistency is involved.
- **Even $L_x$.** With an even number of sites, $N\pm1$ is odd, and one extra boson or hole cannot sit symmetrically. The charge gap at $P=0$ then does not exist and is written as missing.
- **Charge gap with $P$ relaxed.** This variant uses the lowest energy over all $P$ at $N\pm1$. It exists for every $L_x$ and is never larger than the gap at $P=0$.
- **Scope.** Clusters with one row only, and $1\le n\le n_{\max}-1$.
- **No dipole gap.** Once the bond fields are nonzero, the self-consistent cluster state mixes several dipole sectors, so it has no definite $P$ to serve as reference. The dipole gap is therefore not computed. The charge gap with $P$ relaxed depends only on $N$, which the cluster Hamiltonian conserves.

```json
{
  "mode": "gaps",
  "cluster": {"Lx": 7},
  "nmax": 4,
  "filling": 2,
  "J": {"start": 0.0, "stop": 0.15, "step": 0.005},
  "output": "gaps_7x1.jsonl"
}
```

```bash
dcgmf run gaps_7x1.json --workers 4    # 31 values of J in 1.6 s on an 8-core workstation
dcgmf export gaps_7x1.jsonl            # writes gaps.dat
```

Each cluster size is a separate calculation; a finite-size study runs one configuration per $L_x$. At $J=0$ the gap is exactly $\Delta_c=U$. From Python, use `run_gap_scan(Cluster(7), nmax=4, filling=2, J_values=[...])`.

## Running on a cluster

`dcgmf run` uses one node. It shares the $(J,N)$ sectors among worker processes, one per core, and needs neither MPI nor `srun`. Without `--workers` it takes the number of workers from `SLURM_CPUS_PER_TASK`.

- **Time limits:** each sector is saved as soon as it finishes. `dcgmf run CONFIG --resume` continues a stopped run, so the same line serves for the first submission and every resubmission. A file made with other inputs or another git commit is refused.
- **Splitting:** `dcgmf run CONFIG --part I --parts K` runs part `I` (counted from 0) of a scan split into `K` parts, for example as a Slurm job array. Part `I` takes the $J$ values at positions $I, I+K, I+2K,\dots$ with every $N$, and writes its own file such as `results.part3of8.jsonl`. `dcgmf export` combines the parts.

[examples/](examples/) has ready Slurm scripts for one node, for a job array and for the benchmark below, with a guide in [examples/README.md](examples/README.md).

## Configuration file

| Key | Required | Form | Default |
|---|---|---|---|
| `mode` | yes | `"phase_diagram"` (select a sector at each $\mu$), `"fixed_N"` (sectors only, at $\mu=0$) or `"gaps"` (charge gaps at integer filling) | |
| `cluster` | yes | `{"Lx": ≥2, "Ly": ≥1}` | `Ly` = 1 |
| `nmax` | yes | largest occupation of a site, ≥ 1 | |
| `U` | no | number > 0 | 1 |
| `J` | yes | number, list, or range `{"start", "stop", "step"}`, all ≥ 0 | |
| `mu` | in `phase_diagram` mode | as `J` | |
| `N` | in `fixed_N` mode | integer, list, `"all"`, `{"start", "stop"}`, or `{"near_filling": f, "half_width": k}` | `"all"` in `phase_diagram` mode |
| `filling` | in `gaps` mode only | bosons per site, from 1 to `nmax - 1` | |
| `window` | no | dipole window `{"px_min", "px_max", "py_min", "py_max"}` | none |
| `initial_fields` | no | list of numbers, or of pairs `[x, y]` | `[0.05, 0.3, 1.0]` |
| `scf` | no | `alpha` (mixing), `eps_chi`, `eps_E`, `t_max`, `kappa`, `seed`, `energy_mode`, `alternating_window`, `dense_limit` | 1, 1e-8, 1e-8, 10000, 1, 0, `"input_boundary"`, 5, 100 |
| `output` | no | results file | `results.jsonl` |
| `log` | no | run log | the results file with `.log` |
| `notes` | no | text, or a list of lines, copied into the results | |

Rules:
- **Gaps mode** uses `cluster` (one row), `nmax`, `U`, `J`, `filling`, `output`, `log` and `notes`. Of `scf` it uses only `seed` and `dense_limit`; the other keys are refused there.
- **Ranges** include both ends and are rounded to 12 decimals.
- **Relative paths** are taken from the folder of the configuration file.
- **Mistakes:** unknown or repeated keys are errors, and a misspelled key gets a suggestion.
- **Dipole window:** the labels are $p_x=\sum_{x,y}(L_x-1-2x)\thinspace n_{x,y}$ and $p_y=\sum_{x,y}(L_y-1-2y)\thinspace n_{x,y}$.

The full description is at the top of [src/dcgmf/config.py](src/dcgmf/config.py).

## Output

**Results file.** JSON Lines: one record per line. The key `record` gives its type.

| `record` | Contents |
|---|---|
| `header` | Software version, git commit and whether the source had uncommitted changes, Python, NumPy and SciPy versions, every input, and the configuration as written |
| `run` | One self-consistent run, with the fields listed below |
| `sector` | One $(J,N)$ sector: `E_N`, which run was the best, and its status |
| `point` | One $(J,\mu)$: `mu`, `Omega`, `N_best`, `filling`, `tie`, and the plateau and compressibility values below |
| `gap` | In `gaps` mode, one $J$: the energies of the five sectors, $\mu_c^\pm$, both charge gaps, and the labels of the lowest states at $N\pm1$ |
| `resume` | Where a stopped run was continued |
| `summary` | Last line, written only when the calculation has finished |

Each run record holds the following fields. Arrays are indexed as given; `chi_x[y][m]` is the bond from site $m$ to $m+1$ in row $y$.

| Field | Meaning |
|---|---|
| `Lx`, `Ly`, `nmax`, `N`, `J`, `U`, `kappa`, `px_min` … `py_max`, `chi_init_x`, `chi_init_y` | Parameters |
| `dimension`, `converged`, `status`, `iterations` | Basis size and how the run ended |
| `residual_chi`, `residual_E`, `eigen_residual`, `gap`, `near_degenerate` | Convergence and accuracy |
| `E0`, `E_const`, `E_total`, `E_total_per_site` | Energies at $\mu=0$ |
| `density[y][x]`, `chi_x[y][m]`, `chi_y[x][m]` | Site densities and bond fields |
| `chi_x_mean_abs`, `chi_y_mean_abs`, `chi_mean_abs` | Mean of $\lvert\chi\rvert$ over the $x$ bonds, the $y$ bonds and all bonds ($\bar\chi$) |
| `px_mean`, `px_var`, `py_mean`, `py_var` | Mean and variance of the dipole labels $p_x$, $p_y$. With $P=\sum_x x\thinspace n_x$ at fixed $N$, $p_x=(L_x-1)N-2P$, so $\langle P^2\rangle-\langle P\rangle^2$ is `px_var`/4 |
| `px_row_mean[y]`, `px_row_var[y]`, `py_column_mean[x]`, `py_column_var[x]` | The same for each row and each column |
| `onsite_var[y][x]`, `onsite_var_mean` | $\langle n^2\rangle-\langle n\rangle^2$ at each site, and its average |
| `degeneracy`, `degenerate_states` | Number of degenerate ground states, and the fields, density and on-site variance of each |

Values that do not exist, and NaN, are written as `null`. Numbers keep all 17 significant digits.

**Tables.** `dcgmf export RESULTS... [--mu MU ...] [--chi-threshold X]` writes plain-text tables with a commented header that lists every column and the provenance of the data:

| Table | One line per | Main columns |
|---|---|---|
| `sectors.dat` | $(J,N)$ | $E_N$, $\bar\chi$, degeneracy, iterations, basis dimension |
| `phase_diagram.dat` | $(J,\mu)$ | $N_{\rm best}$, filling, $\bar\chi$, $\Omega$, $\langle p\rangle$, $\mathrm{Var}\thinspace p$, on-site variance, compressibility, plateau edges, charge gap $E_{N+1}+E_{N-1}-2E_N$ of $N_{\rm best}$ |
| `profiles.dat` | site, for each $(J,\mu)$ | density, on-site variance, $\chi_x$ and $\chi_y$ of the bonds starting at the site |
| `chi_onset.dat` | $\mu$ | the $J$ interval in which $\bar\chi$ first rises above a threshold (default $10^{-6}$) |
| `gaps.dat` (`gaps` mode) | $J$ | $\Delta_c$ at $P=0$, $\mu_c^\pm$, $\Delta_c$ with $P$ relaxed and its $\mu^\pm$, $E(N,0)$ |

Blocks of constant $J$ are separated by blank lines.

**Compressibility.** At one $J$, the selected sector $N^\ast$ stays selected on a plateau $\mu_-<\mu<\mu_+$. Two forms are written:
- **Window form:** $\kappa=[N(\mu^\ast+\delta\mu)-N(\mu^\ast-\delta\mu)]/(2N_s\thinspace\delta\mu)$, with $\delta\mu$ grown until $N$ changes on both sides of $\mu^\ast$.
- **Plateau form:** $\kappa_{\rm plateau}=(N_{\rm above}-N_{\rm below})/(2N_s(\mu_+-\mu_-))$, which is $1/(N_s(\mu_+-\mu_-))$ when both neighbouring steps change $N$ by one.

With equally spaced steps, the window form equals the plateau form at an edge of the plateau and twice it at the middle. Values that would need sectors outside the computed $N$ range are left empty.

**Dipole moment of a row.** $P_x^{(r)}=\sum_x(L_x-1-2x)\thinspace n_{x,r}=2\sum_{i=1}^{L_x}(L_x-i)(n_{i,r}-\bar n_r)$. The row values add up to $p_x$. Every term inside the cluster conserves $p_x$, so $\mathrm{Var}\thinspace p_x=0$ when all fields vanish.

## Performance

Measured on a desktop workstation (Intel Core i7-6700, 4 cores, 16 GB of memory):

| Calculation | Work | Workers | Wall time | Peak memory |
|---|---|---|---|---|
| 3×3, $n_{\max}=4$: $J=0$ to $0.15$ in steps of $0.01$, $N=14$ to $22$ | 144 sectors, 432 runs | 3 | 52.5 min | 1.4 GB in total |
| 6×1, $n_{\max}=4$: `examples/phase_diagram_6x1.json` | 31 values of $J$, every $N$ | 4 | 25 s | |
| 7×1, $n_{\max}=4$, gaps: `examples/gaps_7x1.json` | 31 values of $J$ | 4 | 1.6 s | |

A single run of the largest 3×3 sector ($N=18$, 180,325 basis states) takes about 26 s on one core and 0.3 to 0.45 GB. `examples/benchmark_3x3.sbatch` repeats this measurement on a compute node.

`dcgmf check` gives the basis dimension of every sector and a rough memory estimate per worker, without running anything. With $n_{\max}=4$ at two bosons per site:

| Cluster | Basis states of the largest sector | Estimate per worker |
|---|---|---|
| 6×1 | 1,751 | 0.1 GB |
| 9×1, 3×3 | 180,325 | 0.6 GB |
| 12×1, 4×3 | 19,611,175 | 59 GB |

The estimate is deliberately generous: the 3×3 runs above used less than its 0.6 GB. Clusters of the size of 4×3 need a large-memory node.

## Tests

```bash
python -m pytest -q
```

The tests cover:
- the basis, the operators, the solver and the self-consistency loop, including analytic two-site results;
- the sector search, the configuration file and the results file;
- the command line, the derived quantities and the example scripts.

## Repository layout

| Path | Contents |
|---|---|
| `src/dcgmf/` | The package: `basis`, `operators`, `solver`, `scf`, `sectors`, `observables`, `gaps`, `config`, `output`, `export`, `cli` |
| `tests/` | The test suite |
| `examples/` | Example configurations and Slurm scripts |

## Background

The cluster approach in `dcgmf` is inspired by earlier work on the cluster Gutzwiller mean-field method for the Bose-Hubbard model and related models [1–3]. Readers new to the method may refer to these works for its application to lattice models.

The present implementation, however, is formulated for the dipole-conserving Bose-Hubbard model. The cluster couples to its surroundings through self-consistent bond fields of the correlated hop. With these fields, the cluster Hamiltonian conserves the particle number, so the problem splits into separate particle-number sectors that are solved on their own, as described under [Method](#method). `dcgmf` uses this conservation throughout: it keeps the basis small, and each sector is computed once and then compared at every chemical potential.

1. R. Bai, S. Bandyopadhyay, S. Pal, K. Suthar, and D. Angom, *Bosonic quantum Hall states in single-layer two-dimensional optical lattices*, Phys. Rev. A **98**, 023606 (2018). https://doi.org/10.1103/PhysRevA.98.023606
2. S. Bandyopadhyay, H. Sable, D. Gaur, R. Bai, S. Mukerjee, and D. Angom, *Quantum phases of dipolar bosons in a multilayer optical lattice*, Phys. Rev. A **106**, 043301 (2022). https://doi.org/10.1103/PhysRevA.106.043301
3. D. Gaur, H. Sable, and D. Angom, *Exact diagonalization using hierarchical wave functions and calculation of topological entanglement entropy*, Phys. Rev. A **110**, 043305 (2024). https://doi.org/10.1103/PhysRevA.110.043305

## Citation

If you use `dcgmf`, please cite it as given in [CITATION.cff](CITATION.cff), which GitHub also shows under "Cite this repository". A paper describing the method is in preparation, and its reference will be added here.

The software is archived on Zenodo under the DOI [10.5281/zenodo.25578873](https://doi.org/10.5281/zenodo.25578873), which always points to the latest version; the DOI of each individual version is listed there.

## License

`dcgmf` is released under the MIT License; see [LICENSE](LICENSE).
