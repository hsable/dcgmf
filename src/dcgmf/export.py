"""Tables for gnuplot, made from JSON Lines results files (the command ``dcgmf export``).

Four tables are written, with blank lines between blocks, so that gnuplot can draw them as maps
(``splot ... with pm3d``) or as lines:

* ``sectors.dat``: the best run of every ``(J, N)`` sector.
* ``phase_diagram.dat``: the selected sector at every ``(J, mu)``, with the values of its run,
  the plateau of ``N_best`` and the compressibility. One block per ``J``.
* ``profiles.dat``: the density, the on-site fluctuation and the bond fields at every site, for
  every ``(J, mu)``. One block per ``(J, mu)`` and ground state.
* ``chi_onset.dat``: for every ``mu``, the ``J`` interval in which ``chi_mean_abs`` first rises
  above a threshold.

Results of ``gaps`` mode give one table instead, ``gaps.dat``: the charge gaps at each ``J``.

The last three need chemical potentials: those of the configuration, or those given to
``dcgmf export --mu``. The selection at each ``(J, mu)`` is made again from the sector energies,
with the same rule as ``dcgmf run``, so any ``mu`` can be chosen after the
run. A value of ``J`` is used only if all of its sectors are in the files; the sectors of an
unfinished run are written to ``sectors.dat`` only.

Several results files can be combined, for example the parts of one scan, if their settings
are the same apart from the values of ``J``. Parts must come from one split; missing parts
are reported by ``missing_parts``. Missing values are written as ``NaN``, which
gnuplot skips. Files of format version 1 lack the values added in version 2 (see
``output.py``); these are written as ``NaN``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

from .observables import (
    DEFAULT_CHI_THRESHOLD,
    ChiOnset,
    Staircase,
    charge_gap,
    chi_onset,
    staircase,
)
from .output import read_records
from .sectors import select_sector

# Inputs that may differ between files that are combined into one table.
_MAY_DIFFER = ("J_values", "config_file", "output", "log", "notes")

# Column descriptions, written at the top of each table.
SECTOR_COLUMNS = (
    "J",
    "N",
    "E_N at mu = 0 (NaN for a failed sector)",
    "chi_mean_abs of the best run: mean of |chi| over all interior bonds",
    "number of degenerate ground states of the best run",
    "alternating: 1 if the best run converged as an alternating pair, otherwise 0",
    "iterations of the best run",
    "number of initial fields whose run converged",
    "basis dimension",
)

# The first ten columns are those of format version 1, so older gnuplot scripts still work.
POINT_COLUMNS = (
    "J",
    "mu",
    "N_best",
    "filling = N_best / (Lx Ly)",
    "chi_mean_abs: mean of |chi| over all bonds, averaged over degenerate ground states",
    "Omega = E_N - mu N",
    "number of degenerate ground states",
    "alternating: 1 if the selected run converged as an alternating pair, otherwise 0",
    "tie: 1 if another sector lies within 1e-10 U of the selected one, otherwise 0",
    "first iteration at which degeneracy was found, 0 if it was never found",
    "px_mean: <p_x>, p_x = sum over sites of (Lx - 1 - 2x) n(x, y)",
    "px_var: <p_x^2> - <p_x>^2",
    "py_mean: <p_y>, p_y = sum over sites of (Ly - 1 - 2y) n(x, y)",
    "py_var: <p_y^2> - <p_y>^2",
    "onsite_var_mean: <n^2> - <n>^2, averaged over the sites",
    "kappa = [N(mu + dmu) - N(mu - dmu)] / (Lx Ly 2 dmu), dmu grown until N changes on both sides",
    "dmu: half-width of the window of column 16",
    "N just below mu - dmu",
    "N just above mu + dmu",
    "kappa_plateau = (N_above - N_below) / (2 Lx Ly (mu_plus - mu_minus))",
    "mu_minus: lower edge of the plateau of N_best at this J",
    "mu_plus: upper edge of the plateau of N_best at this J",
    "N_below: N just below mu_minus",
    "N_above: N just above mu_plus",
    "chi_x_mean_abs: mean of |chi| over the x bonds",
    "chi_y_mean_abs: mean of |chi| over the y bonds (NaN for one row)",
    "charge_gap = E(N_best+1) + E(N_best-1) - 2 E(N_best), energies at mu = 0 "
    "(NaN if N_best+1 or N_best-1 is not in the scan or failed)",
)

PROFILE_COLUMNS = (
    "J",
    "mu",
    "N_best",
    "state: 0 for the equal-weight average of the ground states; 1, 2, ... for each one, "
    "written only if there are several",
    "x",
    "y",
    "density <n> at site (x, y)",
    "onsite_var <n^2> - <n>^2 at site (x, y)",
    "chi_x on the bond from (x, y) to (x+1, y); NaN in the last column of sites",
    "chi_y on the bond from (x, y) to (x, y+1); NaN in the last row of sites",
)

GAP_COLUMNS = (
    "J",
    "Lx",
    "N = filling * Lx",
    "charge_gap at P = 0 = mu_c_plus - mu_c_minus (NaN for even Lx, where P = 0 does not exist at N+-1)",
    "mu_c_plus = E(N+1, P=0) - E(N, P=0)",
    "mu_c_minus = E(N, P=0) - E(N-1, P=0)",
    "charge_gap_relaxed = mu_c_plus_relaxed - mu_c_minus_relaxed",
    "mu_c_plus_relaxed = E(N+1) - E(N, P=0), E(N+1) the lowest over all P",
    "mu_c_minus_relaxed = E(N, P=0) - E(N-1), E(N-1) the lowest over all P",
    "E(N, P=0)",
    "status: 1 if every ground state was found to the required accuracy, otherwise 0",
)

ONSET_COLUMNS = (
    "mu",
    "J_below: last J before the onset, with chi_mean_abs at or below the threshold "
    "(NaN if the first J is already above it)",
    "J_above: first J with chi_mean_abs above the threshold (NaN if there is none)",
    "chi_mean_abs at J_below",
    "chi_mean_abs at J_above",
    "N_best at J_below",
    "N_best at J_above",
)


@dataclass
class Results:
    """The records of one or more results files, indexed for the tables."""

    files: List[Path]
    headers: List[dict]
    sectors: Dict[Tuple[float, int], dict] = field(default_factory=dict)  # By (J, N).
    runs: Dict[Tuple[float, int], List[dict]] = field(default_factory=dict)  # By (J, N).
    points: Dict[Tuple[float, float], dict] = field(default_factory=dict)  # By (J, mu).
    gaps: Dict[float, dict] = field(default_factory=dict)  # By J, "gaps" mode.
    finished: List[bool] = field(default_factory=list)  # Whether each file has a summary.

    @property
    def inputs(self) -> dict:
        """The inputs of the first file. Those that matter agree between all files."""
        return self.headers[0]["inputs"]

    @property
    def n_sites(self) -> int:
        return self.inputs["Lx"] * self.inputs["Ly"]


@dataclass
class TablePoint:
    """The selected sector at one ``(J, mu)``, with the run that represents it."""

    J: float
    mu: float
    Omega: Optional[float] = None
    N_best: Optional[int] = None
    tie: bool = False
    run: Optional[dict] = None  # The run record of the selected sector's best run.
    steps: Optional[Staircase] = None  # Plateau of N_best and the compressibility.
    charge_gap: Optional[float] = None  # E(N_best + 1) + E(N_best - 1) - 2 E(N_best).


# ---------------------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------------------
def _shared_inputs(header: dict) -> dict:
    """Return the inputs that must agree between combined files."""
    return {key: value for key, value in header["inputs"].items() if key not in _MAY_DIFFER}


def load_results(paths: Sequence[Union[str, Path]]) -> Results:
    """Read results files, check that they can be combined, and index their records."""
    if not paths:
        raise ValueError("no results files were given")
    results = Results(files=[Path(path) for path in paths], headers=[])

    for path in results.files:
        records = read_records(path)
        header = records[0]

        # Step 1: every file must describe the same calculation, apart from J.
        if results.headers:
            first, this = _shared_inputs(results.headers[0]), _shared_inputs(header)
            differing = sorted(key for key in set(first) | set(this) if first.get(key) != this.get(key))
            if differing:
                raise ValueError(
                    f"{path} cannot be combined with {results.files[0]}: "
                    f"they differ in {', '.join(differing)}"
                )
        # Parts must come from one split; checked here, before overlapping J values are found.
        results.headers.append(header)
        missing_parts(results)
        results.finished.append(records[-1].get("record") == "summary")

        # Step 2: index the sectors and points. A value found twice means overlapping files.
        # The run lines of a sector come just before its sector line, so they are collected
        # until that line arrives. Run lines left over at the end belong to a sector that was
        # being written when the job stopped, and are ignored.
        pending_runs: List[dict] = []
        for number, record in enumerate(records[1:], start=2):
            kind = record.get("record")
            if kind == "run":
                pending_runs.append(record)
                continue
            if kind == "sector":
                key, table = (record["J"], record["N"]), results.sectors
                if len(pending_runs) != record["runs"]:
                    raise ValueError(
                        f"{path}: the sector at {key} has {record['runs']} runs, but "
                        f"{len(pending_runs)} run lines come before it"
                    )
            elif kind == "point":
                key, table = (record["J"], record["mu"]), results.points
            elif kind == "gap":
                key, table = record["J"], results.gaps
            else:
                continue
            if key in table:
                raise ValueError(f"{path}: the {kind} at {key} appears more than once")
            table[key] = record
            if kind == "sector":
                results.runs[key] = pending_runs
                pending_runs = []
    return results


def missing_parts(results: Results) -> Tuple[Optional[int], List[int]]:
    """Return the number of parts of a split scan and the parts not among the files.

    Returns ``(None, [])`` if no file is a part. Parts of different splits are an error.
    """
    parts = [header.get("part") for header in results.headers if header.get("part")]
    if not parts:
        return None, []
    splits = {(part["count"], tuple(part["all_J_values"])) for part in parts}
    if len(splits) > 1:
        raise ValueError(
            "the files are parts of different splits: their numbers of parts or their lists "
            "of J values differ"
        )
    count = parts[0]["count"]
    present = {part["index"] for part in parts}
    return count, sorted(set(range(count)) - present)


# ---------------------------------------------------------------------------------------
# Selection at each (J, mu)
# ---------------------------------------------------------------------------------------
def complete_J_values(results: Results) -> Tuple[List[float], List[float]]:
    """Return the values of ``J`` that have all their sectors, and those that do not."""
    expected = set(results.inputs["N_values"])
    found: Dict[float, set] = {}
    for J, N in results.sectors:
        found.setdefault(J, set()).add(N)
    complete = sorted(J for J, Ns in found.items() if Ns >= expected)
    incomplete = sorted(J for J, Ns in found.items() if not Ns >= expected)
    return complete, incomplete


def select_points(results: Results, mu_values: Sequence[float]) -> List[TablePoint]:
    """Select the sector at every ``(J, mu)``, for every ``J`` that has all its sectors.

    The rule is that of ``dcgmf run``: the sector with the lowest
    ``E_N - mu N`` among the sectors that did not fail.
    """
    inputs = results.inputs
    capacity = inputs["nmax"] * results.n_sites
    complete, _ = complete_J_values(results)

    points = []
    for J in complete:
        # The energies of the usable sectors at this J.
        energies = {
            N: sector["E_N"]
            for (J_sector, N), sector in results.sectors.items()
            if J_sector == J and not sector["failed"]
        }
        for mu in mu_values:
            if not energies:
                points.append(TablePoint(J, mu))  # No sector converged at this J.
                continue
            omega, N_best, tied = select_sector(energies, mu, inputs["U"])
            sector = results.sectors[(J, N_best)]
            run = results.runs[(J, N_best)][sector["best_run"]]
            steps = staircase(energies, mu, N_best, results.n_sites, capacity, inputs["U"])
            gap = charge_gap(energies, N_best)
            points.append(TablePoint(J, mu, omega, N_best, len(tied) > 1, run, steps, gap))
    return points


# ---------------------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------------------
def _number(value, integer: bool = False) -> str:
    """Format a value for gnuplot, which reads NaN as a missing point."""
    if value is None:
        return "NaN"
    if integer or isinstance(value, bool):
        return str(int(value))
    return f"{value:.12g}"


def _preamble(title: str, results: Results, columns: Sequence[str]) -> List[str]:
    """Return the comment lines at the top of a table: what it is, where it came from."""
    lines = [f"# {title}", "# Made by dcgmf export from:"]
    for path, header in zip(results.files, results.headers):
        # json.dumps writes the values as in the results file: null, true, false.
        part = header.get("part")
        lines.append(
            f"#   {path.name}: software_version {header['software_version']}, "
            f"git_commit {json.dumps(header['git_commit'])}, "
            f"source_modified {json.dumps(header['source_modified'])}, "
            f"format_version {header.get('format_version')}"
            + (f", part {part['index']} of {part['count']}" if part else "")
        )
    # All inputs, on one line. Inputs that may differ between files are taken from the first.
    lines.append("# inputs: " + json.dumps(results.inputs))
    # The inputs of a part hold its own J values only; the whole scan is in its header.
    part = results.headers[0].get("part")
    if part:
        lines.append(
            f"# split scan: {part['count']} parts; J values of the whole scan: "
            + json.dumps(part["all_J_values"])
        )
    lines.append("# Columns:")
    lines += [f"# {number:2d} {text}" for number, text in enumerate(columns, start=1)]
    return lines


def _blocks(rows: Dict[tuple, str]) -> List[str]:
    """Order rows by their keys and put a blank line after each value of ``J``."""
    lines: List[str] = []
    previous_J = None
    for key in sorted(rows):
        if previous_J is not None and key[0] != previous_J:
            lines.append("")
        lines.append(rows[key])
        previous_J = key[0]
    return lines + [""]


def _write(path: Union[str, Path], lines: List[str]) -> Path:
    path = Path(path)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def write_sector_table(results: Results, path: Union[str, Path]) -> Path:
    """Write ``sectors.dat``: the best run of each ``(J, N)``."""
    rows = {}
    for key, sector in results.sectors.items():
        alternating = None if sector["best_status"] is None else sector["best_status"] == "alternating"
        rows[key] = " ".join(
            [
                _number(sector["J"]),
                _number(sector["N"], integer=True),
                _number(sector["E_N"]),
                _number(sector["best_chi_mean_abs"]),
                _number(sector["best_degeneracy"], integer=True),
                _number(alternating, integer=True),
                _number(sector["best_iterations"], integer=True),
                _number(sector["converged_runs"], integer=True),
                _number(sector["dimension"], integer=True),
            ]
        )
    return _write(path, _preamble("Best run of each (J, N) sector", results, SECTOR_COLUMNS) + _blocks(rows))


def _line_columns(results: Results) -> List[str]:
    """Return the descriptions of the per-row and per-column dipole columns.

    A cluster with one row has ``P_y = 0`` in every column, so those columns are left out.
    """
    Lx, Ly = results.inputs["Lx"], results.inputs["Ly"]
    columns = []
    for y in range(Ly):
        columns += [
            f"<P_x(row {y})>, P_x(row y) = sum_x (Lx - 1 - 2x) n(x, y)",
            f"<P_x(row {y})^2> - <P_x(row {y})>^2",
        ]
    for x in range(Lx if Ly >= 2 else 0):
        columns += [
            f"<P_y(column {x})>, P_y(column x) = sum_y (Ly - 1 - 2y) n(x, y)",
            f"<P_y(column {x})^2> - <P_y(column {x})>^2",
        ]
    return columns


def _pairs(means: Optional[list], variances: Optional[list], count: int) -> List[str]:
    """Return mean and variance of each row (or column) in turn, or NaN if they are missing."""
    if means is None or variances is None:
        return ["NaN"] * (2 * count)
    return [_number(value) for pair in zip(means, variances) for value in pair]


def write_point_table(results: Results, points: Sequence[TablePoint], path: Union[str, Path]) -> Path:
    """Write ``phase_diagram.dat``: the selected sector at each ``(J, mu)``."""
    Lx, Ly = results.inputs["Lx"], results.inputs["Ly"]
    rows = {}
    for point in points:
        run, steps = point.run or {}, point.steps
        status = run.get("status")
        alternating = None if status is None else status == "alternating"
        filling = None if point.N_best is None else point.N_best / results.n_sites
        values = [
            _number(point.J),
            _number(point.mu),
            _number(point.N_best, integer=True),
            _number(filling),
            _number(run.get("chi_mean_abs")),
            _number(point.Omega),
            _number(run.get("degeneracy"), integer=True),
            _number(alternating, integer=True),
            _number(point.tie, integer=True),
            _number(run.get("first_degenerate_iteration") or 0, integer=True),
            _number(run.get("px_mean")),
            _number(run.get("px_var")),
            _number(run.get("py_mean")),
            _number(run.get("py_var")),
            _number(run.get("onsite_var_mean")),
        ]
        # The plateau and the compressibility; all missing if no sector converged.
        step_values = [
            "kappa", "delta_mu", "N_window_low", "N_window_high", "kappa_plateau",
            "mu_minus", "mu_plus", "N_below", "N_above",
        ]  # fmt: skip
        for name in step_values:
            value = None if steps is None else getattr(steps, name)
            values.append(_number(value, integer=name.startswith("N_")))
        values += [_number(run.get("chi_x_mean_abs")), _number(run.get("chi_y_mean_abs"))]
        values.append(_number(point.charge_gap))
        # The dipole label of each row, then of each column (columns only with two rows or more).
        values += _pairs(run.get("px_row_mean"), run.get("px_row_var"), Ly)
        if Ly >= 2:
            values += _pairs(run.get("py_column_mean"), run.get("py_column_var"), Lx)
        rows[(point.J, point.mu)] = " ".join(values)

    columns = POINT_COLUMNS + tuple(_line_columns(results))
    title = "Selected sector at each (J, mu)"
    return _write(path, _preamble(title, results, columns) + _blocks(rows))


def _site_rows(point: TablePoint, state: int, values: dict, Lx: int, Ly: int) -> List[str]:
    """Return one line per site for one ground state (or for their average)."""
    density, variance = values.get("density"), values.get("onsite_var")
    chi_x, chi_y = values.get("chi_x"), values.get("chi_y")
    lines = []
    for y in range(Ly):
        for x in range(Lx):
            # chi_x is indexed [y][m] with the bond m from x = m to m + 1, chi_y [x][m].
            bond_x = chi_x[y][x] if chi_x is not None and x < Lx - 1 else None
            bond_y = chi_y[x][y] if chi_y is not None and y < Ly - 1 else None
            lines.append(
                " ".join(
                    [
                        _number(point.J),
                        _number(point.mu),
                        _number(point.N_best, integer=True),
                        str(state),
                        str(x),
                        str(y),
                        _number(None if density is None else density[y][x]),
                        _number(None if variance is None else variance[y][x]),
                        _number(bond_x),
                        _number(bond_y),
                    ]
                )
            )
    return lines


def write_profile_table(results: Results, points: Sequence[TablePoint], path: Union[str, Path]) -> Path:
    """Write ``profiles.dat``: density, on-site fluctuation and bond fields at every site."""
    Lx, Ly = results.inputs["Lx"], results.inputs["Ly"]
    lines = _preamble("Values at each site of the selected run, at each (J, mu)", results, PROFILE_COLUMNS)
    for point in sorted(points, key=lambda point: (point.J, point.mu)):
        if point.run is None:
            continue  # No sector converged at this J.
        # State 0 is the equal-weight average; the separate states follow if there are several.
        blocks = [point.run]
        states = point.run.get("degenerate_states") or []
        if len(states) > 1:
            blocks += states
        for state, values in enumerate(blocks):
            lines += _site_rows(point, state, values, Lx, Ly) + [""]
    return _write(path, lines)


def write_gap_table(results: Results, path: Union[str, Path]) -> Path:
    """Write ``gaps.dat``: the charge gaps at each ``J`` ("gaps" mode).

    The energies are those of the cluster with the fields switched off (see ``gaps.py``). ``P`` is
    the dipole moment with one boson moved one site to the right counted as ``+1``. The rows have
    no blank lines between them, so gnuplot draws them as one line.
    """
    lines = _preamble(
        "Charge gaps at integer filling, cluster with the fields switched off",
        results,
        GAP_COLUMNS,
    )
    for J in sorted(results.gaps):
        gap = results.gaps[J]
        lines.append(
            " ".join(
                [
                    _number(gap["J"]),
                    _number(gap["Lx"], integer=True),
                    _number(gap["N"], integer=True),
                    _number(gap["charge_gap"]),
                    _number(gap["mu_c_plus"]),
                    _number(gap["mu_c_minus"]),
                    _number(gap["charge_gap_relaxed"]),
                    _number(gap["mu_c_plus_relaxed"]),
                    _number(gap["mu_c_minus_relaxed"]),
                    _number(gap["E_N"]),
                    "1" if gap["status"] == "ok" else "0",
                ]
            )
        )
    return _write(path, lines + [""])


def chi_onsets(points: Sequence[TablePoint], threshold: float) -> List[ChiOnset]:
    """Return the onset of ``chi_mean_abs`` along ``J`` for each ``mu``."""
    by_mu: Dict[float, list] = {}
    for point in points:
        chi = None if point.run is None else point.run.get("chi_mean_abs")
        by_mu.setdefault(point.mu, []).append((point.J, chi, point.N_best))
    return [chi_onset(mu, scan, threshold) for mu, scan in sorted(by_mu.items())]


def write_onset_table(
    results: Results, onsets: Sequence[ChiOnset], path: Union[str, Path]
) -> Path:
    """Write ``chi_onset.dat``: the ``J`` interval of the onset of the bond field at each ``mu``."""
    threshold = onsets[0].threshold if onsets else DEFAULT_CHI_THRESHOLD
    title = f"Onset of chi_mean_abs along J at each mu, threshold {threshold:g}"
    lines = _preamble(title, results, ONSET_COLUMNS)
    for onset in onsets:
        lines.append(
            " ".join(
                [
                    _number(onset.mu),
                    _number(onset.J_below),
                    _number(onset.J_above),
                    _number(onset.chi_below),
                    _number(onset.chi_above),
                    _number(onset.N_below, integer=True),
                    _number(onset.N_above, integer=True),
                ]
            )
        )
    return _write(path, lines + [""])
