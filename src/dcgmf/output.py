"""Machine-readable results in JSON Lines.

A results file holds one JSON object per line. The key ``"record"`` says what each line is:

=============  ======================================================================
``record``     Contents
=============  ======================================================================
``header``     First line: software version, git commit, all inputs.
``run``        One self-consistent run: parameters, convergence, energies, measured values.
``sector``     One ``(J, N)`` sector: ``E_N`` and which of its runs was the best.
``point``      One ``(J, mu)`` of a phase diagram: ``mu``, ``Omega``, ``N_best``, ...
``gap``        In ``gaps`` mode: the charge gaps at one ``J`` (see ``gaps.py``).
``resume``     A stopped calculation was continued from here (``dcgmf run --resume``).
``summary``    Last line, written only when the calculation has finished.
=============  ======================================================================

The ``run`` lines of a sector and its ``sector`` line are written together as soon as the
sector finishes, and are saved to disk at once. A file whose last line is not a ``summary``
comes from a calculation that did not finish, but every sector in it is complete.

A stopped calculation can be continued (``scan_for_resume``). The file is cut after its last
``header``, ``sector``, ``gap`` or ``resume`` line, which removes a line cut off in the middle,
the run lines of a sector that did not finish, and any ``point`` lines. The kept sectors are read back
as Python objects (``sector_from_records``), so that the continued calculation selects its
sectors exactly as an uninterrupted one would.

When a scan is split into parts (``dcgmf run --part i --parts k``), the header records the part
in ``part``: its index, the number of parts, and all ``J`` values of the configuration. The
``inputs`` then hold the ``J`` values of this part only.

JSON has no NaN or infinity, so such values are written as ``null``. Values that do not exist
are also ``null``, for example ``residual_E`` after a single iteration.

Format versions: version 2 added the dipole labels of each row and column and the on-site
number fluctuations to each ``run`` line, the on-site fluctuations to each degenerate state,
and the plateau and compressibility values to each ``point`` line.
Files of version 1 lack these values; ``dcgmf export`` writes them as missing. Version 3 added
the ``gap`` lines of ``gaps`` mode and the number of them in the ``summary``.
"""

from __future__ import annotations

import dataclasses
import json
import math
import platform
import subprocess
import warnings
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple, Union

import numpy as np
import scipy

from ._version import __version__
from .gaps import GapResult, gap_from_values
from .scf import DegenerateState, ScfResult
from .sectors import MuPoint, SectorResult

# Name and version of this file layout. The version changes if the layout changes.
FORMAT_NAME = "dcgmf-jsonl"
FORMAT_VERSION = 3

# The main fields of each run.
MAIN_RUN_FIELDS = (
    "Lx", "Ly", "nmax", "N", "J", "U", "kappa",
    "px_min", "px_max", "py_min", "py_max",
    "chi_init_x", "chi_init_y",
    "dimension",
    "converged", "iterations",
    "residual_chi", "residual_E",
    "eigen_residual", "gap", "near_degenerate",
    "E0", "E_const", "E_total", "E_total_per_site",
    "density", "chi_x", "chi_y",
    "chi_x_mean_abs", "chi_y_mean_abs", "chi_mean_abs",
    "px_mean", "px_var", "py_mean", "py_var",
)  # fmt: skip

# Further fields of each run: how it ended, its degenerate ground states, the dipole label of
# each row and column, and the on-site fluctuations.
EXTRA_RUN_FIELDS = (
    "mu", "energy_mode", "seed", "status",
    "degeneracy", "first_degenerate_iteration", "degenerate_iterations",
    "px_row_mean", "px_row_var", "py_column_mean", "py_column_var",
    "onsite_var", "onsite_var_mean",
)  # fmt: skip

# Folder of the package source, used to find its git commit.
_PACKAGE_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------------------------------
# Conversion to plain JSON values
# ---------------------------------------------------------------------------------------
def plain(value):
    """Return ``value`` built only from types that JSON can hold.

    Arrays become nested lists, NumPy numbers become Python numbers, and NaN or infinity
    becomes ``None``. Any other type is an error, so nothing is written in a lossy form.
    """
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        value = value.item()  # NumPy number or bool to the Python equivalent.
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    raise TypeError(f"cannot write a value of type {type(value).__name__} to a results file")


# ---------------------------------------------------------------------------------------
# Software version and git commit
# ---------------------------------------------------------------------------------------
def _git(*arguments: str) -> Optional[str]:
    """Run a git command in the package folder, and return its output or ``None`` on failure."""
    try:
        completed = subprocess.run(
            ["git", "-C", str(_PACKAGE_DIR), *arguments],
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return None  # git is not installed, or did not answer.
    return completed.stdout if completed.returncode == 0 else None


def source_revision() -> Tuple[Optional[str], Optional[bool]]:
    """Return the git commit of the package source, and whether the source differs from it.

    Both are ``None`` when the package does not run from a git clone, for example after an
    installation from a built archive.
    """
    # Step 1: the package files must be tracked by the repository. Otherwise the folder could
    # sit inside an unrelated repository, whose commit says nothing about this code.
    if _git("ls-files", "--error-unmatch", "__init__.py") is None:
        return None, None

    # Step 2: the commit that is checked out.
    commit = _git("rev-parse", "HEAD")
    if commit is None:
        return None, None

    # Step 3: changed or new files in the package folder mean that the results come from
    # code that is not exactly the recorded commit.
    status = _git("status", "--porcelain", "--untracked-files=all", "--", ".")
    modified = None if status is None else bool(status.strip())
    return commit.strip(), modified


def provenance() -> dict:
    """Return the software versions recorded in every results file."""
    commit, modified = source_revision()
    return {
        "software_version": __version__,
        "git_commit": commit,
        "source_modified": modified,
        "python_version": platform.python_version(),
        "numpy_version": np.__version__,
        "scipy_version": scipy.__version__,
    }


def _now() -> str:
    """Return the current time in UTC, to the second."""
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------------------------------
# Records
# ---------------------------------------------------------------------------------------
def header_record(
    mode: str,
    inputs: dict,
    config_as_written: Optional[dict],
    workers: int,
    part: Optional[dict] = None,
) -> dict:
    """Return the first line of a results file.

    ``inputs`` holds every input with defaults filled in and ranges expanded.
    ``config_as_written`` is the configuration file exactly as read, or ``None``.
    ``part`` describes the part of a split scan, or is ``None`` for a whole scan.
    """
    return plain(
        {
            "record": "header",
            "format": FORMAT_NAME,
            "format_version": FORMAT_VERSION,
            **provenance(),
            "mode": mode,
            "started": _now(),
            "workers": workers,
            "part": part,
            "inputs": inputs,
            "config_as_written": config_as_written,
        }
    )


def resume_record(workers: int, kept_sectors: int, dropped_lines: int, remaining_sectors: int) -> dict:
    """Return the line that marks where a stopped calculation was continued."""
    return plain(
        {
            "record": "resume",
            **provenance(),
            "resumed": _now(),
            "workers": workers,
            "kept_sectors": kept_sectors,
            "dropped_lines": dropped_lines,
            "remaining_sectors": remaining_sectors,
        }
    )


def run_record(run: ScfResult) -> dict:
    """Return the line of one self-consistent run."""
    record = {"record": "run"}
    for name in MAIN_RUN_FIELDS + EXTRA_RUN_FIELDS:
        record[name] = getattr(run, name)

    # Each degenerate ground state on its own. The averaged values are the fields above.
    states = run.degenerate_states
    record["degenerate_states"] = (
        None
        if states is None
        else [
            {
                "chi_x": state.chi_x,
                "chi_y": state.chi_y,
                "chi_mean_abs": state.chi_mean_abs,
                "density": state.density,
                "onsite_var": state.onsite_var,
            }
            for state in states
        ]
    )
    return plain(record)


def sector_record(sector: SectorResult) -> dict:
    """Return the line of one ``(J, N)`` sector.

    ``best_run`` is the position of the best run among the sector's runs, which follow the
    order of the initial fields. The ``best_`` values describe that run.
    """
    best = sector.best
    best_index = None if best is None else [run is best for run in sector.runs].index(True)
    return plain(
        {
            "record": "sector",
            "J": sector.J,
            "N": sector.N,
            "dimension": sector.runs[0].dimension if sector.runs else 0,
            "failed": sector.failed,
            "failure_reasons": list(sector.failure_reasons),
            "E_N": sector.E_N,
            "runs": len(sector.runs),
            "converged_runs": sum(run.converged for run in sector.runs),
            "best_run": best_index,
            "best_status": None if best is None else best.status,
            "best_iterations": None if best is None else best.iterations,
            "best_chi_mean_abs": None if best is None else best.chi_mean_abs,
            "best_degeneracy": None if best is None else best.degeneracy,
        }
    )


def point_record(point: MuPoint) -> dict:
    """Return the line of one ``(J, mu)`` of a phase diagram."""
    return plain({"record": "point", **dataclasses.asdict(point)})


def gap_record(result: GapResult) -> dict:
    """Return the line of the charge gaps at one ``J``."""
    return plain({"record": "gap", **dataclasses.asdict(result)})


def summary_record(
    elapsed_seconds: float,
    sectors: Iterable[SectorResult],
    points: int,
    resumes: int = 0,
    gaps: int = 0,
) -> dict:
    """Return the last line of a results file, which marks the calculation as finished.

    ``elapsed_seconds`` is the time of the last session only, after ``resumes`` continuations.
    ``gaps`` is the number of ``gap`` lines (``gaps`` mode).
    """
    sectors = list(sectors)
    return plain(
        {
            "record": "summary",
            "finished": _now(),
            "elapsed_seconds": round(elapsed_seconds, 1),
            "resumes": resumes,
            "gaps": gaps,
            "sectors": len(sectors),
            "failed_sectors": sum(sector.failed for sector in sectors),
            "runs": sum(len(sector.runs) for sector in sectors),
            "converged_runs": sum(run.converged for sector in sectors for run in sector.runs),
            "points": points,
        }
    )


# ---------------------------------------------------------------------------------------
# Writing and reading
# ---------------------------------------------------------------------------------------
class JsonlWriter:
    """Write records to a results file, one JSON object per line.

    An existing file is replaced only if ``overwrite`` is true. With ``continue_at``, the
    existing file is instead cut to that many bytes and continued (see ``scan_for_resume``).
    Each call to ``write`` saves the line at once unless ``flush=False``, so a job that is
    stopped keeps what it wrote.
    """

    def __init__(
        self, path: Union[str, Path], overwrite: bool = False, continue_at: Optional[int] = None
    ) -> None:
        self.path = Path(path)
        if continue_at is not None:
            # Cut off what follows the last complete sector, then write after it.
            self._file = open(self.path, "r+", encoding="utf-8")
            self._file.truncate(continue_at)
            self._file.seek(0, 2)
        else:
            # Mode "x" creates the file and fails if it exists already.
            self._file = open(self.path, "w" if overwrite else "x", encoding="utf-8")

    def write(self, record: dict, flush: bool = True) -> None:
        """Write one record as one line."""
        # allow_nan=False makes sure that no invalid JSON is ever written.
        self._file.write(json.dumps(plain(record), allow_nan=False) + "\n")
        if flush:
            self._file.flush()

    def flush(self) -> None:
        """Save everything written so far."""
        self._file.flush()

    def close(self) -> None:
        self._file.close()

    def __enter__(self) -> "JsonlWriter":
        return self

    def __exit__(self, *exception) -> None:
        self.close()


def read_records(path: Union[str, Path]) -> List[dict]:
    """Read every record of a results file.

    A job stopped while writing can leave an incomplete last line. That line is skipped with a
    warning. A damaged line anywhere else, or a missing header, is an error.
    """
    path = Path(path)
    lines = path.read_text(encoding="utf-8").splitlines()

    records = []
    for number, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError as error:
            if number == len(lines):
                warnings.warn(f"{path}: skipped the incomplete last line {number}")
                continue
            raise ValueError(f"{path}, line {number}: not valid JSON ({error.msg})") from None

    _check_header(path, records)
    return records


def _check_header(path: Path, records: List[dict]) -> None:
    """Raise an error unless the first record is the header of a dcgmf results file."""
    if not records or records[0].get("record") != "header":
        raise ValueError(f"{path}: the first line is not a header record")
    if records[0].get("format") != FORMAT_NAME:
        raise ValueError(f"{path}: not a dcgmf results file")


# ---------------------------------------------------------------------------------------
# Reading runs and sectors back, and continuing a stopped calculation
# ---------------------------------------------------------------------------------------
# Fields of a run that hold arrays. Everything else is a plain number, text or list.
_ARRAY_FIELDS = (
    "density", "chi_x", "chi_y",
    "px_row_mean", "px_row_var", "py_column_mean", "py_column_var", "onsite_var",
)  # fmt: skip


def _array(value) -> Optional[np.ndarray]:
    """Return a stored array as a NumPy array; ``null`` entries (NaN) become NaN."""
    return None if value is None else np.array(value, dtype=float)


def run_from_record(record: dict) -> ScfResult:
    """Return the run that a ``run`` line describes: the inverse of ``run_record``.

    Values missing from older files are ``None``. Values written as ``null`` because they
    were NaN or infinite come back as ``None``.
    """
    values = {}
    for item in dataclasses.fields(ScfResult):
        name = item.name
        if name == "degenerate_states":
            continue
        if name not in record:
            continue  # An older file: the field keeps its default.
        values[name] = _array(record[name]) if name in _ARRAY_FIELDS else record[name]

    # Each degenerate ground state, with the same arrays.
    states = record.get("degenerate_states")
    if states is not None:
        values["degenerate_states"] = [
            DegenerateState(
                chi_x=_array(state["chi_x"]),
                chi_y=_array(state["chi_y"]),
                chi_mean_abs=state["chi_mean_abs"],
                density=_array(state["density"]),
                onsite_var=_array(state.get("onsite_var")),
            )
            for state in states
        ]
    return ScfResult(**values)


def sector_from_records(sector: dict, runs: List[dict]) -> SectorResult:
    """Return the sector that a ``sector`` line and the ``run`` lines before it describe."""
    if len(runs) != sector["runs"]:
        raise ValueError(
            f"the sector at {(sector['J'], sector['N'])} has {sector['runs']} runs, but "
            f"{len(runs)} run lines come before it"
        )
    results = tuple(run_from_record(run) for run in runs)
    best = None if sector["best_run"] is None else results[sector["best_run"]]
    return SectorResult(sector["J"], sector["N"], results, best, tuple(sector["failure_reasons"]))


@dataclass
class ResumeState:
    """What a results file holds when a calculation is to be continued."""

    header: dict
    finished: bool  # The file ends with a summary: there is nothing left to do.
    sectors: Dict[Tuple[float, int], SectorResult]  # Complete sectors, by (J, N).
    keep_bytes: int  # The file is cut to this length before it is continued.
    dropped_lines: int  # Lines after the cut: a cut-off line, unfinished sectors, points.
    resumes: int  # Number of earlier continuations.
    gaps: Dict[float, GapResult] = dataclasses.field(default_factory=dict)  # By J, "gaps" mode.


def scan_for_resume(path: Union[str, Path]) -> Optional[ResumeState]:
    """Read a results file that is to be continued.

    Returns ``None`` for an empty file, which a job stopped before it wrote its header can
    leave behind. A damaged line before the last complete sector is an error, because the
    file cannot then be trusted.
    """
    path = Path(path)
    data = path.read_bytes()
    if not data.strip():
        return None

    # Step 1: read the complete lines, and remember where each one ends. A last line without
    # its newline was cut off while being written.
    pieces = data.split(b"\n")
    complete, tail = pieces[:-1], pieces[-1]
    records: List[Tuple[dict, int]] = []
    offset = 0
    for number, raw in enumerate(complete, start=1):
        offset += len(raw) + 1
        if not raw.strip():
            continue
        try:
            records.append((json.loads(raw), offset))
        except json.JSONDecodeError as error:
            raise ValueError(f"{path}, line {number}: not valid JSON ({error.msg})") from None
    _check_header(path, [record for record, _ in records])

    # Step 2: a finished file needs nothing more.
    if records[-1][0].get("record") == "summary":
        return ResumeState(records[0][0], True, {}, len(data), 0, 0)

    # Step 3: keep everything up to the last header, sector, gap or resume line.
    complete_kinds = ("header", "sector", "gap", "resume")
    last = max(i for i, (record, _) in enumerate(records) if record["record"] in complete_kinds)
    kept, keep_bytes = records[: last + 1], records[last][1]
    dropped = len(records) - (last + 1) + (1 if tail.strip() else 0)

    # Step 4: rebuild the kept sectors (or gap results) from their lines.
    sectors: Dict[Tuple[float, int], SectorResult] = {}
    gaps: Dict[float, GapResult] = {}
    pending: List[dict] = []
    resumes = 0
    for record, _ in kept[1:]:
        kind = record["record"]
        if kind == "run":
            pending.append(record)
        elif kind == "sector":
            sector = sector_from_records(record, pending)
            sectors[(sector.J, sector.N)] = sector
            pending = []
        elif kind == "gap":
            result = gap_from_values(record)
            gaps[result.J] = result
        elif kind == "resume":
            if pending:  # A continuation always starts after a complete sector.
                raise ValueError(f"{path}: run lines without their sector come before a resume line")
            resumes += 1
        else:
            raise ValueError(f"{path}: a {kind} line comes before the last sector")
    return ResumeState(records[0][0], False, sectors, keep_bytes, dropped, resumes, gaps)
