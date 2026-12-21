"""Search over particle-number sectors.

The search has two stages:

1. **Build a table of sectors.** For each ``(J, N)``, the self-consistency loop runs at ``mu = 0``
   from every initial field. The converged run with the lowest energy defines ``E_N``. A sector
   without a converged run is marked as failed.
2. **Select a sector for each chemical potential.** Within a fixed ``N``, the chemical potential
   only shifts the energy by ``-mu * N``. Each ``mu`` therefore needs no new loop, and selects the
   sector that minimizes ``E_N - mu * N``. The same energies also give the plateau of the
   selected ``N`` and the compressibility (``observables.py``, an addition to the spec).

Sectors at different ``(J, N)`` are independent, so stage 1 can run in parallel processes. The
results do not depend on the number of processes, apart from rounding errors.

``run_sector_table`` runs stage 1 alone, for fixed-``N`` calculations. ``run_sector_search``
runs both stages. Both accept ``on_sector``, a function called with each finished sector, so
that results can be saved while a long search is still running.

Order of the run log: the ``[run]`` messages of each sector are written as soon as the sector
finishes. Sectors finish in the order of the task list, sorted by ``N`` and then by ``J``,
whatever the number of processes. The ``[sector]`` message of each ``(J, mu)`` follows at
the end, sorted by ``J`` and then by ``mu``.
"""

from __future__ import annotations

import logging
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .basis import Basis, Cluster, DipoleWindow
from .observables import staircase
from .operators import ClusterOperators
from .scf import STATUS_ALTERNATING, ScfResult, ScfSettings, fields_label, logger, run_scf

# The default initial fields, used on both the x and the y bonds.
DEFAULT_INITIAL_FIELDS = (0.05, 0.3, 1.0)

# Sectors this close to each other, in units of U, count as a tie.
TIE_TOLERANCE = 1e-10

# Reason recorded for a sector that has no basis states.
STATUS_EMPTY_BASIS = "empty_basis"

# Each worker process uses one numerical thread, so that workers do not compete for cores.
_THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")

# One initial field can be a single number, or a pair (value on x bonds, value on y bonds).
InitialField = Union[float, Tuple[float, float]]

# What a worker returns for one sector: the result and the log messages it produced.
_Outcome = Tuple["SectorResult", List[Tuple[int, str]]]


# ---------------------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class SectorResult:
    """All runs of one ``(J, N)`` sector."""

    J: float
    N: int
    runs: Tuple[ScfResult, ...]  # One run per initial field.
    best: Optional[ScfResult]  # The converged run with the lowest energy, if there is one.
    failure_reasons: Tuple[str, ...]  # Why the sector failed. Empty for a sector that worked.

    @property
    def failed(self) -> bool:
        """True if no run of this sector converged."""
        return self.best is None

    @property
    def E_N(self) -> Optional[float]:
        """Energy of the sector at ``mu = 0``, or ``None`` for a failed sector."""
        return None if self.best is None else self.best.E_total


@dataclass(frozen=True)
class MuPoint:
    """The selected sector at one ``(J, mu)``.

    The fields ``mu``, ``Omega``, ``N_best``, ``filling`` and ``tie`` describe the selection.
    The fields from ``at_window_edge`` to ``chi_init_y`` describe the selected run. The fields
    from ``mu_minus`` on are the plateau of ``N_best`` and the compressibility, described in
    ``observables.py``. If no sector
    converged, every value after ``mu`` is ``None``, except that ``tie`` is ``False``.
    """

    J: float
    mu: float
    Omega: Optional[float]
    N_best: Optional[int]
    filling: Optional[float]
    tie: bool
    tied_N: Tuple[int, ...] = ()  # All sectors within the tie tolerance of the lowest one.
    at_window_edge: bool = False  # True if N_best lies at a limit of the requested N values.
    chi_mean_abs: Optional[float] = None  # Mean of |chi| over all interior bonds.
    degeneracy: Optional[int] = None  # Number of degenerate ground states.
    first_degenerate_iteration: Optional[int] = None  # Where degeneracy was first found.
    run_status: Optional[str] = None  # "converged" or "alternating".
    chi_init_x: Union[float, list, None] = None  # Initial field of the selected run.
    chi_init_y: Union[float, list, None] = None
    # Plateau of N_best and compressibility (see observables.Staircase).
    mu_minus: Optional[float] = None
    mu_plus: Optional[float] = None
    N_below: Optional[int] = None
    N_above: Optional[int] = None
    kappa: Optional[float] = None
    delta_mu: Optional[float] = None
    N_window_low: Optional[int] = None
    N_window_high: Optional[int] = None
    kappa_plateau: Optional[float] = None


@dataclass(frozen=True)
class SectorSearch:
    """Complete result of one sector search."""

    Lx: int
    Ly: int
    nmax: int
    U: float
    energy_mode: str
    J_values: Tuple[float, ...]
    mu_values: Tuple[float, ...]
    N_values: Tuple[int, ...]
    sectors: Dict[Tuple[float, int], SectorResult]  # Indexed by (J, N).
    points: Tuple[MuPoint, ...]  # Ordered by J, then by mu.

    def points_at(self, J: float) -> Tuple[MuPoint, ...]:
        """Return the selected sectors at one value of ``J``."""
        return tuple(point for point in self.points if point.J == J)


# ---------------------------------------------------------------------------------------
# Choosing the sectors to compute
# ---------------------------------------------------------------------------------------
def sectors_near_filling(
    cluster: Cluster, nmax: int, filling: float = 2.0, half_width: int = 4
) -> Tuple[int, ...]:
    """Return the ``N`` within ``half_width`` of ``filling * n_sites``, inside the allowed range."""
    center = int(round(filling * cluster.n_sites))
    lowest = max(center - half_width, 0)
    highest = min(center + half_width, nmax * cluster.n_sites)
    return tuple(range(lowest, highest + 1))


# ---------------------------------------------------------------------------------------
# Stage 1: run one sector
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class _SectorTask:
    """Everything a worker process needs to compute one sector."""

    Lx: int
    Ly: int
    nmax: int
    N: int
    window: Optional[DipoleWindow]
    J: float
    U: float
    initial_fields: Tuple[Tuple[float, float], ...]
    settings: ScfSettings


class _CaptureHandler(logging.Handler):
    """Collect log messages, so that they can be written in a fixed order later."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.records: List[Tuple[int, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.records.append((record.levelno, record.getMessage()))


# The operators of the most recent sector. Tasks are ordered by N, so consecutive tasks of one
# process usually reuse them. Keeping only one sector limits the memory of each process.
_operator_cache: Optional[Tuple[tuple, ClusterOperators]] = None


def _operators_for(task: _SectorTask) -> ClusterOperators:
    """Return the operators of a task's sector, building them only when necessary."""
    global _operator_cache
    key = (task.Lx, task.Ly, task.nmax, task.N, task.window)
    if _operator_cache is None or _operator_cache[0] != key:
        cluster = Cluster(task.Lx, task.Ly)
        _operator_cache = (key, ClusterOperators(Basis(cluster, task.nmax, task.N, task.window)))
    return _operator_cache[1]


def _run_sector_task(task: _SectorTask) -> Tuple[SectorResult, List[Tuple[int, str]]]:
    """Run one sector from all initial fields, and return its result and log messages."""
    # Step 1: collect this sector's log messages. Messages written in a worker process would
    # otherwise be lost, and parallel runs would mix their order. The logger's own handlers
    # are set aside meanwhile: in a serial search they belong to the caller, and would
    # otherwise receive each message twice, now and again when the messages are replayed.
    handler = _CaptureHandler()
    previous_level, previous_propagate = logger.level, logger.propagate
    previous_handlers = list(logger.handlers)
    for existing in previous_handlers:
        logger.removeHandler(existing)
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    try:
        operators = _operators_for(task)

        # Step 2: a dipole window can remove every state of a sector.
        if operators.basis.dimension == 0:
            result = SectorResult(task.J, task.N, (), None, (STATUS_EMPTY_BASIS,))
            return result, handler.records

        # Step 3: run the loop from every initial field at mu = 0.
        runs = tuple(
            run_scf(operators, task.J, task.U, field_x, field_y, settings=task.settings)
            for field_x, field_y in task.initial_fields
        )
    finally:
        logger.removeHandler(handler)
        for existing in previous_handlers:
            logger.addHandler(existing)
        logger.setLevel(previous_level)
        logger.propagate = previous_propagate

    # Step 4: keep the converged run with the lowest energy.
    converged = [run for run in runs if run.converged]
    best = min(converged, key=lambda run: run.E_total) if converged else None
    reasons = () if best is not None else tuple(run.status for run in runs)
    return SectorResult(task.J, task.N, runs, best, reasons), handler.records


def _run_tasks(
    tasks: Sequence,
    workers: int,
    handle: Callable,
    function: Optional[Callable] = None,
) -> None:
    """Run all tasks, in this process or in a pool of worker processes.

    ``function`` is applied to each task; it defaults to running one sector, and must be a
    module-level function so that worker processes can find it. ``handle`` is called in this
    process with each outcome, in the order of ``tasks``, as soon as that outcome and all
    earlier ones are available.
    """
    global _operator_cache
    function = _run_sector_task if function is None else function

    if workers == 1:
        try:
            for task in tasks:
                handle(function(task))
        finally:
            _operator_cache = None  # Release the memory of the last sector.
        return

    # New processes read these variables when they start, so they must be set beforehand.
    saved = {name: os.environ.get(name) for name in _THREAD_VARIABLES}
    os.environ.update({name: "1" for name in _THREAD_VARIABLES})
    try:
        context = multiprocessing.get_context("spawn")
        pool = ProcessPoolExecutor(max_workers=workers, mp_context=context)
        try:
            # map hands back the outcomes in the order of the tasks, however the work was
            # shared. An outcome that finishes early waits until all earlier ones are handled.
            for outcome in pool.map(function, tasks, chunksize=1):
                handle(outcome)
        except BaseException:
            # On an error or Ctrl+C, let the running tasks finish but start no new ones.
            pool.shutdown(wait=True, cancel_futures=True)
            raise
        pool.shutdown(wait=True)
    finally:
        for name, value in saved.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


# ---------------------------------------------------------------------------------------
# Stage 2: select a sector for each chemical potential
# ---------------------------------------------------------------------------------------
def select_sector(
    energies: Dict[int, float], mu: float, U: float
) -> Tuple[float, int, Tuple[int, ...]]:
    """Return ``Omega``, the minimizing ``N``, and every ``N`` tied with the minimum.

    ``energies`` maps each usable ``N`` to ``E_N``. If several sectors have exactly the same
    value, the smallest ``N`` is returned.
    """
    sectors = np.array(sorted(energies))
    values = np.array([energies[int(N)] for N in sectors]) - mu * sectors

    position = int(np.argmin(values))
    omega = float(values[position])
    tied = sectors[values <= omega + TIE_TOLERANCE * U]
    return omega, int(sectors[position]), tuple(int(N) for N in tied)


def _build_point(
    J: float,
    mu: float,
    sectors: Dict[int, SectorResult],
    cluster: Cluster,
    nmax: int,
    U: float,
    N_values: Tuple[int, ...],
) -> MuPoint:
    """Select the sector at one ``(J, mu)`` and describe its run."""
    energies = {N: sector.E_N for N, sector in sectors.items() if not sector.failed}
    if not energies:
        return MuPoint(J, mu, None, None, None, False)

    omega, N_best, tied = select_sector(energies, mu, U)
    best = sectors[N_best].best

    # When only part of the N range was computed, the lowest or highest requested N can be
    # selected only because the sectors beyond it are missing.
    at_lower_limit = N_best == N_values[0] and N_values[0] > 0
    at_upper_limit = N_best == N_values[-1] and N_values[-1] < nmax * cluster.n_sites

    # The plateau of N_best and the compressibility, from the energies of all sectors.
    steps = staircase(energies, mu, N_best, cluster.n_sites, nmax * cluster.n_sites, U)

    return MuPoint(
        J=J,
        mu=mu,
        Omega=omega,
        N_best=N_best,
        filling=N_best / cluster.n_sites,
        tie=len(tied) > 1,
        tied_N=tied,
        at_window_edge=at_lower_limit or at_upper_limit,
        chi_mean_abs=best.chi_mean_abs,
        degeneracy=best.degeneracy,
        first_degenerate_iteration=best.first_degenerate_iteration,
        run_status=best.status,
        chi_init_x=best.chi_init_x,
        chi_init_y=best.chi_init_y,
        mu_minus=steps.mu_minus,
        mu_plus=steps.mu_plus,
        N_below=steps.N_below,
        N_above=steps.N_above,
        kappa=steps.kappa,
        delta_mu=steps.delta_mu,
        N_window_low=steps.N_window_low,
        N_window_high=steps.N_window_high,
        kappa_plateau=steps.kappa_plateau,
    )


# ---------------------------------------------------------------------------------------
# Run log
# ---------------------------------------------------------------------------------------
def _log_point(point: MuPoint, best: Optional[ScfResult], cluster: Cluster) -> None:
    """Write the log entry of one ``(J, mu)``."""
    if point.N_best is None:
        logger.warning("[sector] J=%g mu=%g: no sector converged", point.J, point.mu)
        return

    if best.degeneracy > 1:
        summary = (
            f"{best.degeneracy} degenerate ground states, "
            f"first found at iteration={best.first_degenerate_iteration}"
        )
    else:
        summary = "1 ground state"

    # Add the facts that a reader of this entry should not miss.
    notes = []
    if point.run_status == STATUS_ALTERNATING:
        notes.append("converged as an alternating pair")
    if point.tie:
        others = ", ".join(str(N) for N in point.tied_N if N != point.N_best)
        notes.append(f"tie with N={others}")
    if point.at_window_edge:
        notes.append("N_best is at the edge of the requested N values")

    field_y = point.chi_init_x if point.chi_init_y is None else point.chi_init_y
    label = fields_label(cluster, point.chi_init_x, field_y)
    text = "; ".join([summary] + notes)
    logger.info(
        "[sector] J=%g mu=%g N_best=%d %s: %s", point.J, point.mu, point.N_best, label, text
    )


# ---------------------------------------------------------------------------------------
# The complete search
# ---------------------------------------------------------------------------------------
def _unique(values: Sequence[float], name: str) -> Tuple[float, ...]:
    """Return the values as floats without repeats, keeping their order."""
    result = tuple(dict.fromkeys(float(value) for value in values))
    if not result:
        raise ValueError(f"{name} must not be empty")
    return result


def _J_values(values: Sequence[float]) -> Tuple[float, ...]:
    """Return the values of ``J`` without repeats, after checking that none is negative."""
    Js = _unique(values, "J_values")
    if min(Js) < 0:
        raise ValueError(f"J must not be negative, got {min(Js):g}")
    return Js


def _normalize_fields(fields: Sequence[InitialField]) -> Tuple[Tuple[float, float], ...]:
    """Write every initial field as a pair (value on x bonds, value on y bonds)."""
    pairs = []
    for field in fields:
        if np.ndim(field) == 0:
            pairs.append((float(field), float(field)))
        elif len(field) == 2:
            pairs.append((float(field[0]), float(field[1])))
        else:
            raise ValueError(f"an initial field must be a number or a pair, got {field!r}")
    if not pairs:
        raise ValueError("the list of initial fields must not be empty")
    return tuple(pairs)


def _normalize_N(cluster: Cluster, nmax: int, N_values: Optional[Sequence[int]]) -> Tuple[int, ...]:
    """Return the requested ``N`` sorted and without repeats, or all ``N`` if none were given."""
    capacity = nmax * cluster.n_sites
    requested = range(capacity + 1) if N_values is None else N_values
    Ns = tuple(sorted({int(N) for N in requested}))
    if not Ns:
        raise ValueError("N_values must not be empty")
    if Ns[0] < 0 or Ns[-1] > capacity:
        raise ValueError(f"N_values must lie between 0 and {capacity}")
    return Ns


def _compute_sectors(
    cluster: Cluster,
    nmax: int,
    Js: Tuple[float, ...],
    Ns: Tuple[int, ...],
    U: float,
    window: Optional[DipoleWindow],
    fields: Tuple[Tuple[float, float], ...],
    settings: ScfSettings,
    workers: int,
    on_sector: Optional[Callable[[SectorResult], None]],
    completed: Optional[Dict[Tuple[float, int], SectorResult]] = None,
) -> Dict[Tuple[float, int], SectorResult]:
    """Run stage 1 on checked inputs, and log and report each sector as it finishes.

    Sectors in ``completed`` (for example read back from the results file of a stopped run)
    are taken as they are: they are not run again, logged or passed to ``on_sector``.
    """
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    completed = {} if completed is None else completed

    # Step 1: a completed sector must belong to this search, or the inputs do not match.
    wanted = {(J, N) for N in Ns for J in Js}
    foreign = sorted(key for key in completed if key not in wanted)
    if foreign:
        raise ValueError(f"completed sectors that are not part of this search: {foreign[:5]}")

    # Step 2: list the work that remains. Ordering by N lets each process reuse its operators.
    tasks = [
        _SectorTask(cluster.Lx, cluster.Ly, nmax, N, window, J, U, fields, settings)
        for N in Ns
        for J in Js
        if (J, N) not in completed
    ]

    # Step 3: handle each finished sector at once, so that a long search can be followed in
    # the log and its results saved before the search ends.
    sectors: Dict[Tuple[float, int], SectorResult] = dict(completed)

    def handle(outcome: _Outcome) -> None:
        sector, messages = outcome
        # The messages written by the worker while it ran this sector.
        for level, message in messages:
            logger.log(level, "%s", message)
        if sector.failed:
            reasons = ", ".join(sector.failure_reasons)
            logger.warning("[sector] J=%g N=%d failed: %s", sector.J, sector.N, reasons)
        sectors[(sector.J, sector.N)] = sector
        if on_sector is not None:
            on_sector(sector)

    _run_tasks(tasks, workers, handle)
    return sectors


def run_sector_table(
    cluster: Cluster,
    nmax: int,
    J_values: Sequence[float],
    N_values: Optional[Sequence[int]] = None,
    U: float = 1.0,
    window: Optional[DipoleWindow] = None,
    initial_fields: Sequence[InitialField] = DEFAULT_INITIAL_FIELDS,
    settings: Optional[ScfSettings] = None,
    workers: int = 1,
    on_sector: Optional[Callable[[SectorResult], None]] = None,
    completed: Optional[Dict[Tuple[float, int], SectorResult]] = None,
) -> Dict[Tuple[float, int], SectorResult]:
    """Run every ``(J, N)`` sector from every initial field (stage 1 only).

    Returns the sectors indexed by ``(J, N)``. If ``N_values`` is omitted, every ``N`` from 0
    to ``nmax * n_sites`` is computed. ``on_sector`` is called with each sector as it finishes,
    in the order described at the top of this module. Sectors in ``completed`` are not run
    again, and are included in the result as they are.
    """
    settings = ScfSettings() if settings is None else settings
    Js = _J_values(J_values)
    Ns = _normalize_N(cluster, nmax, N_values)
    fields = _normalize_fields(initial_fields)
    return _compute_sectors(
        cluster, nmax, Js, Ns, U, window, fields, settings, workers, on_sector, completed
    )


def run_sector_search(
    cluster: Cluster,
    nmax: int,
    J_values: Sequence[float],
    mu_values: Sequence[float],
    N_values: Optional[Sequence[int]] = None,
    U: float = 1.0,
    window: Optional[DipoleWindow] = None,
    initial_fields: Sequence[InitialField] = DEFAULT_INITIAL_FIELDS,
    settings: Optional[ScfSettings] = None,
    workers: int = 1,
    on_sector: Optional[Callable[[SectorResult], None]] = None,
    completed: Optional[Dict[Tuple[float, int], SectorResult]] = None,
) -> SectorSearch:
    """Compute the sector table and select the best sector at every ``(J, mu)``.

    If ``N_values`` is omitted, every ``N`` from 0 to ``nmax * n_sites`` is computed. ``workers``
    is the number of processes that share the work. ``on_sector`` is called with each sector
    as it finishes, before the selection. Sectors in ``completed``, for example those of a
    stopped run, are not run again but take part in the selection.
    """
    settings = ScfSettings() if settings is None else settings

    # Step 1: check and normalize every input before any work starts.
    Js = _J_values(J_values)
    mus = _unique(mu_values, "mu_values")
    Ns = _normalize_N(cluster, nmax, N_values)
    fields = _normalize_fields(initial_fields)

    # Step 2: run every sector that is not already complete (stage 1).
    sectors = _compute_sectors(
        cluster, nmax, Js, Ns, U, window, fields, settings, workers, on_sector, completed
    )

    # Step 3: select the sectors and log each (J, mu), ordered by J (stage 2).
    points: List[MuPoint] = []
    for J in Js:
        at_this_J = {N: sectors[(J, N)] for N in Ns}
        for mu in mus:
            point = _build_point(J, mu, at_this_J, cluster, nmax, U, Ns)
            best = None if point.N_best is None else at_this_J[point.N_best].best
            _log_point(point, best, cluster)
            points.append(point)

    return SectorSearch(
        Lx=cluster.Lx,
        Ly=cluster.Ly,
        nmax=nmax,
        U=U,
        energy_mode=settings.energy_mode,
        J_values=Js,
        mu_values=mus,
        N_values=Ns,
        sectors=sectors,
        points=tuple(points),
    )
