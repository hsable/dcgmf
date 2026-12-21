"""Charge gap of the cluster at integer filling.

``E(N, P)`` is the lowest energy at fixed particle number ``N``, fixed dipole moment ``P`` and
``mu = 0``. At filling ``n`` the reference is ``N = n * Lx`` and ``P = 0``, the dipole moment of
the homogeneous state ``|n, ..., n>``:

* charge gap:  ``mu_c+ = E(N+1, 0) - E(N, 0)``,  ``mu_c- = E(N, 0) - E(N-1, 0)``,
  ``Delta_c = mu_c+ - mu_c- = E(N+1, 0) + E(N-1, 0) - 2 E(N, 0)``.

**Why the fields are off.** Every boundary term of the cluster Hamiltonian is a single bond
operator, which moves one boson by one site and so changes the dipole moment. At fixed ``P`` no
boundary term survives, so every energy here is that of the isolated open cluster:
the on-site interaction and the correlated hops inside the cluster, at ``mu = 0``. No
self-consistency is involved.

**Dipole moment.** ``P`` counts one boson moved one site to the right as ``+1``. The code's
label ``p = sum_x (Lx - 1 - 2x) n_x`` is measured from the centre of the
cluster and moves by ``-2`` for the same step, so ``P = -p / 2`` and ``P = 0`` is the label
``p = 0``.

**Charge gap at ``P = 0`` needs an odd number of sites.** For even ``Lx`` every weight
``Lx - 1 - 2x`` is odd, so ``p`` has the parity of the particle number. ``N = n * Lx`` is even,
``N +- 1`` is odd, and ``p = 0`` does not exist there: in an open cluster with an even number
of sites one extra boson or hole cannot sit symmetrically. For even ``Lx`` the charge gap at
``P = 0`` is therefore not defined, and is reported as ``None``.

**Charge gap with ``P`` relaxed.** The same formula with ``E(N +- 1)`` the lowest energy over
all dipole moments. It exists for every ``Lx``, and it is never larger than the charge gap at
``P = 0``. The labels ``p`` of the lowest states at ``N +- 1`` are reported with it; for even
``Lx`` they come as mirror pairs ``+-p``.

**No dipole gap.** The dipole gap is not computed. With nonzero bond fields the boundary terms
break dipole conservation, so the self-consistent cluster state mixes several ``P`` sectors and
has no definite reference ``P``, unlike ``N``, which the cluster Hamiltonian conserves. The charge gap at ``P = 0`` still fixes ``P = 0`` at ``N +- 1``; the
charge gap with ``P`` relaxed uses ``N`` alone.

**Limits.** Only clusters with one row, and only integer filling ``1 <= n <= nmax - 1``, are
handled for now. Each value of ``J`` needs five exact ground-state calculations, independent of
other values of ``J``, so the values of ``J`` can run in parallel processes.
"""

from __future__ import annotations

import dataclasses
import logging
from dataclasses import dataclass, field
from typing import Callable, Dict, Optional, Sequence, Tuple

from .basis import Basis, Cluster, DipoleWindow
from .operators import ClusterOperators, uniform_fields
from .scf import ScfSettings
from .sectors import _J_values, _run_tasks
from .solver import EigensolverError, GroundStateSolver

logger = logging.getLogger("dcgmf.run")

STATUS_OK = "ok"
STATUS_SOLVER_FAILURE = "solver_failure"
STATUS_RESIDUAL = "residual_too_large"

# The five sectors of one gap calculation: name, change of N, and dipole label p (None means
# every p, that is the lowest energy over all dipole moments).
SECTORS = (
    ("N,P=0", 0, 0),
    ("N+1,P=0", +1, 0),
    ("N-1,P=0", -1, 0),
    ("N+1", +1, None),
    ("N-1", -1, None),
)


# ---------------------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GapResult:
    """The charge gaps at one value of ``J``. Energies are at ``mu = 0``.

    A value that is not defined (the charge gap at ``P = 0`` for even ``Lx``), or not
    available (after a solver failure), is ``None``.
    """

    Lx: int
    Ly: int
    nmax: int
    U: float
    J: float
    filling: int
    N: int
    status: str
    # Energy of the reference.
    E_N: Optional[float] = None  # E(N, P = 0)
    # Charge gap at P = 0 (odd Lx only).
    E_charge_plus: Optional[float] = None  # E(N + 1, P = 0)
    E_charge_minus: Optional[float] = None  # E(N - 1, P = 0)
    mu_c_plus: Optional[float] = None
    mu_c_minus: Optional[float] = None
    charge_gap: Optional[float] = None
    # Charge gap with P relaxed at N +- 1.
    E_relaxed_plus: Optional[float] = None  # Lowest E(N + 1) over all P
    E_relaxed_minus: Optional[float] = None  # Lowest E(N - 1) over all P
    p_relaxed_plus: Tuple[int, ...] = ()  # Labels p of the lowest states at N + 1
    p_relaxed_minus: Tuple[int, ...] = ()  # Labels p of the lowest states at N - 1
    mu_c_plus_relaxed: Optional[float] = None
    mu_c_minus_relaxed: Optional[float] = None
    charge_gap_relaxed: Optional[float] = None
    # Checks.
    dimensions: Dict[str, int] = field(default_factory=dict)  # Basis size of each sector.
    eigen_residual: Optional[float] = None  # Largest ||H v - E v|| over all sectors.


@dataclass(frozen=True)
class _GapTask:
    """The work of one value of ``J``, as sent to a worker process."""

    Lx: int
    nmax: int
    filling: int
    J: float
    U: float
    seed: int
    dense_limit: int


# ---------------------------------------------------------------------------------------
# One value of J
# ---------------------------------------------------------------------------------------
# Operators of the five sectors, kept by each process between values of J. Building them is the
# costly part, and they do not depend on J.
_operator_cache: Dict[tuple, ClusterOperators] = {}


def _operators(Lx: int, nmax: int, N: int, p: Optional[int]) -> ClusterOperators:
    """Return the operators of one sector, built once per process."""
    key = (Lx, nmax, N, p)
    if key not in _operator_cache:
        window = None if p is None else DipoleWindow(px_min=p, px_max=p)
        _operator_cache[key] = ClusterOperators(Basis(Cluster(Lx), nmax, N, window))
    return _operator_cache[key]


def _lowest(operators: ClusterOperators, J: float, U: float, seed: int, dense_limit: int):
    """Return the lowest energy of a sector with the fields off, the labels p of its lowest
    states, and the residual of the solution. ``None`` for a sector without states."""
    basis = operators.basis
    if basis.dimension == 0:
        return None
    # Zero fields: the boundary terms vanish, leaving the isolated cluster.
    H = operators.hamiltonian(J, U, *uniform_fields(operators.cluster, 0.0))
    solver = GroundStateSolver(U, seed, dense_limit)
    manifold = solver.solve(H)
    check = solver.final_check(H, manifold)
    # Without fields each block of H has one dipole label, so each lowest state has one.
    labels = sorted({int(basis.px[state.indices[0]]) for state in manifold.states})
    return manifold.energy, tuple(labels), check.residual, check.residual_ok


def _difference(a: Optional[float], b: Optional[float]) -> Optional[float]:
    """Return ``a - b``, or ``None`` if either is missing."""
    return None if a is None or b is None else a - b


def _run_gap_task(task: _GapTask) -> GapResult:
    """Compute the gaps at one value of ``J``."""
    N = task.filling * task.Lx
    base = dict(Lx=task.Lx, Ly=1, nmax=task.nmax, U=task.U, J=task.J, filling=task.filling, N=N)

    # Step 1: the lowest energy of each of the five sectors.
    energies, labels, dimensions = {}, {}, {}
    residual, residual_ok = 0.0, True
    try:
        for name, dN, p in SECTORS:
            operators = _operators(task.Lx, task.nmax, N + dN, p)
            dimensions[name] = operators.basis.dimension
            solution = _lowest(operators, task.J, task.U, task.seed, task.dense_limit)
            if solution is None:
                energies[name] = None  # No state: P = 0 at N +- 1 for even Lx.
                continue
            energies[name], labels[name], sector_residual, ok = solution
            residual, residual_ok = max(residual, sector_residual), residual_ok and ok
    except EigensolverError:
        return GapResult(**base, status=STATUS_SOLVER_FAILURE, dimensions=dimensions)

    # Step 2: the charge gaps.
    E = energies
    mu_c_plus = _difference(E["N+1,P=0"], E["N,P=0"])
    mu_c_minus = _difference(E["N,P=0"], E["N-1,P=0"])
    mu_c_plus_relaxed = _difference(E["N+1"], E["N,P=0"])
    mu_c_minus_relaxed = _difference(E["N,P=0"], E["N-1"])
    return GapResult(
        **base,
        status=STATUS_OK if residual_ok else STATUS_RESIDUAL,
        E_N=E["N,P=0"],
        E_charge_plus=E["N+1,P=0"],
        E_charge_minus=E["N-1,P=0"],
        mu_c_plus=mu_c_plus,
        mu_c_minus=mu_c_minus,
        charge_gap=_difference(mu_c_plus, mu_c_minus),
        E_relaxed_plus=E["N+1"],
        E_relaxed_minus=E["N-1"],
        p_relaxed_plus=labels.get("N+1", ()),
        p_relaxed_minus=labels.get("N-1", ()),
        mu_c_plus_relaxed=mu_c_plus_relaxed,
        mu_c_minus_relaxed=mu_c_minus_relaxed,
        charge_gap_relaxed=_difference(mu_c_plus_relaxed, mu_c_minus_relaxed),
        dimensions=dimensions,
        eigen_residual=residual,
    )


# ---------------------------------------------------------------------------------------
# A scan in J
# ---------------------------------------------------------------------------------------
def check_gap_inputs(cluster: Cluster, nmax: int, filling: int) -> None:
    """Raise ``ValueError`` unless the gaps are defined for this cluster and filling."""
    if cluster.Ly != 1:
        raise ValueError("the gaps are implemented for clusters with one row (Ly = 1) only")
    if isinstance(filling, bool) or int(filling) != filling:
        raise ValueError(f"the filling must be a whole number, got {filling}")
    if not 1 <= filling <= nmax - 1:
        # N - 1 needs n >= 1; N + 1 needs n + 1 <= nmax.
        raise ValueError(f"the filling must lie between 1 and nmax - 1 = {nmax - 1}, got {filling}")


def _log_result(result: GapResult) -> None:
    """Write the log entry of one value of J."""
    def show(value):
        return "undefined" if value is None else f"{value:.10g}"

    logger.info(
        "[gap] J=%g N=%d: charge_gap=%s charge_gap_relaxed=%s status=%s",
        result.J, result.N, show(result.charge_gap), show(result.charge_gap_relaxed),
        result.status,
    )


def run_gap_scan(
    cluster: Cluster,
    nmax: int,
    filling: int,
    J_values: Sequence[float],
    U: float = 1.0,
    settings: Optional[ScfSettings] = None,
    workers: int = 1,
    on_result: Optional[Callable[[GapResult], None]] = None,
    completed: Optional[Dict[float, GapResult]] = None,
) -> Tuple[GapResult, ...]:
    """Compute the charge gaps at filling ``n`` for every ``J``, ordered by ``J``.

    Only ``seed`` and ``dense_limit`` of ``settings`` are used. ``on_result`` is called with each
    result as it finishes, in the order of ``J_values``. Results in ``completed`` (by ``J``) are
    taken as they are and not computed again.
    """
    settings = ScfSettings() if settings is None else settings
    check_gap_inputs(cluster, nmax, filling)
    if U <= 0:
        raise ValueError(f"U must be positive, got {U}")
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    Js = _J_values(J_values)
    completed = {} if completed is None else completed
    foreign = sorted(J for J in completed if J not in Js)
    if foreign:
        raise ValueError(f"completed results that are not part of this scan: J = {foreign[:5]}")

    # Step 1: the work that remains, one task per value of J.
    tasks = [
        _GapTask(cluster.Lx, nmax, int(filling), J, U, settings.seed, settings.dense_limit)
        for J in Js
        if J not in completed
    ]

    # Step 2: run the tasks, and log and report each result as it arrives.
    results: Dict[float, GapResult] = dict(completed)

    def handle(result: GapResult) -> None:
        _log_result(result)
        results[result.J] = result
        if on_result is not None:
            on_result(result)

    try:
        _run_tasks(tasks, workers, handle, function=_run_gap_task)
    finally:
        _operator_cache.clear()  # Release the operators kept by a serial run.
    return tuple(results[J] for J in Js)


def gap_from_values(values: dict) -> GapResult:
    """Return the result that a dictionary of its fields describes, as read from a file.

    Fields that are no longer part of the result, such as the dipole gap of earlier files, are
    ignored.
    """
    known = {item.name for item in dataclasses.fields(GapResult)}
    data = {key: value for key, value in values.items() if key in known}
    for name in ("p_relaxed_plus", "p_relaxed_minus"):
        data[name] = tuple(data.get(name) or ())
    data["dimensions"] = dict(data.get("dimensions") or {})
    return GapResult(**data)
