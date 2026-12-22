"""Total energy and the self-consistency loop.

One iteration of the loop does the following:

1. Build ``H_C`` from the input fields.
2. Find all of its ground states with ``GroundStateSolver``.
3. Measure the output fields ``<T>`` on every interior bond. If the ground state is degenerate,
   the output fields are the equal-weight average over the ground states.
4. Compute the total energy ``E_total = E0 + E_const``.
5. Test for convergence, and otherwise use the output fields as the next input.

A run can converge in two ways:

* **Normal convergence:** the output fields equal the input fields, and the energy has stopped
  changing.
* **Alternating convergence:** the fields repeat every two iterations, and the energy has
  stopped changing.

The constant energy has two selectable definitions, chosen by ``ScfSettings.energy_mode``:

=================  ====================================  ==================================
``energy_mode``    Boundary fields ``f`` come from       Own bond values come from
=================  ====================================  ==================================
``"new_chi"``      The output fields of the iteration    The output fields of the iteration
``"input_boundary"``  The input fields of the iteration  The output fields of the iteration
=================  ====================================  ==================================

The default is ``"input_boundary"``. Both definitions agree for a normally converged run,
because its input and output fields are equal. They differ for alternating runs:
``"new_chi"`` gives an alternating run a lower energy, so ``E_N`` jumps where a sector
stops alternating as ``J`` changes. ``"input_boundary"`` has no such jump.

Progress is written to the logger named ``dcgmf.run``.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import numpy as np

from .basis import Cluster
from .operators import ClusterOperators, boundary_fields, validate_fields
from .solver import (
    DEGENERACY_TOLERANCE,
    DENSE_BLOCK_LIMIT,
    EigensolverError,
    GroundManifold,
    GroundState,
    GroundStateSolver,
)

# All run messages go to this logger. The application decides where they are written.
logger = logging.getLogger("dcgmf.run")

# The two definitions of the constant energy.
ENERGY_NEW_CHI = "new_chi"
ENERGY_INPUT_BOUNDARY = "input_boundary"
ENERGY_MODES = (ENERGY_NEW_CHI, ENERGY_INPUT_BOUNDARY)

# How a run ended. Only the first two count as converged.
STATUS_CONVERGED = "converged"
STATUS_ALTERNATING = "alternating"
STATUS_ITERATION_LIMIT = "iteration_limit"
STATUS_SOLVER_FAILURE = "solver_failure"
STATUS_NON_UNIQUE = "non_unique_ground_state"
STATUS_RESIDUAL = "residual_too_large"

# Fields as stored during the loop: chi_x indexed [y][m] and chi_y indexed [x][m].
Fields = Tuple[np.ndarray, np.ndarray]


# ---------------------------------------------------------------------------------------
# Settings and results
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ScfSettings:
    """Numerical settings of the loop, with their defaults."""

    alpha: float = 1.0  # Mixing: 1 means that the output fields replace the input fields.
    eps_chi: float = 1e-8  # Convergence limit on a change of the fields.
    eps_E: float = 1e-8  # Convergence limit on a change of the total energy.
    t_max: int = 10000  # Largest number of iterations (diagonalizations).
    kappa: float = 1.0  # Prefactor of the constant energy.
    seed: int = 0  # Seed of the random ARPACK start vectors.
    dense_limit: int = DENSE_BLOCK_LIMIT  # Largest block handled by the dense solver.
    energy_mode: str = ENERGY_INPUT_BOUNDARY  # Definition of the constant energy.
    alternating_window: int = 5  # Consecutive iterations needed to accept an alternating run.

    def __post_init__(self) -> None:
        if not 0.0 < self.alpha <= 1.0:
            raise ValueError(f"alpha must lie in (0, 1], got {self.alpha}")
        if self.t_max < 1:
            raise ValueError(f"t_max must be at least 1, got {self.t_max}")
        if self.energy_mode not in ENERGY_MODES:
            raise ValueError(f"energy_mode must be one of {ENERGY_MODES}, got {self.energy_mode!r}")
        if self.alternating_window < 1:
            raise ValueError(f"alternating_window must be at least 1, got {self.alternating_window}")


@dataclass(frozen=True)
class DegenerateState:
    """Measured values of one ground state."""

    chi_x: np.ndarray  # Indexed [y][m].
    chi_y: np.ndarray  # Indexed [x][m].
    chi_mean_abs: float  # Mean of |chi| over all interior bonds.
    density: np.ndarray  # Indexed [y][x].
    onsite_var: np.ndarray  # <n^2> - <n>^2 at each site, indexed [y][x].


@dataclass(frozen=True)
class ScfResult:
    """Result of one self-consistent run.

    ``chi_x``, ``chi_y``, ``density`` and the dipole statistics are equal-weight averages over
    the ground states of the last iteration. The fields are the output fields of that iteration
    After a solver failure, the measured values are ``None``.

    The values after ``py_var`` resolve the dipole labels and the fluctuations further:

    * ``px_row_mean`` and ``px_row_var``: mean and variance of the dipole label of each row,
      ``P_x(r) = sum_x (Lx - 1 - 2x) n(x, r)``. This equals
      ``2 sum_i (Lx - i)(n(i, r) - nbar(r))`` with ``i = x + 1``. The row labels add up to
      ``p_x``, so the means add up to ``px_mean``; the variances do not add up in general.
    * ``py_column_mean`` and ``py_column_var``: the same for each column and ``p_y``.
    * ``onsite_var``: the number fluctuation ``<n^2> - <n>^2`` at each site. The total ``N`` is
      fixed in a sector, so its own fluctuation is zero; the on-site values are not.
    * ``onsite_var_mean``: the average of ``onsite_var`` over the sites.
    """

    # Parameters
    Lx: int
    Ly: int
    nmax: int
    N: int
    J: float
    U: float
    mu: float
    kappa: float
    energy_mode: str
    px_min: Optional[int]
    px_max: Optional[int]
    py_min: Optional[int]
    py_max: Optional[int]
    chi_init_x: Union[float, list]
    chi_init_y: Union[float, list, None]
    seed: int
    dimension: int
    # Convergence
    converged: bool
    status: str
    iterations: int
    residual_chi: Optional[float] = None
    residual_E: Optional[float] = None
    eigen_residual: Optional[float] = None
    gap: Optional[float] = None
    near_degenerate: Optional[bool] = None
    # Energies
    E0: Optional[float] = None
    E_const: Optional[float] = None
    E_total: Optional[float] = None
    E_total_per_site: Optional[float] = None
    # Measured values
    density: Optional[np.ndarray] = None
    chi_x: Optional[np.ndarray] = None
    chi_y: Optional[np.ndarray] = None
    chi_x_mean_abs: Optional[float] = None
    chi_y_mean_abs: Optional[float] = None
    chi_mean_abs: Optional[float] = None
    px_mean: Optional[float] = None
    px_var: Optional[float] = None
    py_mean: Optional[float] = None
    py_var: Optional[float] = None
    # Further measured values (see the class description)
    px_row_mean: Optional[np.ndarray] = None  # Indexed [y].
    px_row_var: Optional[np.ndarray] = None  # Indexed [y].
    py_column_mean: Optional[np.ndarray] = None  # Indexed [x].
    py_column_var: Optional[np.ndarray] = None  # Indexed [x].
    onsite_var: Optional[np.ndarray] = None  # Indexed [y][x].
    onsite_var_mean: Optional[float] = None
    # Degenerate ground states
    degeneracy: Optional[int] = None
    degenerate_states: Optional[List[DegenerateState]] = None
    first_degenerate_iteration: Optional[int] = None
    degenerate_iterations: int = 0


# ---------------------------------------------------------------------------------------
# Energy
# ---------------------------------------------------------------------------------------
def constant_energy(
    cluster: Cluster,
    J: float,
    boundary_chi_x: np.ndarray,
    boundary_chi_y: Optional[np.ndarray],
    own_chi_x: np.ndarray,
    own_chi_y: Optional[np.ndarray],
    kappa: float = 1.0,
) -> float:
    """Return ``E_const``, the constant part of the decoupled boundary terms.

    The boundary fields ``f`` are built from ``boundary_chi_*`` with ``boundary_fields``.
    Each one multiplies the value of the bond it acts on, taken from ``own_chi_*``.
    """
    fields = boundary_fields(cluster, boundary_chi_x, boundary_chi_y)
    own_x, own_y = validate_fields(cluster, own_chi_x, own_chi_y)

    # The left field acts on the first bond of a row, and the right field on the last bond.
    energy = np.sum(fields.x_left * own_x[:, 0] + fields.x_right * own_x[:, cluster.Lx - 2])
    # The same holds along each column, if the cluster has y bonds.
    if cluster.Ly >= 2:
        energy += np.sum(fields.y_bottom * own_y[:, 0] + fields.y_top * own_y[:, cluster.Ly - 2])
    return float(kappa * J * energy)


def _iteration_constant_energy(
    cluster: Cluster, J: float, settings: ScfSettings, input_fields: Fields, output_fields: Fields
) -> float:
    """Return ``E_const`` of one iteration for the selected ``energy_mode``."""
    boundary = output_fields if settings.energy_mode == ENERGY_NEW_CHI else input_fields
    return constant_energy(cluster, J, *boundary, *output_fields, kappa=settings.kappa)


# ---------------------------------------------------------------------------------------
# Measurements
# ---------------------------------------------------------------------------------------
def _state_fields(operators: ClusterOperators, state: GroundState) -> Fields:
    """Return ``<T>`` on every interior bond of one ground state."""
    cluster = operators.cluster

    # A bond operator always changes the occupations, so a pure occupation state has <T> = 0.
    if state.indices.size == 1:
        return np.zeros((cluster.Ly, cluster.Lx - 1)), np.zeros((cluster.Lx, cluster.Ly - 1))

    vector = state.vector(operators.basis.dimension)
    chi_x = np.array([[vector @ (bond @ vector) for bond in row] for row in operators.bond_x])
    chi_y = np.array(
        [[vector @ (bond @ vector) for bond in column] for column in operators.bond_y]
    )
    # The reshape keeps the expected shape (Lx, 0) when the cluster has no y bonds.
    return chi_x, chi_y.reshape(cluster.Lx, cluster.Ly - 1)


def _state_occupations(
    operators: ClusterOperators, state: GroundState
) -> Tuple[np.ndarray, np.ndarray]:
    """Return ``<n>`` and ``<n^2> - <n>^2`` of one ground state, both indexed ``[y][x]``."""
    cluster = operators.cluster
    probabilities = state.amplitudes**2
    configs = operators.basis.configs[state.indices]  # Occupations of the state's basis states.
    density = probabilities @ configs

    # The variance is summed as p (n - <n>)^2, which cannot come out below zero by rounding.
    # One site at a time keeps the temporary arrays as short as the state.
    variance = np.array(
        [
            probabilities @ (configs[:, site] - density[site]) ** 2
            for site in range(cluster.n_sites)
        ]
    )
    return density.reshape(cluster.Ly, cluster.Lx), variance.reshape(cluster.Ly, cluster.Lx)


def _mixture_onsite_variance(states: List[DegenerateState], density: np.ndarray) -> np.ndarray:
    """Return the on-site variance of the equal-weight average of the ground states.

    For an equal-weight average of states ``s``, the variance at a site is the mean over ``s``
    of ``var_s + (<n>_s - <n>)^2``, where ``<n>`` is the averaged density.
    """
    return np.mean(
        [state.onsite_var + (state.density - density) ** 2 for state in states], axis=0
    )


def _mean_abs(*arrays: np.ndarray) -> float:
    """Return the mean of the absolute values of all elements of the given arrays."""
    return float(np.abs(np.concatenate([array.ravel() for array in arrays])).mean())


def _largest_change(new: np.ndarray, old: np.ndarray) -> float:
    """Return the largest absolute change, or 0 if there are no bonds of this kind."""
    return float(np.abs(new - old).max()) if new.size else 0.0


def _fields_change(new: Fields, old: Fields) -> float:
    """Return the largest absolute change over all bonds."""
    return max(_largest_change(new[0], old[0]), _largest_change(new[1], old[1]))


def _dipole_statistics(probabilities: np.ndarray, labels: np.ndarray) -> Tuple[float, float]:
    """Return the mean and the variance of a dipole label.

    The variance is summed as ``p (label - mean)^2``, which cannot come out below zero by
    rounding, unlike ``<label^2> - mean^2``.
    """
    mean = float(probabilities @ labels)
    variance = float(probabilities @ (labels - mean) ** 2)
    return mean, variance


def _line_dipole_statistics(
    probabilities: np.ndarray, basis
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the mean and variance of the dipole label of each row and of each column.

    The label of row ``r`` is ``P_x(r) = sum_x (Lx - 1 - 2x) n(x, r)``, and that of column
    ``c`` is ``P_y(c) = sum_y (Ly - 1 - 2y) n(c, y)``. Summed over rows (columns) they give the
    labels ``p_x`` (``p_y``) of the whole cluster. Returns ``(row_mean, row_var)`` indexed
    ``[y]`` and ``(column_mean, column_var)`` indexed ``[x]``.
    """
    Lx, Ly = basis.cluster.Lx, basis.cluster.Ly

    # Only basis states with a nonzero probability contribute.
    support = np.flatnonzero(probabilities)
    weights = probabilities[support]
    occupations = basis.configs[support].reshape(-1, Ly, Lx)

    # The weights of the dipole labels, for one row and for one column.
    x_weights = Lx - 1 - 2 * np.arange(Lx)
    y_weights = Ly - 1 - 2 * np.arange(Ly)

    rows = [_dipole_statistics(weights, occupations[:, y, :] @ x_weights) for y in range(Ly)]
    columns = [_dipole_statistics(weights, occupations[:, :, x] @ y_weights) for x in range(Lx)]
    row_mean, row_var = (np.array(values) for values in zip(*rows))
    column_mean, column_var = (np.array(values) for values in zip(*columns))
    return row_mean, row_var, column_mean, column_var


# ---------------------------------------------------------------------------------------
# Run log
# ---------------------------------------------------------------------------------------
def fields_label(cluster: Cluster, init_x, init_y) -> str:
    """Return the text that identifies a set of initial fields in the log."""
    if np.ndim(init_x) > 0 or np.ndim(init_y) > 0:
        return "chi_init=custom"
    if cluster.Ly == 1 or init_x == init_y:
        return f"chi_init={float(init_x):g}"
    return f"chi_init_x={float(init_x):g} chi_init_y={float(init_y):g}"


def _run_label(J: float, N: int, cluster: Cluster, init_x, init_y) -> str:
    """Return the text that identifies one run in the log."""
    return f"[run] J={J:g} N={N} {fields_label(cluster, init_x, init_y)}"


class _DegeneracyTracker:
    """Follow the number of ground states and log each change."""

    def __init__(self, label: str) -> None:
        self.label = label
        self.current: Optional[int] = None
        self.first_iteration: Optional[int] = None
        self.iterations = 0

    def record(self, iteration: int, count: int) -> None:
        """Note the number of ground states of one iteration."""
        if count > 1:
            self.iterations += 1
            if self.first_iteration is None:
                self.first_iteration = iteration

        # Write a message only when the number of ground states changes, so that a long run
        # stays readable.
        if count != self.current:
            if count > 1 and (self.current is None or self.current == 1):
                logger.info(
                    "%s iteration=%d: found %d degenerate ground states, "
                    "using their equal-weight average",
                    self.label, iteration, count,
                )
            elif count > 1:
                logger.info(
                    "%s iteration=%d: number of degenerate ground states changed from %d to %d",
                    self.label, iteration, self.current, count,
                )
            elif self.current is not None:
                logger.info(
                    "%s iteration=%d: the ground state is no longer degenerate",
                    self.label, iteration,
                )
        self.current = count

    def summary(self, iterations: int) -> str:
        """Return the closing text about degeneracy."""
        if self.iterations == 0:
            return "1 ground state"
        return (
            f"{self.current} degenerate ground states in "
            f"{self.iterations} of {iterations} iterations"
        )


def _log_finish(
    label: str, status: str, iteration: int, tracker: _DegeneracyTracker
) -> None:
    """Write the closing message of a run."""
    summary = tracker.summary(iteration)
    if status == STATUS_CONVERGED:
        logger.info("%s converged at iteration=%d: %s", label, iteration, summary)
    elif status == STATUS_ALTERNATING:
        logger.info(
            "%s converged as an alternating pair at iteration=%d: %s", label, iteration, summary
        )
    else:
        logger.warning("%s not converged at iteration=%d: %s", label, iteration, status)


# ---------------------------------------------------------------------------------------
# Self-consistency loop
# ---------------------------------------------------------------------------------------
def _initial_fields(cluster: Cluster, init_x, init_y) -> Fields:
    """Expand the initial fields into one value per interior bond."""
    chi_x = np.array(np.broadcast_to(init_x, (cluster.Ly, cluster.Lx - 1)), dtype=float)
    chi_y = np.array(np.broadcast_to(init_y, (cluster.Lx, cluster.Ly - 1)), dtype=float)
    return validate_fields(cluster, chi_x, chi_y)


def _plain_value(value):
    """Return an initial field in a form that can be written to an output file."""
    return float(value) if np.ndim(value) == 0 else np.asarray(value, dtype=float).tolist()


def run_scf(
    operators: ClusterOperators,
    J: float,
    U: float = 1.0,
    chi_init_x: Union[float, np.ndarray] = 0.3,
    chi_init_y: Union[float, np.ndarray, None] = None,
    mu: float = 0.0,
    settings: Optional[ScfSettings] = None,
) -> ScfResult:
    """Run the self-consistency loop for one parameter set and one set of initial fields.

    The initial fields can be single numbers or arrays with one value per bond. If
    ``chi_init_y`` is omitted, a single number ``chi_init_x`` is used on the y bonds as well.

    ``mu`` shifts ``E0`` and ``E_total`` by ``-mu * N`` and changes nothing else.
    """
    settings = ScfSettings() if settings is None else settings
    basis = operators.basis
    cluster = operators.cluster
    if basis.dimension == 0:
        raise ValueError("the basis is empty, so this sector has no solution")

    # Step 1: set every interior field to its initial value.
    if chi_init_y is None:
        if cluster.Ly >= 2 and np.ndim(chi_init_x) > 0:
            raise ValueError("chi_init_y is required when chi_init_x is an array and Ly >= 2")
        chi_init_y = chi_init_x if np.ndim(chi_init_x) == 0 else 0.0
    input_fields = _initial_fields(cluster, chi_init_x, chi_init_y)

    label = _run_label(J, basis.N, cluster, chi_init_x, chi_init_y)
    tracker = _DegeneracyTracker(label)
    solver = GroundStateSolver(U, settings.seed, settings.dense_limit)

    # The parameters that every result records, however the run ends.
    parameters = dict(
        Lx=cluster.Lx,
        Ly=cluster.Ly,
        nmax=basis.nmax,
        N=basis.N,
        J=J,
        U=U,
        mu=mu,
        kappa=settings.kappa,
        energy_mode=settings.energy_mode,
        px_min=basis.window.px_min,
        px_max=basis.window.px_max,
        py_min=basis.window.py_min,
        py_max=basis.window.py_max,
        chi_init_x=_plain_value(chi_init_x),
        chi_init_y=_plain_value(chi_init_y) if cluster.Ly >= 2 else None,
        seed=settings.seed,
        dimension=basis.dimension,
    )

    # Values remembered from earlier iterations.
    previous_total: Optional[float] = None  # Total energy of the previous iteration.
    previous_output: Optional[Fields] = None  # Output fields of the previous iteration.
    two_back_output: Optional[Fields] = None  # Output fields of two iterations ago.
    alternating_count = 0  # Consecutive iterations that satisfy the alternating test.
    status = STATUS_ITERATION_LIMIT
    iteration = 0

    try:
        for iteration in range(1, settings.t_max + 1):
            # Steps 2 and 3: build H_C from the input fields and find its ground states.
            H = operators.hamiltonian(J, U, *input_fields, mu=mu)
            manifold: GroundManifold = solver.solve(H)
            tracker.record(iteration, manifold.degeneracy)

            # Step 4: measure each ground state, and average the fields with equal weights.
            state_fields = [_state_fields(operators, state) for state in manifold.states]
            output_fields: Fields = (
                np.mean([fields[0] for fields in state_fields], axis=0),
                np.mean([fields[1] for fields in state_fields], axis=0),
            )

            # Step 5: total energy.
            e_const = _iteration_constant_energy(
                cluster, J, settings, input_fields, output_fields
            )
            e_total = manifold.energy + e_const

            # Step 6: the two convergence measures. The energy measure needs
            # a previous iteration.
            residual_chi = _fields_change(output_fields, input_fields)
            residual_e = None if previous_total is None else abs(e_total - previous_total)
            energy_settled = residual_e is not None and residual_e <= settings.eps_E

            # Normal convergence: the output fields equal the input fields.
            if energy_settled and residual_chi <= settings.eps_chi:
                status = STATUS_CONVERGED
                break

            # Alternating convergence: the fields match those of two iterations ago,
            # the energy has settled, and both have held for several iterations in a row.
            repeats = (
                two_back_output is not None
                and _fields_change(output_fields, two_back_output) <= settings.eps_chi
            )
            alternating_count = alternating_count + 1 if repeats and energy_settled else 0
            if alternating_count >= settings.alternating_window:
                status = STATUS_ALTERNATING
                break

            # The last allowed iteration keeps its results and does not update the fields.
            if iteration == settings.t_max:
                break

            # Step 7: mix the output fields into the input fields for the next iteration.
            input_fields = (
                (1.0 - settings.alpha) * input_fields[0] + settings.alpha * output_fields[0],
                (1.0 - settings.alpha) * input_fields[1] + settings.alpha * output_fields[1],
            )
            two_back_output = previous_output
            previous_output = output_fields
            previous_total = e_total

        # Checks made once, on the last Hamiltonian of the run.
        check = solver.final_check(H, manifold)

    except EigensolverError:
        # ARPACK failed, so this iteration has no results to report.
        _log_finish(label, STATUS_SOLVER_FAILURE, iteration, tracker)
        return ScfResult(
            **parameters,
            converged=False,
            status=STATUS_SOLVER_FAILURE,
            iterations=iteration,
            first_degenerate_iteration=tracker.first_iteration,
            degenerate_iterations=tracker.iterations,
        )

    # A converged run must also pass the final checks.
    if status in (STATUS_CONVERGED, STATUS_ALTERNATING):
        if not check.unique_lowest:
            status = STATUS_NON_UNIQUE
        elif not check.residual_ok:
            status = STATUS_RESIDUAL
    converged = status in (STATUS_CONVERGED, STATUS_ALTERNATING)
    _log_finish(label, status, iteration, tracker)

    # Each ground state on its own.
    states = []
    for state, fields in zip(manifold.states, state_fields):
        state_density, state_variance = _state_occupations(operators, state)
        states.append(
            DegenerateState(
                chi_x=fields[0],
                chi_y=fields[1],
                chi_mean_abs=_mean_abs(*fields),
                density=state_density,
                onsite_var=state_variance,
            )
        )

    # Probability of each basis state, averaged equally over the ground states.
    probabilities = np.zeros(basis.dimension)
    for state in manifold.states:
        probabilities[state.indices] += state.amplitudes**2 / manifold.degeneracy

    # Values of the equal-weight average: density, dipole labels, number fluctuations.
    density = (probabilities @ basis.configs).reshape(cluster.Ly, cluster.Lx)
    px_mean, px_var = _dipole_statistics(probabilities, basis.px)
    py_mean, py_var = _dipole_statistics(probabilities, basis.py)
    px_row_mean, px_row_var, py_column_mean, py_column_var = _line_dipole_statistics(
        probabilities, basis
    )
    onsite_var = _mixture_onsite_variance(states, density)

    output_x, output_y = output_fields
    near_degenerate = check.gap is not None and check.gap < DEGENERACY_TOLERANCE * U

    return ScfResult(
        **parameters,
        converged=converged,
        status=status,
        iterations=iteration,
        residual_chi=residual_chi,
        residual_E=residual_e,
        eigen_residual=check.residual,
        gap=check.gap,
        near_degenerate=near_degenerate,
        E0=manifold.energy,
        E_const=e_const,
        E_total=e_total,
        E_total_per_site=e_total / cluster.n_sites,
        density=density,
        chi_x=output_x,
        chi_y=output_y,
        chi_x_mean_abs=_mean_abs(output_x),
        # A cluster with one row has no y bonds to average over.
        chi_y_mean_abs=_mean_abs(output_y) if output_y.size else None,
        chi_mean_abs=_mean_abs(output_x, output_y),
        px_mean=px_mean,
        px_var=px_var,
        py_mean=py_mean,
        py_var=py_var,
        px_row_mean=px_row_mean,
        px_row_var=px_row_var,
        py_column_mean=py_column_mean,
        py_column_var=py_column_var,
        onsite_var=onsite_var,
        onsite_var_mean=float(onsite_var.mean()),
        degeneracy=manifold.degeneracy,
        degenerate_states=states,
        first_degenerate_iteration=tracker.first_iteration,
        degenerate_iterations=tracker.iterations,
    )
