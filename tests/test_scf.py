"""Tests for the total energy and the self-consistency loop."""

import dataclasses
import logging

import numpy as np
import pytest

import dcgmf.scf as scf_module
from dcgmf import (
    ENERGY_INPUT_BOUNDARY,
    ENERGY_NEW_CHI,
    Basis,
    Cluster,
    ClusterOperators,
    DipoleWindow,
    EigensolverError,
    FinalCheck,
    GroundStateSolver,
    ScfResult,
    ScfSettings,
    constant_energy,
    run_scf,
)


def operators_for(Lx, Ly, nmax, N, window=None):
    return ClusterOperators(Basis(Cluster(Lx, Ly), nmax, N, window))


# ---------------------------------------------------------------------------------------
# Two-site analytic solution
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "J,chi,E0,E_total",
    [
        (0.25, np.sqrt(3.0) / 2.0, -0.5, -0.125),
        (0.5, np.sqrt(15.0) / 4.0, -1.5, -0.5625),
    ],
)
@pytest.mark.parametrize("mode", [ENERGY_NEW_CHI, ENERGY_INPUT_BOUNDARY])
def test_t1_two_site_solution(J, chi, E0, E_total, mode):
    settings = ScfSettings(energy_mode=mode)
    result = run_scf(operators_for(2, 1, 2, 2), J, 1.0, 0.5, settings=settings)
    assert result.converged
    assert result.status == "converged"
    assert abs(result.chi_x[0, 0]) == pytest.approx(chi, abs=1e-6)
    assert result.E0 == pytest.approx(E0, abs=1e-6)
    assert result.E_total == pytest.approx(E_total, abs=1e-6)


def test_t1_below_the_threshold_the_field_vanishes():
    result = run_scf(operators_for(2, 1, 2, 2), 0.1, 1.0, 0.5)
    assert result.converged
    assert result.chi_x[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert result.E_total == pytest.approx(0.0, abs=1e-6)


# ---------------------------------------------------------------------------------------
# Zero hopping
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("Lx,N,expected", [(4, 8, 4.0), (4, 9, 6.0)])
def test_t4_required_values(Lx, N, expected):
    q = N // Lx
    result = run_scf(operators_for(Lx, 1, q + 1, N), 0.0, 1.0)
    assert result.converged
    assert result.E_total == pytest.approx(expected, abs=1e-12)


@pytest.mark.parametrize("Lx,N", [(2, 3), (3, 5), (3, 7), (4, 6), (4, 10), (5, 8), (5, 12)])
@pytest.mark.parametrize("U", [1.0, 1.7])
def test_t4_general_formula(Lx, N, U):
    q, r = divmod(N, Lx)
    expected = 0.5 * U * ((Lx - r) * q * (q - 1) + r * (q + 1) * q)
    result = run_scf(operators_for(Lx, 1, q + 1, N), 0.0, U)
    assert result.E_total == pytest.approx(expected, abs=1e-12)


# ---------------------------------------------------------------------------------------
# Chemical potential
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("Lx,Ly,nmax,N", [(2, 1, 2, 2), (4, 1, 4, 6), (2, 2, 3, 5)])
@pytest.mark.parametrize("mu", [-0.4, 0.7])
def test_t9_chemical_potential_shifts_the_energy(Lx, Ly, nmax, N, mu):
    operators = operators_for(Lx, Ly, nmax, N)
    reference = run_scf(operators, 0.2, 1.0)
    shifted = run_scf(operators, 0.2, 1.0, mu=mu)
    assert shifted.E_total == pytest.approx(reference.E_total - mu * N, abs=1e-9)
    assert shifted.iterations == reference.iterations
    assert np.allclose(shifted.chi_x, reference.chi_x, atol=1e-9, rtol=0)


# ---------------------------------------------------------------------------------------
# Fixed point
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "Lx,Ly,nmax,N,J",
    [(2, 1, 2, 2, 0.25), (4, 1, 4, 6, 0.1), (2, 2, 3, 5, 0.1), (3, 2, 3, 7, 0.1)],
)
def test_t10_restart_from_converged_fields(Lx, Ly, nmax, N, J):
    operators = operators_for(Lx, Ly, nmax, N)
    first = run_scf(operators, J, 1.0)
    assert first.status == "converged"

    settings = ScfSettings()
    second = run_scf(operators, J, 1.0, first.chi_x, first.chi_y)
    assert second.status == "converged"
    assert second.iterations <= 2
    limit = 10.0 * settings.eps_chi
    assert np.abs(second.chi_x - first.chi_x).max() <= limit
    if first.chi_y.size:
        assert np.abs(second.chi_y - first.chi_y).max() <= limit


# ---------------------------------------------------------------------------------------
# Window limit
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("Lx,Ly,nmax,N", [(4, 1, 3, 6), (3, 2, 2, 6), (2, 2, 3, 5)])
def test_t11_wide_window_matches_no_window(Lx, Ly, nmax, N):
    wide = DipoleWindow(px_min=-1000, px_max=1000, py_min=-1000, py_max=1000)
    plain = run_scf(operators_for(Lx, Ly, nmax, N), 0.15, 1.0)
    windowed = run_scf(operators_for(Lx, Ly, nmax, N, wide), 0.15, 1.0)

    assert windowed.dimension == plain.dimension
    assert windowed.iterations == plain.iterations
    assert windowed.E_total == pytest.approx(plain.E_total, abs=1e-10)
    assert np.allclose(windowed.chi_x, plain.chi_x, atol=1e-9, rtol=0)
    assert np.allclose(windowed.density, plain.density, atol=1e-9, rtol=0)


# ---------------------------------------------------------------------------------------
# The constant energy and its two definitions
# ---------------------------------------------------------------------------------------
def test_constant_energy_of_one_row_by_hand():
    a, b, c, d = 0.2, 0.7, 0.4, 0.9
    J, kappa = 0.3, 1.5
    # The boundary fields are f_left = b and f_right = a. They act on the bonds c and d.
    value = constant_energy(
        Cluster(3), J, np.array([[a, b]]), None, np.array([[c, d]]), None, kappa
    )
    assert value == pytest.approx(kappa * J * (b * c + a * d), abs=1e-14)


def test_constant_energy_of_two_rows_by_hand():
    cluster = Cluster(3, 2)
    rng = np.random.default_rng(1)
    boundary = rng.uniform(-1, 1, (2, 2)), rng.uniform(-1, 1, (3, 1))
    own = rng.uniform(-1, 1, (2, 2)), rng.uniform(-1, 1, (3, 1))

    expected = 0.0
    for y in range(2):
        expected += boundary[0][y][1] * own[0][y][0] + boundary[0][y][0] * own[0][y][1]
    for x in range(3):
        expected += boundary[1][x][0] * own[1][x][0] + boundary[1][x][0] * own[1][x][0]
    value = constant_energy(cluster, 0.4, *boundary, *own)
    assert value == pytest.approx(0.4 * expected, abs=1e-14)


def test_input_boundary_is_the_default_energy():
    assert ScfSettings().energy_mode == ENERGY_INPUT_BOUNDARY == "input_boundary"
    assert ENERGY_NEW_CHI == "new_chi"


@pytest.mark.parametrize("Lx,Ly,nmax,N,J", [(4, 1, 4, 6, 0.1), (2, 2, 3, 5, 0.1), (3, 2, 3, 7, 0.2)])
def test_both_energies_agree_for_normal_convergence(Lx, Ly, nmax, N, J):
    operators = operators_for(Lx, Ly, nmax, N)
    new_chi = run_scf(operators, J, 1.0, settings=ScfSettings(energy_mode=ENERGY_NEW_CHI))
    mixed = run_scf(operators, J, 1.0, settings=ScfSettings(energy_mode=ENERGY_INPUT_BOUNDARY))
    assert new_chi.status == mixed.status == "converged"
    assert new_chi.E_total == pytest.approx(mixed.E_total, abs=1e-6)
    assert np.allclose(new_chi.chi_x, mixed.chi_x, atol=1e-6, rtol=0)


# ---------------------------------------------------------------------------------------
# Alternating convergence
# ---------------------------------------------------------------------------------------
def alternating_run(mode=ENERGY_NEW_CHI, **options):
    settings = ScfSettings(energy_mode=mode, **options)
    return run_scf(operators_for(4, 1, 4, 5), 0.005, 1.0, 0.3, settings=settings)


def test_alternating_run_counts_as_converged():
    result = alternating_run()
    assert result.converged
    assert result.status == "alternating"
    # The fields keep changing, which is why the normal test never passes.
    assert result.residual_chi > 0.5
    assert result.residual_E <= 1e-8
    values = sorted(result.chi_x[0, [0, 2]])
    assert values == pytest.approx([0.0006, 1.0075], abs=1e-4)
    assert result.chi_x[0, 1] == pytest.approx(0.0354, abs=1e-4)


def test_alternating_energy_for_each_definition():
    new_chi = alternating_run(ENERGY_NEW_CHI)
    mixed = alternating_run(ENERGY_INPUT_BOUNDARY)
    assert new_chi.E_total == pytest.approx(0.98958780, abs=1e-7)
    assert mixed.E_total == pytest.approx(0.994657, abs=1e-5)

    # new_chi uses 2ab and input_boundary uses a^2 + b^2, so they differ by J (a - b)^2.
    a, b = new_chi.chi_x[0, 0], new_chi.chi_x[0, 2]
    assert mixed.E_total - new_chi.E_total == pytest.approx(0.005 * (a - b) ** 2, abs=1e-8)


def test_alternating_run_needs_the_full_window():
    short = alternating_run(alternating_window=1)
    long = alternating_run(alternating_window=8)
    assert short.status == long.status == "alternating"
    assert long.iterations == short.iterations + 7


@pytest.mark.parametrize(
    "Lx,Ly,N,J,init",
    [
        (4, 1, 8, 0.03, 0.05),
        (4, 1, 8, 0.03, 0.3),
        (4, 1, 4, 0.05, 0.3),
        (4, 1, 4, 0.07, 0.05),
        (5, 1, 10, 0.03, 0.05),
        (5, 1, 5, 0.07, 0.3),
        (6, 1, 6, 0.07, 0.3),
        (2, 2, 8, 0.01, 0.05),
        (2, 2, 4, 0.03, 1.0),
    ],
)
def test_runs_whose_fields_vanish_pass_the_residual_check(Lx, Ly, N, J, init):
    result = run_scf(operators_for(Lx, Ly, 4, N), J, 1.0, init)
    assert result.status == "converged"
    assert result.eigen_residual <= 1e-9
    assert result.chi_mean_abs == pytest.approx(0.0, abs=1e-6)


def test_normal_runs_are_not_called_alternating():
    result = run_scf(operators_for(4, 1, 4, 8), 0.1, 1.0)
    assert result.status == "converged"


def test_no_convergence_without_a_settled_energy():
    # A negative limit can never be met, so neither convergence test may pass.
    result = alternating_run(eps_E=-1.0, t_max=40)
    assert result.status == "iteration_limit"
    assert result.iterations == 40


# ---------------------------------------------------------------------------------------
# Degenerate ground states
# ---------------------------------------------------------------------------------------
def test_zero_hopping_reports_each_occupation_state():
    result = run_scf(operators_for(4, 1, 4, 9), 0.0, 1.0)
    assert result.degeneracy == 4
    assert result.chi_mean_abs == 0.0
    assert np.allclose(result.density, [[2.25, 2.25, 2.25, 2.25]], atol=1e-12, rtol=0)

    densities = {tuple(state.density.ravel().tolist()) for state in result.degenerate_states}
    assert densities == {(3.0, 2.0, 2.0, 2.0), (2.0, 3.0, 2.0, 2.0),
                         (2.0, 2.0, 3.0, 2.0), (2.0, 2.0, 2.0, 3.0)}
    assert all(state.chi_mean_abs == 0.0 for state in result.degenerate_states)


def test_single_boson_reports_both_block_states():
    result = run_scf(operators_for(4, 1, 3, 1), 0.1, 1.0, 0.3)
    assert result.status == "converged"
    # The fields settle after iteration 1, and the energy test then needs iterations 2 and 3.
    assert result.iterations == 3
    assert result.degeneracy == 2
    assert result.near_degenerate
    assert np.allclose(result.chi_x, [[0.25, 0.0, 0.25]], atol=1e-12, rtol=0)

    patterns = sorted(tuple(np.round(s.chi_x.ravel(), 10)) for s in result.degenerate_states)
    assert patterns == [(0.0, 0.0, 0.5), (0.5, 0.0, 0.0)]
    for state in result.degenerate_states:
        assert state.chi_mean_abs == pytest.approx(1.0 / 6.0, abs=1e-12)
        assert state.density.sum() == pytest.approx(1.0, abs=1e-12)


def test_unique_ground_state_is_listed_once():
    result = run_scf(operators_for(4, 1, 4, 6), 0.1, 1.0)
    assert result.degeneracy == 1
    assert len(result.degenerate_states) == 1
    assert result.first_degenerate_iteration is None
    assert result.degenerate_iterations == 0
    assert np.allclose(result.degenerate_states[0].chi_x, result.chi_x, atol=1e-14, rtol=0)
    assert np.allclose(result.degenerate_states[0].density, result.density, atol=1e-14, rtol=0)


# ---------------------------------------------------------------------------------------
# Run log
# ---------------------------------------------------------------------------------------
def test_log_records_where_degeneracy_was_found(caplog):
    with caplog.at_level(logging.INFO, logger="dcgmf.run"):
        run_scf(operators_for(4, 1, 3, 1), 0.1, 1.0, 0.3)
    assert caplog.messages == [
        "[run] J=0.1 N=1 chi_init=0.3 iteration=1: found 2 degenerate ground states, "
        "using their equal-weight average",
        "[run] J=0.1 N=1 chi_init=0.3 converged at iteration=3: "
        "2 degenerate ground states in 3 of 3 iterations",
    ]


def test_log_records_alternating_convergence(caplog):
    with caplog.at_level(logging.INFO, logger="dcgmf.run"):
        result = alternating_run()
    expected = f"[run] J=0.005 N=5 chi_init=0.3 converged as an alternating pair at iteration={result.iterations}"
    assert any(message.startswith(expected) for message in caplog.messages)


def test_log_records_a_run_that_did_not_converge(caplog):
    with caplog.at_level(logging.INFO, logger="dcgmf.run"):
        alternating_run(t_max=3)
    assert caplog.messages[-1] == (
        "[run] J=0.005 N=5 chi_init=0.3 not converged at iteration=3: iteration_limit"
    )


# ---------------------------------------------------------------------------------------
# Runs that do not converge
# ---------------------------------------------------------------------------------------
def test_iteration_limit_is_reported():
    result = alternating_run(t_max=3)
    assert not result.converged
    assert result.status == "iteration_limit"
    assert result.iterations == 3
    assert result.E_total is not None


def test_solver_failure_is_reported(monkeypatch):
    def failing(self, H):
        raise EigensolverError("no convergence")

    monkeypatch.setattr(GroundStateSolver, "solve", failing)
    result = run_scf(operators_for(4, 1, 4, 6), 0.1, 1.0)
    assert not result.converged
    assert result.status == "solver_failure"
    assert result.E_total is None


@pytest.mark.parametrize(
    "check,status",
    [
        (FinalCheck(0.1, 0.0, True, False), "non_unique_ground_state"),
        (FinalCheck(0.1, 1e-3, False, True), "residual_too_large"),
    ],
)
def test_failed_final_checks_are_not_converged(monkeypatch, check, status):
    monkeypatch.setattr(GroundStateSolver, "final_check", lambda self, H, manifold: check)
    result = run_scf(operators_for(4, 1, 4, 6), 0.1, 1.0)
    assert not result.converged
    assert result.status == status


# ---------------------------------------------------------------------------------------
# Reported values
# ---------------------------------------------------------------------------------------
def test_all_required_output_fields_exist():
    required = """Lx Ly nmax N J U kappa px_min px_max py_min py_max chi_init_x chi_init_y dimension
    converged iterations residual_chi residual_E eigen_residual gap near_degenerate E0 E_const
    E_total E_total_per_site density chi_x chi_y chi_x_mean_abs chi_y_mean_abs chi_mean_abs
    px_mean px_var py_mean py_var""".split()
    names = {field.name for field in dataclasses.fields(ScfResult)}
    assert set(required) <= names


def test_reported_values_of_a_two_dimensional_run():
    operators = operators_for(3, 2, 3, 7)
    result = run_scf(operators, 0.2, 1.0, 0.4, 0.2)
    assert result.converged
    assert result.chi_x.shape == (2, 2)
    assert result.chi_y.shape == (3, 1)
    assert result.density.shape == (2, 3)
    assert result.density.sum() == pytest.approx(7.0, abs=1e-10)
    assert result.E_total == pytest.approx(result.E0 + result.E_const, abs=1e-14)
    assert result.E_total_per_site == pytest.approx(result.E_total / 6.0, abs=1e-14)
    assert result.eigen_residual <= 1e-9
    assert result.chi_x_mean_abs == pytest.approx(np.abs(result.chi_x).mean(), abs=1e-14)
    assert result.chi_y_mean_abs == pytest.approx(np.abs(result.chi_y).mean(), abs=1e-14)
    all_bonds = np.concatenate([result.chi_x.ravel(), result.chi_y.ravel()])
    assert result.chi_mean_abs == pytest.approx(np.abs(all_bonds).mean(), abs=1e-14)
    assert result.chi_init_x == 0.4
    assert result.chi_init_y == 0.2


def test_dipole_statistics_match_a_direct_calculation():
    operators = operators_for(4, 1, 4, 6)
    result = run_scf(operators, 0.1, 1.0)
    H = operators.hamiltonian(0.1, 1.0, result.chi_x)
    _, vectors = np.linalg.eigh(H.toarray())
    probabilities = vectors[:, 0] ** 2
    mean = probabilities @ operators.basis.px
    assert result.px_mean == pytest.approx(mean, abs=1e-6)
    assert result.px_var == pytest.approx(probabilities @ operators.basis.px**2 - mean**2, abs=1e-5)
    assert result.py_mean == 0.0 and result.py_var == 0.0


def test_dipole_variance_with_a_nonzero_mean():
    # An asymmetric window gives the state a nonzero mean dipole.
    operators = operators_for(4, 1, 4, 6, DipoleWindow(px_min=2, px_max=8))
    result = run_scf(operators, 0.1, 1.0)
    assert result.converged
    H = operators.hamiltonian(0.1, 1.0, result.chi_x)
    _, vectors = np.linalg.eigh(H.toarray())
    probabilities = vectors[:, 0] ** 2
    mean = probabilities @ operators.basis.px
    assert mean > 1.0
    assert result.px_mean == pytest.approx(mean, abs=1e-5)
    assert result.px_var == pytest.approx(probabilities @ operators.basis.px**2 - mean**2, abs=1e-5)


# ---------------------------------------------------------------------------------------
# Dipole label of each row and column, on-site fluctuations
# ---------------------------------------------------------------------------------------
def test_row_label_matches_its_centred_form():
    """P_x(r) = 2 sum_{i=1}^{Lx} (Lx - i)(n_{i,r} - nbar_r), with nbar_r the mean of row r."""
    basis = Basis(Cluster(3, 2), nmax=2, N=5)
    rng = np.random.default_rng(1)
    probabilities = rng.random(basis.dimension)
    probabilities /= probabilities.sum()

    row_mean, row_var, column_mean, column_var = scf_module._line_dipole_statistics(probabilities, basis)

    occupations = basis.configs.reshape(-1, 2, 3).astype(float)  # [state][y][x]
    i = np.arange(1, 4)  # Sites numbered from 1, as in the centred form.
    for r in range(2):
        row = occupations[:, r, :]
        labels = 2 * ((3 - i) * (row - row.mean(axis=1, keepdims=True))).sum(axis=1)
        mean = probabilities @ labels
        assert row_mean[r] == pytest.approx(mean, abs=1e-12)
        assert row_var[r] == pytest.approx(probabilities @ (labels - mean) ** 2, abs=1e-12)

    # The row labels add up to the label p_x of the cluster, and the column labels to p_y.
    assert row_mean.sum() == pytest.approx(probabilities @ basis.px, abs=1e-12)
    assert column_mean.sum() == pytest.approx(probabilities @ basis.py, abs=1e-12)
    assert column_var.shape == (3,)


def test_total_dipole_is_conserved_inside_the_cluster_but_row_dipoles_are_not():
    # With zero fields only the terms inside the cluster act. They conserve p_x, but a
    # correlated hop along a column of three sites moves particles between rows.
    result = run_scf(operators_for(2, 3, 3, 6), 0.05, 1.0, chi_init_x=0.0, chi_init_y=0.0)
    assert result.converged and result.degeneracy == 1 and result.chi_mean_abs == 0.0
    assert result.px_var == pytest.approx(0.0, abs=1e-14)
    assert np.all(result.px_row_var > 1e-4)
    assert result.px_row_mean.sum() == pytest.approx(result.px_mean, abs=1e-14)


def test_one_row_label_equals_the_total():
    result = run_scf(operators_for(4, 1, 4, 6), 0.1, 1.0)
    assert result.px_row_mean == pytest.approx([result.px_mean], abs=1e-12)
    assert result.px_row_var == pytest.approx([result.px_var], abs=1e-12)
    assert np.all(result.py_column_mean == 0.0) and np.all(result.py_column_var == 0.0)
    assert result.px_var > 0.1  # The fields are nonzero at this J.


def test_onsite_fluctuations_match_a_direct_calculation():
    operators = operators_for(4, 1, 4, 6)
    result = run_scf(operators, 0.1, 1.0)
    H = operators.hamiltonian(0.1, 1.0, result.chi_x)
    _, vectors = np.linalg.eigh(H.toarray())
    probabilities = vectors[:, 0] ** 2
    occupations = operators.basis.configs.astype(float)
    density = probabilities @ occupations
    variance = probabilities @ occupations**2 - density**2
    assert result.onsite_var == pytest.approx(variance.reshape(1, 4), abs=1e-6)
    assert result.onsite_var_mean == pytest.approx(result.onsite_var.mean(), abs=1e-15)
    # The total N is fixed in a sector, but each site fluctuates.
    assert np.all(result.onsite_var > 0.01)


def test_onsite_fluctuations_of_degenerate_states():
    # At J = 0, three particles on two sites (nmax = 2) give two ground states, (2, 1) and
    # (1, 2), each without fluctuations. Their equal-weight average has n = 1.5 on each site
    # and a variance of 0.25: half the weight at 1, half at 2.
    result = run_scf(operators_for(2, 1, 2, 3), 0.0, 1.0)
    assert result.degeneracy == 2
    for state in result.degenerate_states:
        assert np.all(state.onsite_var == 0.0)
    assert result.density == pytest.approx(np.array([[1.5, 1.5]]), abs=1e-15)
    assert result.onsite_var == pytest.approx(np.array([[0.25, 0.25]]), abs=1e-15)
    assert result.onsite_var_mean == pytest.approx(0.25, abs=1e-15)


def test_one_row_has_no_y_values():
    result = run_scf(operators_for(4, 1, 4, 6), 0.1, 1.0)
    assert result.chi_y.shape == (4, 0)
    assert result.chi_y_mean_abs is None
    assert result.chi_init_y is None


def test_one_state_sector():
    result = run_scf(operators_for(3, 1, 2, 0), 0.2, 1.0)
    assert result.converged
    assert result.gap is None
    assert result.near_degenerate is False
    assert result.E_total == 0.0


def test_runs_are_reproducible():
    operators = operators_for(5, 1, 4, 10)
    first = run_scf(operators, 0.2, 1.0)
    second = run_scf(operators, 0.2, 1.0)
    assert first.E_total == second.E_total
    assert np.array_equal(first.chi_x, second.chi_x)


def test_mixing_reaches_the_same_solution():
    operators = operators_for(2, 1, 2, 2)
    plain = run_scf(operators, 0.25, 1.0, 0.5)
    mixed = run_scf(operators, 0.25, 1.0, 0.5, settings=ScfSettings(alpha=0.5))
    assert mixed.converged
    assert mixed.E_total == pytest.approx(plain.E_total, abs=1e-6)
    # Mixing changes the path to the solution.
    assert mixed.iterations != plain.iterations


def test_reported_fields_are_the_output_of_the_last_iteration():
    operators = operators_for(4, 1, 4, 6)
    result = run_scf(operators, 0.2, 1.0, 0.3, settings=ScfSettings(t_max=1))

    H = operators.hamiltonian(0.2, 1.0, np.full((1, 3), 0.3))
    _, vectors = np.linalg.eigh(H.toarray())
    ground = vectors[:, 0]
    expected = [ground @ (bond @ ground) for bond in operators.bond_x[0]]
    assert np.allclose(result.chi_x[0], expected, atol=1e-9, rtol=0)
    assert not np.allclose(result.chi_x[0], 0.3, atol=1e-3, rtol=0)


# ---------------------------------------------------------------------------------------
# Invalid input
# ---------------------------------------------------------------------------------------
def test_empty_basis_is_rejected():
    with pytest.raises(ValueError):
        run_scf(operators_for(3, 1, 1, 5), 0.2, 1.0)


@pytest.mark.parametrize(
    "options",
    [{"alpha": 0.0}, {"alpha": 1.5}, {"t_max": 0}, {"energy_mode": "other"},
     {"alternating_window": 0}],
)
def test_invalid_settings_are_rejected(options):
    with pytest.raises(ValueError):
        ScfSettings(**options)


def test_array_initial_fields_need_both_directions():
    with pytest.raises(ValueError):
        run_scf(operators_for(2, 2, 2, 4), 0.2, 1.0, np.full((2, 1), 0.3))
