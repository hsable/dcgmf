"""Tests for the ground-state solver, including degenerate ground states."""

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import ArpackNoConvergence

import dcgmf.solver as solver_module
from dcgmf import (
    Basis,
    Cluster,
    ClusterOperators,
    DipoleWindow,
    EigensolverError,
    GroundStateSolver,
    find_blocks,
    uniform_fields,
)

TOLERANCE = 1e-9


def spectrum(H):
    return np.linalg.eigvalsh(H.toarray())


def degeneracy_of(values):
    return int(np.count_nonzero(values < values[0] + TOLERANCE))


def configurations(basis, state):
    return [tuple(int(n) for n in basis.configs[i]) for i in state.indices]


def random_fields(cluster, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(0.05, 1.0, (cluster.Ly, cluster.Lx - 1)), rng.uniform(
        0.05, 1.0, (cluster.Lx, cluster.Ly - 1)
    )


# ---------------------------------------------------------------------------------------
# Block search
# ---------------------------------------------------------------------------------------
def test_typical_point_is_one_block():
    cluster = Cluster(4)
    operators = ClusterOperators(Basis(cluster, nmax=4, N=6))
    H = operators.hamiltonian(0.1, 1.0, *uniform_fields(cluster, 0.3))
    structure = find_blocks(H, TOLERANCE)
    assert structure.n_blocks == 1
    assert structure.singletons.size == 0
    assert np.array_equal(structure.blocks[0], np.arange(operators.basis.dimension))


def test_zero_hopping_makes_every_state_its_own_block():
    cluster = Cluster(4)
    operators = ClusterOperators(Basis(cluster, nmax=4, N=9))
    H = operators.hamiltonian(0.0, 1.0, *uniform_fields(cluster, 0.3))
    structure = find_blocks(H, TOLERANCE)
    assert structure.n_blocks == operators.basis.dimension
    assert structure.blocks == ()


def test_single_boson_on_four_sites_splits_into_two_blocks():
    cluster = Cluster(4)
    basis = Basis(cluster, nmax=3, N=1)
    H = ClusterOperators(basis).hamiltonian(0.1, 1.0, np.array([[0.25, 0.0, 0.25]]))
    structure = find_blocks(H, TOLERANCE)
    groups = [{tuple(int(n) for n in basis.configs[i]) for i in block} for block in structure.blocks]
    assert structure.n_blocks == 2
    assert {(0, 0, 0, 1), (0, 0, 1, 0)} in groups
    assert {(0, 1, 0, 0), (1, 0, 0, 0)} in groups


@pytest.mark.parametrize(
    "element,expected_blocks",
    [(1e-10, 3), (1e-9, 3), (2e-9, 2), (1e-3, 2)],
)
def test_only_elements_above_the_tolerance_connect_states(element, expected_blocks):
    H = sp.csr_matrix([[0.0, element, 0.0], [element, 1.0, 0.0], [0.0, 0.0, 2.0]])
    assert find_blocks(H, TOLERANCE).n_blocks == expected_blocks


@pytest.mark.parametrize("element,expected_blocks", [(5e-11, 3), (1e-10, 3), (5e-10, 2)])
def test_solver_connects_states_above_the_connection_tolerance(element, expected_blocks):
    H = sp.csr_matrix([[0.0, element, 0.0], [element, 1.0, 0.0], [0.0, 0.0, 2.0]])
    assert GroundStateSolver(U=1.0).solve(H).n_blocks == expected_blocks


def test_connection_tolerance_scales_with_the_interaction():
    H = sp.csr_matrix([[0.0, 5e-10, 0.0], [5e-10, 1.0, 0.0], [0.0, 0.0, 2.0]])
    assert GroundStateSolver(U=10.0).solve(H).n_blocks == 3


# ---------------------------------------------------------------------------------------
# Degenerate ground states
# ---------------------------------------------------------------------------------------
def test_zero_hopping_returns_pure_occupation_states():
    cluster = Cluster(4)
    basis = Basis(cluster, nmax=4, N=9)
    H = ClusterOperators(basis).hamiltonian(0.0, 1.0, *uniform_fields(cluster, 0.3))
    manifold = GroundStateSolver(U=1.0).solve(H)

    assert manifold.degeneracy == 4
    assert manifold.energy == pytest.approx(6.0, abs=1e-12)
    found = {configurations(basis, state)[0] for state in manifold.states}
    assert found == {(3, 2, 2, 2), (2, 3, 2, 2), (2, 2, 3, 2), (2, 2, 2, 3)}
    for state in manifold.states:
        assert state.indices.size == 1
        assert state.amplitudes[0] == 1.0


def test_single_boson_states_stay_on_their_own_blocks():
    cluster = Cluster(4)
    basis = Basis(cluster, nmax=3, N=1)
    H = ClusterOperators(basis).hamiltonian(0.1, 1.0, np.array([[0.25, 0.0, 0.25]]))
    manifold = GroundStateSolver(U=1.0).solve(H)

    assert manifold.degeneracy == 2
    assert manifold.energy == pytest.approx(-0.025, abs=1e-12)
    supports = [set(configurations(basis, state)) for state in manifold.states]
    assert {(0, 0, 0, 1), (0, 0, 1, 0)} in supports
    assert {(0, 1, 0, 0), (1, 0, 0, 0)} in supports
    for state in manifold.states:
        assert np.allclose(np.abs(state.amplitudes), np.sqrt(0.5), atol=1e-12, rtol=0)


CASES = [
    (3, 1, 3, 4, None),
    (4, 1, 3, 1, None),
    (4, 1, 3, 11, None),
    (4, 1, 4, 6, None),
    (2, 2, 3, 5, None),
    (3, 2, 2, 6, None),
    (4, 1, 3, 2, DipoleWindow(px_min=-1, px_max=1)),
    (5, 1, 3, 4, DipoleWindow(px_min=-2, px_max=2)),
    (3, 2, 2, 5, DipoleWindow(px_min=-2, px_max=2, py_min=-1, py_max=1)),
]


@pytest.mark.parametrize("Lx,Ly,nmax,N,window", CASES)
@pytest.mark.parametrize("J", [0.0, 0.05, 0.3])
@pytest.mark.parametrize("value", [0.0, 0.3])
def test_ground_states_match_the_full_spectrum(Lx, Ly, nmax, N, window, J, value):
    cluster = Cluster(Lx, Ly)
    operators = ClusterOperators(Basis(cluster, nmax, N, window))
    H = operators.hamiltonian(J, 1.0, *uniform_fields(cluster, value))
    values = spectrum(H)
    manifold = GroundStateSolver(U=1.0).solve(H)

    assert manifold.energy == pytest.approx(values[0], abs=1e-10)
    assert manifold.degeneracy == degeneracy_of(values)
    # Each returned state is a normalized eigenstate, and all of them are orthogonal.
    vectors = np.column_stack([s.vector(H.shape[0]) for s in manifold.states])
    assert np.allclose(vectors.T @ vectors, np.eye(manifold.degeneracy), atol=1e-10, rtol=0)
    assert np.allclose(H @ vectors, manifold.energy * vectors, atol=1e-9, rtol=0)


# ---------------------------------------------------------------------------------------
# ARPACK and the dense solver
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("Lx,Ly,nmax,N", [(5, 1, 3, 7), (4, 1, 4, 8), (3, 2, 3, 8), (3, 3, 2, 8)])
def test_arpack_agrees_with_the_dense_solver(Lx, Ly, nmax, N):
    cluster = Cluster(Lx, Ly)
    operators = ClusterOperators(Basis(cluster, nmax, N))
    H = operators.hamiltonian(0.2, 1.0, *random_fields(cluster, seed=N))

    dense = GroundStateSolver(U=1.0, dense_limit=10**6).solve(H)
    arpack = GroundStateSolver(U=1.0, dense_limit=0).solve(H)

    assert arpack.degeneracy == dense.degeneracy == 1
    assert arpack.energy == pytest.approx(dense.energy, abs=1e-10)
    overlap = abs(arpack.states[0].amplitudes @ dense.states[0].amplitudes)
    assert overlap == pytest.approx(1.0, abs=1e-10)


def test_arpack_finds_degenerate_blocks():
    cluster = Cluster(4)
    basis = Basis(cluster, nmax=3, N=11)
    H = ClusterOperators(basis).hamiltonian(0.1, 1.0, np.array([[0.75, 0.0, 0.75]]))
    values = spectrum(H)
    manifold = GroundStateSolver(U=1.0, dense_limit=0).solve(H)
    assert manifold.degeneracy == degeneracy_of(values) == 2


def test_default_path_uses_arpack_above_the_dense_limit():
    cluster = Cluster(5)
    operators = ClusterOperators(Basis(cluster, nmax=4, N=10))
    assert operators.basis.dimension > solver_module.DENSE_BLOCK_LIMIT
    H = operators.hamiltonian(0.2, 1.0, *uniform_fields(cluster, 0.3))
    solver = GroundStateSolver(U=1.0)
    manifold = solver.solve(H)
    assert manifold.energy == pytest.approx(spectrum(H)[0], abs=1e-10)
    assert solver.final_check(H, manifold).residual_ok


def test_warm_start_on_an_unchanged_matrix():
    cluster = Cluster(5)
    operators = ClusterOperators(Basis(cluster, nmax=4, N=10))
    H = operators.hamiltonian(0.2, 1.0, *uniform_fields(cluster, 0.3))
    solver = GroundStateSolver(U=1.0)
    first = solver.solve(H)
    second = solver.solve(H)
    assert second.energy == pytest.approx(first.energy, abs=1e-10)


def test_results_are_reproducible():
    cluster = Cluster(5)
    operators = ClusterOperators(Basis(cluster, nmax=4, N=10))
    H = operators.hamiltonian(0.2, 1.0, *uniform_fields(cluster, 0.3))
    first = GroundStateSolver(U=1.0, seed=3).solve(H)
    second = GroundStateSolver(U=1.0, seed=3).solve(H)
    assert np.array_equal(first.states[0].amplitudes, second.states[0].amplitudes)


def test_block_structure_follows_the_fields():
    cluster = Cluster(4)
    operators = ClusterOperators(Basis(cluster, nmax=3, N=1))
    solver = GroundStateSolver(U=1.0)

    both = operators.hamiltonian(0.1, 1.0, np.array([[0.25, 0.0, 0.25]]))
    assert solver.solve(both).n_blocks == 2
    remembered = solver.structure

    # The same connections with other values keep the remembered structure.
    solver.solve(operators.hamiltonian(0.1, 1.0, np.array([[0.4, 0.0, 0.3]])))
    assert solver.structure is remembered

    # Switching off one boundary field splits one block into two single states.
    assert solver.solve(operators.hamiltonian(0.1, 1.0, np.array([[0.25, 0.0, 0.0]]))).n_blocks == 3
    assert solver.solve(both).n_blocks == 2


def test_arpack_retries_with_larger_subspaces(monkeypatch):
    real_eigsh = solver_module.eigsh
    subspaces = []

    def flaky(*args, **kwargs):
        subspaces.append(kwargs["ncv"])
        if len(subspaces) < 3:
            raise ArpackNoConvergence("no convergence", np.zeros(0), np.zeros((0, 0)))
        return real_eigsh(*args, **kwargs)

    monkeypatch.setattr(solver_module, "eigsh", flaky)
    cluster = Cluster(5)
    H = ClusterOperators(Basis(cluster, nmax=4, N=10)).hamiltonian(
        0.2, 1.0, *uniform_fields(cluster, 0.3)
    )
    manifold = GroundStateSolver(U=1.0).solve(H)
    assert subspaces == [20, 40, 80]
    assert manifold.energy == pytest.approx(spectrum(H)[0], abs=1e-10)


def test_arpack_failure_is_reported(monkeypatch):
    def failing(*args, **kwargs):
        raise ArpackNoConvergence("no convergence", np.zeros(0), np.zeros((0, 0)))

    monkeypatch.setattr(solver_module, "eigsh", failing)
    cluster = Cluster(5)
    H = ClusterOperators(Basis(cluster, nmax=4, N=10)).hamiltonian(
        0.2, 1.0, *uniform_fields(cluster, 0.3)
    )
    with pytest.raises(EigensolverError):
        GroundStateSolver(U=1.0).solve(H)


# ---------------------------------------------------------------------------------------
# Final checks
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("Lx,Ly,nmax,N,window", CASES)
@pytest.mark.parametrize("J", [0.0, 0.05, 0.3])
@pytest.mark.parametrize("dense_limit", [100, 0])
def test_gap_matches_the_full_spectrum(Lx, Ly, nmax, N, window, J, dense_limit):
    cluster = Cluster(Lx, Ly)
    operators = ClusterOperators(Basis(cluster, nmax, N, window))
    H = operators.hamiltonian(J, 1.0, *uniform_fields(cluster, 0.3))
    if H.shape[0] < 2:
        pytest.skip("this sector has one state")
    values = spectrum(H)

    solver = GroundStateSolver(U=1.0, dense_limit=dense_limit)
    check = solver.final_check(H, solver.solve(H))
    assert check.gap == pytest.approx(values[1] - values[0], abs=1e-9)
    assert check.residual_ok
    assert check.unique_lowest


def test_one_state_sector_has_no_gap():
    cluster = Cluster(3)
    H = ClusterOperators(Basis(cluster, nmax=2, N=0)).hamiltonian(
        0.2, 1.0, *uniform_fields(cluster, 0.3)
    )
    solver = GroundStateSolver(U=1.0)
    manifold = solver.solve(H)
    check = solver.final_check(H, manifold)
    assert manifold.degeneracy == 1
    assert check.gap is None
    assert check.residual == 0.0


@pytest.mark.parametrize("size,dense_limit", [(3, 100), (120, 100), (120, 0)])
def test_equal_lowest_states_inside_one_block_are_flagged(size, dense_limit):
    # A fully connected graph with positive elements has size - 1 equal lowest states (-1).
    H = sp.csr_matrix(np.ones((size, size)) - np.eye(size))
    solver = GroundStateSolver(U=1.0, dense_limit=dense_limit)
    manifold = solver.solve(H)
    check = solver.final_check(H, manifold)
    assert manifold.energy == pytest.approx(-1.0, abs=1e-10)
    assert not check.unique_lowest


def test_a_large_residual_is_reported():
    H = sp.csr_matrix(np.diag([0.0, 1.0, 2.0]))
    solver = GroundStateSolver(U=1.0)
    manifold = solver.solve(H)
    wrong = sp.csr_matrix(H + sp.csr_matrix(([1e-6, 1e-6], ([0, 1], [1, 0])), shape=(3, 3)))
    check = solver.final_check(wrong, manifold)
    assert check.residual == pytest.approx(1e-6, rel=1e-6)
    assert not check.residual_ok


# ---------------------------------------------------------------------------------------
# Invalid input
# ---------------------------------------------------------------------------------------
def test_empty_matrix_is_rejected():
    with pytest.raises(ValueError):
        GroundStateSolver(U=1.0).solve(sp.csr_matrix((0, 0)))


@pytest.mark.parametrize("U", [0.0, -1.0])
def test_invalid_interaction_is_rejected(U):
    with pytest.raises(ValueError):
        GroundStateSolver(U=U)
