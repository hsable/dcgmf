"""Tests for the bond operators and the cluster Hamiltonian H_C."""

import numpy as np
import pytest
import scipy.sparse as sp

from dcgmf import (
    Basis,
    Cluster,
    ClusterOperators,
    DipoleWindow,
    boundary_fields,
    uniform_fields,
)


def random_fields(cluster, seed):
    rng = np.random.default_rng(seed)
    chi_x = rng.uniform(-1.0, 1.0, (cluster.Ly, cluster.Lx - 1))
    chi_y = rng.uniform(-1.0, 1.0, (cluster.Lx, cluster.Ly - 1))
    return chi_x, chi_y


def max_difference(a, b):
    """Largest absolute element of a - b."""
    difference = sp.csr_matrix(a - b)
    return 0.0 if difference.nnz == 0 else float(abs(difference).max())


class KroneckerModel:
    """Test-only construction of H_C, written directly from the formulas of the method.

    Operators act on the full space of all occupation patterns, built from Kronecker products
    of single-site matrices. It shares no code with ``dcgmf.operators``.
    """

    def __init__(self, cluster, nmax):
        self.Lx, self.Ly = cluster.Lx, cluster.Ly
        self.n_sites = cluster.Lx * cluster.Ly
        self.site_dim = nmax + 1
        single = sp.csr_matrix(np.diag(np.sqrt(np.arange(1.0, nmax + 1)), k=1))
        self.b = [self._embed(single, s) for s in range(self.n_sites)]
        self.bd = [op.T.tocsr() for op in self.b]

    def _embed(self, single, site):
        left = sp.identity(self.site_dim**site, format="csr")
        right = sp.identity(self.site_dim ** (self.n_sites - 1 - site), format="csr")
        return sp.kron(sp.kron(left, single, format="csr"), right, format="csr")

    def s(self, x, y):
        return x + self.Lx * y

    def t_x(self, m, y):
        return self.bd[self.s(m, y)] @ self.b[self.s(m + 1, y)]

    def t_y(self, x, m):
        return self.bd[self.s(x, m)] @ self.b[self.s(x, m + 1)]

    def hop(self, left, center, right):
        return self.bd[left] @ self.b[center] @ self.b[center] @ self.bd[right]

    def hamiltonian(self, J, U, mu, chi_x, chi_y):
        Lx, Ly = self.Lx, self.Ly
        dim = self.site_dim**self.n_sites
        H = sp.csr_matrix((dim, dim))

        for site in range(self.n_sites):
            n = self.bd[site] @ self.b[site]
            H = H + 0.5 * U * (n @ n - n) - mu * n

        for y in range(Ly):
            for c in range(1, Lx - 1):
                A = self.hop(self.s(c - 1, y), self.s(c, y), self.s(c + 1, y))
                H = H - J * (A + A.T)
        for x in range(Lx):
            for c in range(1, Ly - 1):
                A = self.hop(self.s(x, c - 1), self.s(x, c), self.s(x, c + 1))
                H = H - J * (A + A.T)

        for y in range(Ly):
            f_left, f_right = chi_x[y][Lx - 2], chi_x[y][0]
            first, last = self.t_x(0, y), self.t_x(Lx - 2, y)
            H = H - J * (f_left * (first + first.T) + f_right * (last + last.T))
        if Ly >= 2:
            for x in range(Lx):
                f_bottom, f_top = chi_y[x][Ly - 2], chi_y[x][0]
                first, last = self.t_y(x, 0), self.t_y(x, Ly - 2)
                H = H - J * (f_bottom * (first + first.T) + f_top * (last + last.T))
        return H.tocsr()

    def project(self, operator, basis):
        powers = self.site_dim ** np.arange(self.n_sites - 1, -1, -1, dtype=np.int64)
        indices = basis.configs @ powers
        return operator[indices][:, indices]


def relabeled(matrix, basis, site_map):
    """Return ``Q H Q^T``, where ``Q`` moves the occupation of site s to ``site_map[s]``."""
    images = np.empty_like(basis.configs)
    images[:, site_map] = basis.configs
    permutation = basis.index_of(images)
    assert np.all(permutation >= 0)
    dim = basis.dimension
    Q = sp.csr_matrix((np.ones(dim), (permutation, np.arange(dim))), shape=(dim, dim))
    return Q @ matrix @ Q.T


# ---------------------------------------------------------------------------------------
# Matrix element
# ---------------------------------------------------------------------------------------
def test_t2_matrix_element():
    J = 0.37
    basis = Basis(Cluster(3), nmax=3, N=6)
    operators = ClusterOperators(basis)
    H = operators.hamiltonian(J, 1.0, *uniform_fields(basis.cluster, 0.0)).toarray()

    final = int(basis.index_of(np.array([3, 0, 3])))
    initial = int(basis.index_of(np.array([2, 2, 2])))
    assert H[final, initial] == pytest.approx(-np.sqrt(18.0) * J, abs=1e-14)
    assert H[initial, final] == pytest.approx(-np.sqrt(18.0) * J, abs=1e-14)


# ---------------------------------------------------------------------------------------
# Hermiticity
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "Lx,Ly,nmax,N",
    [(2, 1, 3, 3), (4, 1, 3, 6), (2, 2, 2, 4), (3, 2, 2, 6), (2, 3, 3, 7), (3, 3, 2, 9)],
)
def test_t5_hamiltonian_is_symmetric(Lx, Ly, nmax, N):
    cluster = Cluster(Lx, Ly)
    operators = ClusterOperators(Basis(cluster, nmax, N))
    for seed in range(3):
        H = operators.hamiltonian(0.3, 1.0, *random_fields(cluster, seed), mu=0.2)
        assert max_difference(H, H.T) <= 1e-14


# ---------------------------------------------------------------------------------------
# Conservation laws
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("Lx,Ly,nmax,N", [(4, 1, 3, 6), (3, 2, 3, 7), (3, 3, 2, 9)])
def test_t6_intra_hopping_conserves_dipole(Lx, Ly, nmax, N):
    basis = Basis(Cluster(Lx, Ly), nmax, N)
    hopping = ClusterOperators(basis).intra_hopping.tocoo()
    assert hopping.nnz > 0
    assert np.all(basis.configs[hopping.row].sum(axis=1) == N)
    assert np.array_equal(basis.px[hopping.row], basis.px[hopping.col])
    assert np.array_equal(basis.py[hopping.row], basis.py[hopping.col])


@pytest.mark.parametrize("Lx,Ly,nmax,N", [(4, 1, 3, 6), (3, 2, 3, 7), (3, 3, 2, 9)])
def test_t6_bonds_raise_their_dipole_by_two(Lx, Ly, nmax, N):
    basis = Basis(Cluster(Lx, Ly), nmax, N)
    operators = ClusterOperators(basis)

    for row in operators.bond_x:
        for bond in row:
            coo = bond.tocoo()
            assert coo.nnz > 0
            assert np.all(basis.px[coo.row] - basis.px[coo.col] == 2)
            assert np.array_equal(basis.py[coo.row], basis.py[coo.col])

    for column in operators.bond_y:
        for bond in column:
            coo = bond.tocoo()
            assert coo.nnz > 0
            assert np.all(basis.py[coo.row] - basis.py[coo.col] == 2)
            assert np.array_equal(basis.px[coo.row], basis.px[coo.col])


# ---------------------------------------------------------------------------------------
# Independent construction
# ---------------------------------------------------------------------------------------
KRONECKER_CASES = [
    (2, 1, 3, 3, None),
    (3, 1, 3, 5, None),
    (4, 1, 2, 4, None),
    (5, 1, 2, 5, None),
    (4, 1, 3, 6, DipoleWindow(px_min=-4, px_max=4)),
    (2, 2, 2, 4, None),
    (3, 2, 2, 6, None),
    (2, 3, 2, 6, None),
    (3, 2, 2, 6, DipoleWindow(px_min=-4, px_max=4, py_min=-3, py_max=3)),
    (3, 3, 2, 9, None),
]


@pytest.mark.parametrize("Lx,Ly,nmax,N,window", KRONECKER_CASES)
def test_t7_matches_kronecker_construction(Lx, Ly, nmax, N, window):
    cluster = Cluster(Lx, Ly)
    basis = Basis(cluster, nmax, N, window)
    operators = ClusterOperators(basis)
    model = KroneckerModel(cluster, nmax)

    chi_x, chi_y = random_fields(cluster, seed=Lx + 10 * Ly + N)
    J, U, mu = 0.27, 1.3, 0.41
    produced = operators.hamiltonian(J, U, chi_x, chi_y, mu=mu)
    reference = model.project(model.hamiltonian(J, U, mu, chi_x, chi_y), basis)
    assert max_difference(produced, reference) <= 1e-12


@pytest.mark.parametrize("Lx,Ly,nmax,N", [(4, 1, 3, 6), (3, 2, 2, 6)])
def test_bond_operators_match_kronecker_construction(Lx, Ly, nmax, N):
    cluster = Cluster(Lx, Ly)
    basis = Basis(cluster, nmax, N)
    operators = ClusterOperators(basis)
    model = KroneckerModel(cluster, nmax)

    for y in range(Ly):
        for m in range(Lx - 1):
            reference = model.project(model.t_x(m, y), basis)
            assert max_difference(operators.bond_x[y][m], reference) <= 1e-12
    for x in range(Lx):
        for m in range(Ly - 1):
            reference = model.project(model.t_y(x, m), basis)
            assert max_difference(operators.bond_y[x][m], reference) <= 1e-12


# ---------------------------------------------------------------------------------------
# Lattice symmetry
# ---------------------------------------------------------------------------------------
SYMMETRY_CASES = [
    (4, 1, 3, 6, None),
    (4, 1, 3, 6, DipoleWindow(px_min=-4, px_max=4)),
    (3, 2, 2, 6, None),
    (2, 3, 2, 6, None),
    (3, 3, 2, 3, None),
]


@pytest.mark.parametrize("Lx,Ly,nmax,N,window", SYMMETRY_CASES)
def test_t8_reflection_in_x(Lx, Ly, nmax, N, window):
    cluster = Cluster(Lx, Ly)
    basis = Basis(cluster, nmax, N, window)
    operators = ClusterOperators(basis)
    chi_x, chi_y = random_fields(cluster, seed=5)

    site_map = [cluster.site(Lx - 1 - x, y) for y in range(Ly) for x in range(Lx)]
    original = operators.hamiltonian(0.3, 1.0, chi_x, chi_y)
    reflected = operators.hamiltonian(0.3, 1.0, chi_x[:, ::-1], chi_y[::-1, :])
    assert max_difference(relabeled(original, basis, site_map), reflected) <= 1e-12


@pytest.mark.parametrize("Lx,Ly,nmax,N,window", [case for case in SYMMETRY_CASES if case[1] > 1])
def test_t8_reflection_in_y(Lx, Ly, nmax, N, window):
    cluster = Cluster(Lx, Ly)
    basis = Basis(cluster, nmax, N, window)
    operators = ClusterOperators(basis)
    chi_x, chi_y = random_fields(cluster, seed=6)

    site_map = [cluster.site(x, Ly - 1 - y) for y in range(Ly) for x in range(Lx)]
    original = operators.hamiltonian(0.3, 1.0, chi_x, chi_y)
    reflected = operators.hamiltonian(0.3, 1.0, chi_x[::-1, :], chi_y[:, ::-1])
    assert max_difference(relabeled(original, basis, site_map), reflected) <= 1e-12


@pytest.mark.parametrize("L,nmax,N", [(2, 2, 4), (2, 3, 5), (3, 2, 3)])
def test_t8_exchange_of_x_and_y(L, nmax, N):
    cluster = Cluster(L, L)
    basis = Basis(cluster, nmax, N)
    operators = ClusterOperators(basis)
    chi_x, chi_y = random_fields(cluster, seed=7)

    original = operators.hamiltonian(0.3, 1.0, chi_x, chi_y)
    exchanged = operators.hamiltonian(0.3, 1.0, chi_y, chi_x)

    # The required check: both Hamiltonians have the same spectrum.
    spectrum = np.linalg.eigvalsh(original.toarray())
    assert np.allclose(spectrum, np.linalg.eigvalsh(exchanged.toarray()), atol=1e-11, rtol=0)

    # A stronger check: relabeling the sites maps one matrix exactly onto the other.
    site_map = [cluster.site(y, x) for y in range(L) for x in range(L)]
    assert max_difference(relabeled(original, basis, site_map), exchanged) <= 1e-12


# ---------------------------------------------------------------------------------------
# Further checks of the construction
# ---------------------------------------------------------------------------------------
def test_two_site_hamiltonian_by_hand():
    J, U, chi = 0.4, 1.0, 0.7
    basis = Basis(Cluster(2), nmax=2, N=2)
    H = ClusterOperators(basis).hamiltonian(J, U, [[chi]]).toarray()

    # Basis order is (0,2), (1,1), (2,0). Both boundary terms act on the single bond.
    a = -2.0 * J * chi * np.sqrt(2.0)
    expected = np.array([[U, a, 0.0], [a, 0.0, a], [0.0, a, U]])
    assert np.allclose(H, expected, atol=1e-14, rtol=0)


def test_boundary_closure_uses_the_opposite_edge():
    cluster = Cluster(4, 3)
    chi_x = np.arange(9.0).reshape(3, 3)
    chi_y = 100.0 + np.arange(8.0).reshape(4, 2)
    fields = boundary_fields(cluster, chi_x, chi_y)

    assert np.array_equal(fields.x_left, chi_x[:, 2])
    assert np.array_equal(fields.x_right, chi_x[:, 0])
    assert np.array_equal(fields.y_bottom, chi_y[:, 1])
    assert np.array_equal(fields.y_top, chi_y[:, 0])


def test_chemical_potential_shifts_the_diagonal_by_minus_mu_n():
    cluster = Cluster(3, 2)
    basis = Basis(cluster, nmax=2, N=5)
    operators = ClusterOperators(basis)
    fields = random_fields(cluster, seed=8)

    shift = operators.hamiltonian(0.3, 1.0, *fields, mu=0.6) - operators.hamiltonian(
        0.3, 1.0, *fields
    )
    expected = -0.6 * 5 * sp.identity(basis.dimension, format="csr")
    assert max_difference(shift, expected) <= 1e-13


def test_each_call_returns_an_independent_matrix():
    cluster = Cluster(3)
    operators = ClusterOperators(Basis(cluster, nmax=2, N=3))
    first = operators.hamiltonian(0.3, 1.0, *uniform_fields(cluster, 0.5))
    saved = first.toarray()
    operators.hamiltonian(0.3, 1.0, *uniform_fields(cluster, 0.9))
    assert np.array_equal(first.toarray(), saved)


def test_small_and_empty_sectors():
    cluster = Cluster(3)
    single = ClusterOperators(Basis(cluster, nmax=2, N=0))
    assert single.hamiltonian(0.3, 1.0, *uniform_fields(cluster, 0.5)).toarray().tolist() == [[0.0]]

    empty = ClusterOperators(Basis(cluster, nmax=1, N=5))
    assert empty.hamiltonian(0.3, 1.0, *uniform_fields(cluster, 0.5)).shape == (0, 0)


@pytest.mark.parametrize(
    "chi_x,chi_y",
    [
        (np.zeros((2, 2)), np.zeros((3, 1))),  # wrong chi_x shape
        (np.zeros((2, 1)), np.zeros((2, 2))),  # wrong chi_y shape
        (np.zeros((2, 1)), None),  # chi_y is required when Ly >= 2
        (np.zeros((2, 1), dtype=complex), np.zeros((2, 1))),  # complex fields
    ],
)
def test_invalid_fields_are_rejected(chi_x, chi_y):
    operators = ClusterOperators(Basis(Cluster(2, 2), nmax=2, N=4))
    with pytest.raises(ValueError):
        operators.hamiltonian(0.3, 1.0, chi_x, chi_y)


@pytest.mark.parametrize("J,U", [(-0.1, 1.0), (0.1, 0.0), (0.1, -1.0)])
def test_invalid_couplings_are_rejected(J, U):
    cluster = Cluster(2)
    operators = ClusterOperators(Basis(cluster, nmax=2, N=2))
    with pytest.raises(ValueError):
        operators.hamiltonian(J, U, *uniform_fields(cluster, 0.5))
