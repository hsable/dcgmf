"""Tests for the cluster geometry, the dipole labels and the basis."""

import itertools

import numpy as np
import pytest

from dcgmf import Basis, Cluster, DipoleWindow, count_configurations


def dipole_labels(config, Lx, Ly):
    """Evaluate the dipole labels directly from site coordinates."""
    px = py = 0
    for y in range(Ly):
        for x in range(Lx):
            n = config[x + Lx * y]
            px += (Lx - 1 - 2 * x) * n
            py += (Ly - 1 - 2 * y) * n
    return px, py


def brute_force_states(Lx, Ly, nmax, N, window=None):
    """List allowed configurations by testing every occupation pattern."""
    window = window or DipoleWindow()
    states = []
    for config in itertools.product(range(nmax + 1), repeat=Lx * Ly):
        if sum(config) != N:
            continue
        px, py = dipole_labels(config, Lx, Ly)
        if window.px_min is not None and not window.px_min <= px <= window.px_max:
            continue
        if Ly > 1 and window.py_min is not None and not window.py_min <= py <= window.py_max:
            continue
        states.append(config)
    return states


def as_tuples(basis):
    return [tuple(int(n) for n in config) for config in basis.configs]


def test_t3_basis_count_without_window():
    assert Basis(Cluster(3), nmax=2, N=3).dimension == 7


def test_t3_basis_states_with_window():
    basis = Basis(Cluster(3), nmax=2, N=3, window=DipoleWindow(px_min=-2, px_max=2))
    expected = {(1, 1, 1), (2, 0, 1), (1, 2, 0), (0, 2, 1), (1, 0, 2)}
    assert basis.dimension == 5
    assert set(as_tuples(basis)) == expected


@pytest.mark.parametrize("Lx,Ly", [(2, 1), (3, 1), (5, 1), (2, 2), (3, 2), (2, 3)])
@pytest.mark.parametrize("nmax", [1, 2, 3])
def test_enumeration_matches_brute_force(Lx, Ly, nmax):
    for N in range(nmax * Lx * Ly + 2):
        basis = Basis(Cluster(Lx, Ly), nmax, N)
        assert as_tuples(basis) == brute_force_states(Lx, Ly, nmax, N)


@pytest.mark.parametrize(
    "window",
    [
        DipoleWindow(px_min=-2, px_max=2),
        DipoleWindow(py_min=-1, py_max=3),
        DipoleWindow(px_min=0, px_max=4, py_min=-2, py_max=2),
        DipoleWindow(px_min=1, px_max=1),
    ],
)
def test_windows_match_brute_force(window):
    basis = Basis(Cluster(3, 2), nmax=2, N=6, window=window)
    assert as_tuples(basis) == brute_force_states(3, 2, 2, 6, window)


def test_dipole_labels_match_definition():
    basis = Basis(Cluster(3, 2), nmax=3, N=7)
    for config, px, py in zip(basis.configs, basis.px, basis.py):
        assert (px, py) == dipole_labels(config, 3, 2)


def test_py_is_zero_and_y_window_is_ignored_for_one_row():
    window = DipoleWindow(py_min=5, py_max=7)
    basis = Basis(Cluster(4), nmax=2, N=4, window=window)
    assert basis.dimension == Basis(Cluster(4), nmax=2, N=4).dimension
    assert np.all(basis.py == 0)
    assert basis.window.py_min is None and basis.window.py_max is None


def test_wide_window_keeps_every_state():
    plain = Basis(Cluster(3, 2), nmax=3, N=8)
    wide = DipoleWindow(px_min=-100, px_max=100, py_min=-100, py_max=100)
    assert np.array_equal(Basis(Cluster(3, 2), nmax=3, N=8, window=wide).configs, plain.configs)


def test_index_of_round_trip():
    basis = Basis(Cluster(3, 2), nmax=3, N=7)
    assert np.array_equal(basis.index_of(basis.configs), np.arange(basis.dimension))


@pytest.mark.parametrize(
    "config",
    [
        (3, 0, 0),  # above the cutoff
        (1, 1, 0),  # wrong particle number
        (-1, 2, 2),  # negative occupation
        (2, 1, 0),  # outside the dipole window
    ],
)
def test_index_of_rejects_states_outside_basis(config):
    basis = Basis(Cluster(3), nmax=2, N=3, window=DipoleWindow(px_min=-2, px_max=2))
    assert basis.index_of(np.array(config)) == -1


def test_sector_above_capacity_is_empty():
    basis = Basis(Cluster(3), nmax=2, N=7)
    assert basis.dimension == 0
    assert basis.index_of(np.array([2, 2, 3])) == -1


def test_occupation_grid_is_indexed_y_then_x():
    basis = Basis(Cluster(3, 2), nmax=3, N=6)
    index = int(basis.index_of(np.array([0, 1, 2, 3, 0, 0])))
    grid = basis.occupation_grid(index)
    assert grid.shape == (2, 3)
    assert grid[0, 2] == 2 and grid[1, 0] == 3


def test_dimension_of_the_3x3_cluster():
    polynomial = np.array([1], dtype=np.int64)
    for _ in range(9):
        polynomial = np.convolve(polynomial, np.ones(5, dtype=np.int64))
    assert Basis(Cluster(3, 3), nmax=4, N=18).dimension == polynomial[18]


# ---------------------------------------------------------------------------------------
# Counting the states without building them
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("Lx,Ly,nmax", [(2, 1, 1), (3, 1, 2), (4, 1, 3), (3, 2, 2), (2, 3, 4)])
def test_count_configurations_matches_the_basis(Lx, Ly, nmax):
    counts = count_configurations(Lx * Ly, nmax)
    assert len(counts) == nmax * Lx * Ly + 1
    assert counts == [Basis(Cluster(Lx, Ly), nmax, N).dimension for N in range(len(counts))]


def test_count_configurations_of_the_3x3_cluster():
    counts = count_configurations(9, 4)
    assert counts[18] == 180325
    assert sum(counts) == 5**9  # Every occupation pattern has exactly one N.


def test_count_configurations_of_a_cluster_too_large_to_build():
    # A 4x4 cluster with nmax = 4 has 5**16 patterns. Counting them is still exact.
    counts = count_configurations(16, 4)
    assert sum(counts) == 5**16
    assert counts == counts[::-1]  # Replacing n by nmax - n maps N to 64 - N.


@pytest.mark.parametrize("Lx,Ly", [(1, 1), (0, 2), (3, 0)])
def test_invalid_cluster_sizes_are_rejected(Lx, Ly):
    with pytest.raises(ValueError):
        Cluster(Lx, Ly)


@pytest.mark.parametrize(
    "bounds",
    [{"px_min": 0}, {"py_max": 2}, {"px_min": 3, "px_max": 1}],
)
def test_invalid_windows_are_rejected(bounds):
    with pytest.raises(ValueError):
        DipoleWindow(**bounds)
