"""Tests for the charge gaps at integer filling (gaps.py).

The gaps are those of the cluster with the fields off. The dipole gap is not computed.
"""

import dataclasses

import json

import numpy as np
import pytest

from dcgmf import Basis, Cluster, ClusterOperators, DipoleWindow, GapResult, run_gap_scan
from dcgmf.gaps import gap_from_values
from dcgmf.output import gap_record


def as_json(record):
    """Write a record as one line and read it back, as a results file does."""
    return json.loads(json.dumps(record, allow_nan=False))


def dense_lowest(L, nmax, N, J, U, p=None):
    """Lowest energy of the open cluster with the fields off, by a full dense diagonalization."""
    window = None if p is None else DipoleWindow(px_min=p, px_max=p)
    basis = Basis(Cluster(L), nmax, N, window)
    H = ClusterOperators(basis).hamiltonian(J, U, np.zeros((1, L - 1))).toarray()
    return np.linalg.eigvalsh(H)[0]


# ---------------------------------------------------------------------------------------
# Exact values and an independent diagonalization
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("L", [3, 4, 5])
@pytest.mark.parametrize("filling", [1, 2])
def test_gaps_without_hopping_are_exact(L, filling):
    """At J = 0: adding a boson to |n, ..., n> costs U n and removing one gains U (n - 1), so
    Delta_c = U."""
    U = 1.5
    (result,) = run_gap_scan(Cluster(L), filling + 2, filling, [0.0], U=U)
    assert result.status == "ok" and result.N == filling * L
    assert result.E_N == pytest.approx(0.5 * U * L * filling * (filling - 1), abs=1e-12)
    assert result.mu_c_plus_relaxed == pytest.approx(U * filling, abs=1e-12)
    assert result.mu_c_minus_relaxed == pytest.approx(U * (filling - 1), abs=1e-12)
    assert result.charge_gap_relaxed == pytest.approx(U, abs=1e-12)
    if L % 2:
        assert result.charge_gap == pytest.approx(U, abs=1e-12)
    else:
        assert result.charge_gap is None and result.E_charge_plus is None


@pytest.mark.parametrize("L", [4, 5])
def test_energies_match_a_dense_diagonalization(L):
    nmax, filling, J, U = 3, 1, 0.13, 1.0
    (result,) = run_gap_scan(Cluster(L), nmax, filling, [J], U=U)
    N = filling * L
    assert result.E_N == pytest.approx(dense_lowest(L, nmax, N, J, U, 0), abs=1e-10)
    assert result.E_relaxed_plus == pytest.approx(dense_lowest(L, nmax, N + 1, J, U), abs=1e-10)
    assert result.E_relaxed_minus == pytest.approx(dense_lowest(L, nmax, N - 1, J, U), abs=1e-10)
    # The gaps are E(N + 1) + E(N - 1) - 2 E(N).
    if L % 2:
        assert result.E_charge_plus == pytest.approx(dense_lowest(L, nmax, N + 1, J, U, 0), abs=1e-10)
        assert result.E_charge_minus == pytest.approx(dense_lowest(L, nmax, N - 1, J, U, 0), abs=1e-10)
        assert result.charge_gap == pytest.approx(
            result.E_charge_plus + result.E_charge_minus - 2 * result.E_N, abs=1e-12
        )
    assert result.charge_gap_relaxed == pytest.approx(
        result.E_relaxed_plus + result.E_relaxed_minus - 2 * result.E_N, abs=1e-12
    )
    assert result.eigen_residual < 1e-9


def test_values_of_an_independent_calculation():
    """Values computed by a separate script with a direct sparse solver."""
    expected = {  # (L, J): (charge gap at P = 0, charge gap with P relaxed)
        (5, 0.06): (0.8497, 0.8262),
        (5, 0.10): (0.7061, 0.6763),
        (6, 0.06): (None, 0.8098),
        (6, 0.10): (None, 0.6224),
        (7, 0.06): (0.8250, 0.7933),
        (7, 0.10): (0.6298, 0.5677),
    }
    for L in (5, 6, 7):
        for result in run_gap_scan(Cluster(L), 4, 2, [0.06, 0.10]):
            charge, relaxed = expected[(L, result.J)]
            assert result.charge_gap_relaxed == pytest.approx(relaxed, abs=5e-5)
            if charge is None:
                assert result.charge_gap is None
            else:
                assert result.charge_gap == pytest.approx(charge, abs=5e-5)


# ---------------------------------------------------------------------------------------
# Symmetry and the two charge gaps
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("L", [6, 7])
def test_mirror_symmetry_and_the_relaxed_charge_gap(L):
    (result,) = run_gap_scan(Cluster(L), 4, 2, [0.08])
    # Reflection maps P to -P, so the lowest states at N +- 1 come with mirrored labels.
    for labels in (result.p_relaxed_plus, result.p_relaxed_minus):
        assert labels and set(labels) == {-p for p in labels}
    if L % 2:
        # Relaxing P can only lower the energies at N +- 1, which narrows the gap.
        assert result.charge_gap_relaxed <= result.charge_gap + 1e-12
        assert result.mu_c_plus_relaxed <= result.mu_c_plus + 1e-12
        assert result.mu_c_minus_relaxed >= result.mu_c_minus - 1e-12
    else:
        # N +- 1 is odd, and so is every label: the lowest states come as mirror pairs.
        assert result.charge_gap is None
        assert all(p % 2 == 1 for p in result.p_relaxed_plus + result.p_relaxed_minus)
        assert result.dimensions["N+1,P=0"] == 0 and result.dimensions["N-1,P=0"] == 0


def test_no_dipole_gap_is_computed():
    """The dipole gap was removed: no sector at P = +-1, and no dipole values in the result."""
    (result,) = run_gap_scan(Cluster(5), 3, 1, [0.1])
    assert set(result.dimensions) == {"N,P=0", "N+1,P=0", "N-1,P=0", "N+1", "N-1"}
    names = {item.name for item in dataclasses.fields(GapResult)}
    assert not {"dipole_gap", "mu_d_plus", "mu_d_minus", "E_dipole_plus", "E_dipole_minus"} & names


# ---------------------------------------------------------------------------------------
# The scan
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "arguments, message",
    [
        (dict(cluster=Cluster(3, 2), nmax=3, filling=1), "one row"),
        (dict(cluster=Cluster(4), nmax=3, filling=0), "between 1 and nmax - 1"),
        (dict(cluster=Cluster(4), nmax=3, filling=3), "between 1 and nmax - 1"),
        (dict(cluster=Cluster(4), nmax=3, filling=1.5), "whole number"),
        (dict(cluster=Cluster(4), nmax=3, filling=1, J_values=[-0.1]), "J must not be negative"),
        (dict(cluster=Cluster(4), nmax=3, filling=1, workers=0), "workers"),
        (dict(cluster=Cluster(4), nmax=3, filling=1, U=0.0), "U must be positive"),
    ],
)
def test_invalid_requests_are_rejected(arguments, message):
    arguments = dict(dict(J_values=[0.1]), **arguments)
    with pytest.raises(ValueError, match=message):
        run_gap_scan(**arguments)


def test_results_are_ordered_and_reported_as_they_finish():
    reported = []
    results = run_gap_scan(Cluster(4), 3, 1, [0.1, 0.0, 0.05, 0.1], on_result=lambda r: reported.append(r.J))
    assert [result.J for result in results] == [0.1, 0.0, 0.05]  # Repeats dropped, order kept.
    assert reported == [0.1, 0.0, 0.05]


def test_parallel_scan_matches_the_serial_scan():
    options = dict(cluster=Cluster(5), nmax=3, filling=1, J_values=[0.0, 0.05, 0.1])
    assert run_gap_scan(**options, workers=2) == run_gap_scan(**options)


def test_completed_results_are_not_computed_again():
    first = run_gap_scan(Cluster(4), 3, 1, [0.0, 0.1])
    reported = []
    again = run_gap_scan(Cluster(4), 3, 1, [0.0, 0.1], completed={0.0: first[0]},
                         on_result=lambda r: reported.append(r.J))  # fmt: skip
    assert reported == [0.1] and again[0] is first[0] and again == first
    with pytest.raises(ValueError, match="not part of this scan"):
        run_gap_scan(Cluster(4), 3, 1, [0.1], completed={0.0: first[0]})


def test_results_read_back_from_their_record():
    for L in (4, 5):
        (result,) = run_gap_scan(Cluster(L), 3, 1, [0.07])
        assert gap_from_values(as_json(gap_record(result))) == result
        assert isinstance(gap_from_values(as_json(gap_record(result))), GapResult)
    # Records of earlier files hold the dipole gap too; those values are ignored.
    older = dict(as_json(gap_record(result)), dipole_gap=2.0, mu_d_plus=1.0, mu_d_minus=-1.0)
    assert gap_from_values(older) == result


def test_solver_problems_are_reported_in_the_status(monkeypatch):
    from dcgmf import EigensolverError, FinalCheck, GroundStateSolver

    # A residual above the limit marks the result, but keeps its values.
    monkeypatch.setattr(GroundStateSolver, "final_check",
                        lambda self, H, manifold: FinalCheck(None, 1.0, False, True))  # fmt: skip
    (result,) = run_gap_scan(Cluster(4), 3, 1, [0.1])
    assert result.status == "residual_too_large" and result.charge_gap_relaxed is not None

    # A failed eigensolver leaves no values.
    def fail(self, H):
        raise EigensolverError("ARPACK did not converge")

    monkeypatch.setattr(GroundStateSolver, "solve", fail)
    (result,) = run_gap_scan(Cluster(4), 3, 1, [0.1])
    assert result.status == "solver_failure" and result.charge_gap_relaxed is None
