"""Tests for the plateau, the compressibility and the onset of the bond field (observables.py).
"""

import numpy as np
import pytest

from dcgmf import (
    DEFAULT_CHI_THRESHOLD,
    Cluster,
    charge_gap,
    chi_onset,
    run_sector_search,
    select_sector,
    staircase,
)


def quadratic_energies(capacity=10):
    """E_N = N^2 / 2, so that N is selected for N - 1/2 < mu < N + 1/2."""
    return {N: 0.5 * N**2 for N in range(capacity + 1)}


# ---------------------------------------------------------------------------------------
# Plateau of the selected sector
# ---------------------------------------------------------------------------------------
def test_plateau_edges_of_evenly_spaced_steps():
    steps = staircase(quadratic_energies(), mu=4.2, N_best=4, n_sites=5, capacity=10)
    assert steps.mu_minus == pytest.approx(3.5) and steps.mu_plus == pytest.approx(4.5)
    assert (steps.N_below, steps.N_above) == (3, 5)
    # One particle per plateau width of 1, per site.
    assert steps.kappa_plateau == pytest.approx(1 / (5 * 1.0))


def test_a_sector_that_is_never_selected_is_skipped():
    # E_2 lies above the line from E_1 to E_3, so N jumps from 1 to 3 at mu = 1.05.
    energies = {0: 0.0, 1: 1.0, 2: 2.5, 3: 3.1, 4: 5.0}
    steps = staircase(energies, mu=1.5, N_best=3, n_sites=2, capacity=4)
    assert steps.mu_minus == pytest.approx(1.05) and steps.N_below == 1
    assert steps.mu_plus == pytest.approx(1.9) and steps.N_above == 4
    # Half of each neighbouring step is counted: (4 - 1) / 2 particles over the plateau.
    assert steps.kappa_plateau == pytest.approx((4 - 1) / (2 * 2 * (1.9 - 1.05)))


def test_charge_gap_from_the_neighbouring_sectors():
    # Evenly spaced steps: E_{N+1} + E_{N-1} - 2 E_N equals the plateau width.
    energies = quadratic_energies()
    steps = staircase(energies, mu=4.2, N_best=4, n_sites=5, capacity=10)
    assert charge_gap(energies, 4) == pytest.approx(1.0)
    assert charge_gap(energies, 4) == pytest.approx(steps.mu_plus - steps.mu_minus)

    # Going from N = 1 to N = 3 at once costs less per particle than to N = 2, so the plateau
    # of N = 1 ends at mu = 1.05 and is narrower than the charge gap.
    energies = {0: 0.0, 1: 1.0, 2: 2.5, 3: 3.1, 4: 5.0}
    steps = staircase(energies, mu=1.02, N_best=1, n_sites=2, capacity=4)
    assert charge_gap(energies, 1) == pytest.approx(2.5 + 0.0 - 2 * 1.0)
    assert steps.mu_plus - steps.mu_minus == pytest.approx(0.05)

    # A neighbour that was not computed, or failed and was left out, leaves no value.
    assert charge_gap(energies, 0) is None and charge_gap(energies, 4) is None
    assert charge_gap({1: 1.0, 3: 3.1}, 2) is None


def test_sectors_with_equal_slopes_take_the_outermost_neighbour():
    # N = 1, 2 and 3 lie on one line of slope 1, so all three tie at mu = 1. Just below
    # mu = 1 the smallest of them, N = 1, is selected.
    energies = {0: 0.0, 1: 0.5, 2: 1.5, 3: 2.5, 4: 4.5}
    steps = staircase(energies, mu=1.5, N_best=3, n_sites=2, capacity=4)
    assert steps.mu_minus == pytest.approx(1.0) and steps.N_below == 1

    # Seen from below, just above mu = 1 the largest of them, N = 3, is selected.
    below = staircase(energies, mu=0.7, N_best=1, n_sites=2, capacity=4)
    assert below.mu_plus == pytest.approx(1.0) and below.N_above == 3

    # The middle sector is selected at mu = 1 only: its plateau has no width.
    middle = staircase(energies, mu=1.0, N_best=2, n_sites=2, capacity=4)
    assert (middle.N_below, middle.N_above) == (1, 3)
    assert middle.kappa_plateau is None and middle.kappa is None


# ---------------------------------------------------------------------------------------
# Compressibility over a window
# ---------------------------------------------------------------------------------------
def test_window_grows_until_N_changes_on_both_sides():
    # mu = 4.2 is 0.7 above the lower step and 0.3 below the upper step, so dmu = 0.7.
    steps = staircase(quadratic_energies(), mu=4.2, N_best=4, n_sites=5, capacity=10)
    assert steps.delta_mu == pytest.approx(0.7)
    # Lower end just below its step: N = 3. Upper end at 4.9, past the step at 4.5: N = 5.
    assert (steps.N_window_low, steps.N_window_high) == (3, 5)
    assert steps.kappa == pytest.approx((5 - 3) / (5 * 2 * 0.7))


def test_window_compared_with_the_plateau_form():
    # With equal steps the window always holds the two steps that bound the plateau. At the
    # middle of the plateau the window is one plateau wide, so kappa is twice kappa_plateau.
    middle = staircase(quadratic_energies(), mu=4.0, N_best=4, n_sites=5, capacity=10)
    assert middle.delta_mu == pytest.approx(0.5)
    assert (middle.N_window_low, middle.N_window_high) == (3, 5)
    assert middle.kappa == pytest.approx(2 * middle.kappa_plateau)

    # At an edge of the plateau the window is two plateaus wide, and the two forms agree.
    edge = staircase(quadratic_energies(), mu=3.5 + 1e-9, N_best=4, n_sites=5, capacity=10)
    assert (edge.N_window_low, edge.N_window_high) == (3, 5)
    assert edge.kappa == pytest.approx(edge.kappa_plateau)


def test_the_far_end_of_the_window_can_pass_several_steps():
    # Steps at mu = 1.0, 1.1, 1.2 and 2.0. At mu = 1.25 the upper edge sets dmu = 0.75, and
    # the lower end at mu = 0.5 lies below all three lower steps.
    energies = {0: 0.0, 1: 1.0, 2: 2.1, 3: 3.3, 4: 5.3}
    steps = staircase(energies, mu=1.25, N_best=3, n_sites=2, capacity=4)
    assert steps.delta_mu == pytest.approx(0.75)
    assert (steps.N_window_low, steps.N_window_high) == (0, 4)
    assert steps.kappa == pytest.approx(4 / (2 * 2 * 0.75))


def test_a_worked_example_on_six_sites():
    # Steps 12 -> 13 at 1.0909, 13 -> 14 at 1.2650 and 14 -> 15 at 1.4861 on a 6-site cluster.
    steps_at = {13: 1.0909, 14: 1.2650, 15: 1.4861, 16: 1.8}
    energies = {12: 0.0}
    for N in range(13, 17):
        energies[N] = energies[N - 1] + steps_at[N]
    energies[11] = -1.0  # A step at mu = 1.0 below.
    result = staircase(energies, mu=1.25, N_best=13, n_sites=6, capacity=24)
    assert result.delta_mu == pytest.approx(0.1591)
    assert (result.N_window_low, result.N_window_high) == (12, 14)
    assert result.kappa == pytest.approx(2 / (6 * 2 * 0.1591))
    assert result.kappa_plateau == pytest.approx(1 / (6 * (1.2650 - 1.0909)))


@pytest.mark.parametrize("seed", range(6))
def test_window_matches_a_direct_search_over_mu(seed):
    """Grow the window in small steps, select the sector at both ends, and compare."""
    rng = np.random.default_rng(seed)
    capacity, n_sites = 12, 4
    # Increasing slopes give convex energies; a few raised sectors are never selected.
    slopes = np.sort(rng.uniform(0.0, 3.0, capacity))
    energies = {0: 0.0}
    for N in range(1, capacity + 1):
        energies[N] = energies[N - 1] + slopes[N - 1]
    for N in rng.choice(range(1, capacity), size=2, replace=False):
        energies[int(N)] += 0.05

    checked = 0
    for mu in rng.uniform(0.3, 2.7, 5):
        _, N_best, _ = select_sector(energies, mu, U=1.0)
        steps = staircase(energies, mu, N_best, n_sites, capacity)
        if steps.kappa is None:
            continue  # N_best is 0 or full, so N cannot change on both sides.

        # Select the sector at both ends of every window at once: the lowest E_N - mu N, the
        # smallest N on an exact tie, as select_sector does.
        step = 1e-5
        deltas = np.arange(step, 4.0, step)
        Ns = np.array(sorted(energies))
        E = np.array([energies[N] for N in Ns])
        low_all = Ns[np.argmin(E - np.outer(mu - deltas, Ns), axis=1)]
        high_all = Ns[np.argmin(E - np.outer(mu + deltas, Ns), axis=1)]
        first = int(np.argmax((low_all < N_best) & (N_best < high_all)))
        delta, low, high = deltas[first], int(low_all[first]), int(high_all[first])
        assert delta == pytest.approx(steps.delta_mu, abs=2 * step)
        assert (low, high) == (steps.N_window_low, steps.N_window_high)
        assert steps.kappa == pytest.approx((high - low) / (n_sites * 2 * delta), rel=1e-3)
        checked += 1
    assert checked >= 3


# ---------------------------------------------------------------------------------------
# Edges of the computed range
# ---------------------------------------------------------------------------------------
def test_values_that_need_missing_sectors_are_left_out():
    # Only N = 3 to 7 of 0 to 10 were computed.
    energies = {N: 0.5 * N**2 for N in range(3, 8)}

    lowest = staircase(energies, mu=3.0, N_best=3, n_sites=5, capacity=10)
    assert lowest.mu_minus is None and lowest.mu_plus == pytest.approx(3.5)
    assert lowest.kappa is None and lowest.kappa_plateau is None

    # The sector below N = 4 is the lowest computed one, which a missing sector could replace.
    second = staircase(energies, mu=4.0, N_best=4, n_sites=5, capacity=10)
    assert second.mu_minus is None and second.kappa is None

    # The same at the top: N = 7 is the highest computed sector, but not a full cluster.
    highest = staircase(energies, mu=7.0, N_best=7, n_sites=5, capacity=10)
    assert highest.mu_plus is None and highest.mu_minus == pytest.approx(6.5)
    next_to_highest = staircase(energies, mu=6.0, N_best=6, n_sites=5, capacity=10)
    assert next_to_highest.mu_plus is None and next_to_highest.N_above is None
    assert next_to_highest.kappa is None and next_to_highest.kappa_plateau is None

    # In the middle everything is known, unless the window reaches the edge.
    middle = staircase(energies, mu=5.0, N_best=5, n_sites=5, capacity=10)
    assert middle.mu_minus == pytest.approx(4.5) and middle.mu_plus == pytest.approx(5.5)
    assert middle.kappa == pytest.approx(0.4) and middle.kappa_plateau == pytest.approx(0.2)

    # Steps at mu = 1.0, 1.1, 2.0 and 3.0 above N = 3. At mu = 1.15 the window reaches
    # mu = 0.3, below the step from 3 to 4, so its lower end is the lowest computed sector.
    dense_below = {3: 0.0, 4: 1.0, 5: 2.1, 6: 4.1, 7: 7.1}
    near_edge = staircase(dense_below, mu=1.15, N_best=5, n_sites=5, capacity=10)
    assert near_edge.delta_mu == pytest.approx(0.85) and near_edge.N_window_low == 3
    assert near_edge.kappa is None
    assert near_edge.kappa_plateau == pytest.approx((6 - 4) / (2 * 5 * 0.9))


def test_empty_and_full_cluster_are_real_limits():
    energies = quadratic_energies(capacity=4)
    empty = staircase(energies, mu=-1.0, N_best=0, n_sites=2, capacity=4)
    assert empty.mu_minus is None and empty.mu_plus == pytest.approx(0.5)
    assert empty.kappa is None

    # N = 0 may be the sector below the plateau, and the end of a window.
    one = staircase(energies, mu=1.4, N_best=1, n_sites=2, capacity=4)
    assert one.N_below == 0 and one.N_window_low == 0
    assert one.kappa == pytest.approx((2 - 0) / (2 * 2 * 0.9))


# ---------------------------------------------------------------------------------------
# The values in a sector search
# ---------------------------------------------------------------------------------------
def test_search_points_carry_the_plateau_and_compressibility():
    search = run_sector_search(Cluster(3), 2, [0.0, 0.2], [0.3, 0.8], initial_fields=[0.3, 1.0])
    for point in search.points:
        energies = {
            N: sector.E_N
            for (J, N), sector in search.sectors.items()
            if J == point.J and not sector.failed
        }
        expected = staircase(energies, point.mu, point.N_best, 3, 6)
        assert point.mu_minus == expected.mu_minus and point.mu_plus == expected.mu_plus
        assert point.kappa == expected.kappa and point.kappa_plateau == expected.kappa_plateau
        assert point.mu_minus <= point.mu <= point.mu_plus


# ---------------------------------------------------------------------------------------
# Onset of the bond field along J
# ---------------------------------------------------------------------------------------
def test_onset_is_bracketed_by_two_values_of_J():
    scan = [(0.08, 0.5, 12), (0.06, 2e-8, 12), (0.07, 1e-7, 12), (0.09, 0.9, 13)]  # Any order.
    onset = chi_onset(1.25, scan)
    assert onset.threshold == DEFAULT_CHI_THRESHOLD
    assert (onset.J_below, onset.J_above) == (0.07, 0.08)
    assert (onset.chi_below, onset.chi_above) == (1e-7, 0.5)
    assert (onset.N_below, onset.N_above) == (12, 12)


def test_onset_skips_missing_values_and_reports_the_ends():
    # A J without a converged sector does not end the d-Mott region.
    onset = chi_onset(1.0, [(0.1, 0.0, 4), (0.2, None, None), (0.3, 0.4, 5)])
    assert (onset.J_below, onset.J_above) == (0.1, 0.3)

    at_start = chi_onset(1.0, [(0.1, 0.2, 4), (0.2, 0.4, 4)])
    assert at_start.J_below is None and at_start.J_above == 0.1

    never = chi_onset(1.0, [(0.1, 0.0, 4), (0.2, 1e-9, 4)])
    assert never.J_below == 0.2 and never.J_above is None

    assert chi_onset(1.0, []).J_below is None


def test_onset_threshold_is_adjustable():
    scan = [(0.1, 1e-5, 4), (0.2, 1e-3, 4)]
    assert chi_onset(1.0, scan).J_above == 0.1
    assert chi_onset(1.0, scan, threshold=1e-4).J_above == 0.2
    # A value equal to the threshold is not above it.
    assert chi_onset(1.0, scan, threshold=1e-5).J_below == 0.1
    with pytest.raises(ValueError, match="must not be negative"):
        chi_onset(1.0, scan, threshold=-1.0)
