"""Tests for the search over particle-number sectors."""

import dataclasses
import logging

import numpy as np
import pytest

import dcgmf.sectors as sectors_module
from dcgmf import (
    DEFAULT_INITIAL_FIELDS,
    ENERGY_INPUT_BOUNDARY,
    ENERGY_NEW_CHI,
    Basis,
    Cluster,
    ClusterOperators,
    DipoleWindow,
    ScfSettings,
    run_scf,
    run_sector_search,
    run_sector_table,
    sectors_near_filling,
    select_sector,
)


def zero_hopping_energy(Lx, N, U=1.0):
    """Lowest interaction energy of N bosons on Lx sites."""
    q, r = divmod(N, Lx)
    return 0.5 * U * ((Lx - r) * q * (q - 1) + r * (q + 1) * q)


# ---------------------------------------------------------------------------------------
# Selecting a sector
# ---------------------------------------------------------------------------------------
def test_select_sector_minimizes_the_grand_potential():
    omega, N_best, tied = select_sector({2: 1.0, 3: 1.5, 4: 3.0}, 0.8, 1.0)
    assert N_best == 3
    assert omega == pytest.approx(1.5 - 0.8 * 3, abs=1e-14)
    assert tied == (3,)


def test_select_sector_reports_ties():
    omega, N_best, tied = select_sector({2: 1.0, 3: 1.5, 4: 2.0}, 0.5, 1.0)
    assert N_best == 2
    assert omega == pytest.approx(0.0, abs=1e-14)
    assert tied == (2, 3, 4)


@pytest.mark.parametrize("difference,expected", [(5e-11, (2, 3)), (5e-10, (2,))])
def test_tie_tolerance_is_ten_to_the_minus_ten_times_U(difference, expected):
    assert select_sector({2: 0.0, 3: difference}, 0.0, 1.0)[2] == expected


def test_tie_tolerance_scales_with_the_interaction():
    assert select_sector({2: 0.0, 3: 5e-10}, 0.0, 10.0)[2] == (2, 3)


# ---------------------------------------------------------------------------------------
# Zero hopping: exact results
# ---------------------------------------------------------------------------------------
def test_zero_hopping_sector_energies_are_exact():
    search = run_sector_search(Cluster(4), 4, [0.0], [0.5])
    for N in range(17):
        assert search.sectors[(0.0, N)].E_N == pytest.approx(zero_hopping_energy(4, N), abs=1e-12)


@pytest.mark.parametrize("mu,expected", [(-0.5, 0), (0.5, 4), (1.5, 8), (2.5, 12), (3.5, 16)])
def test_zero_hopping_selects_integer_fillings(mu, expected):
    point = run_sector_search(Cluster(4), 4, [0.0], [mu]).points[0]
    assert point.N_best == expected
    assert point.filling == expected / 4
    assert point.Omega == pytest.approx(zero_hopping_energy(4, expected) - mu * expected, abs=1e-12)
    assert not point.tie
    assert point.chi_mean_abs == 0.0


def test_zero_hopping_ties_at_the_boundary_between_fillings():
    point = run_sector_search(Cluster(4), 4, [0.0], [1.0]).points[0]
    assert point.tie
    assert point.tied_N == (4, 5, 6, 7, 8)
    assert point.N_best == 4


# ---------------------------------------------------------------------------------------
# A known result at finite hopping
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("mu,expected", [(0.5, 4), (0.8, 6), (0.95, 7), (1.2, 8), (1.45, 9)])
def test_finite_hopping_selection(mu, expected):
    point = run_sector_search(Cluster(4), 4, [0.1], [mu]).points[0]
    assert point.N_best == expected
    assert point.run_status == "converged"


@pytest.mark.parametrize(
    "mode,inside,outside",
    [
        (ENERGY_NEW_CHI, [1.04, 1.89], [1.03, 1.90]),
        (ENERGY_INPUT_BOUNDARY, [1.02, 1.92], [1.01, 1.93]),
    ],
)
def test_plateau_edges_depend_on_the_energy_definition(mode, inside, outside):
    settings = ScfSettings(energy_mode=mode)
    search = run_sector_search(Cluster(4), 4, [0.02], inside + outside, settings=settings)
    selected = {point.mu: point.N_best for point in search.points}
    assert all(selected[mu] == 8 for mu in inside)
    assert all(selected[mu] != 8 for mu in outside)


# ---------------------------------------------------------------------------------------
# Choosing the best run of a sector
# ---------------------------------------------------------------------------------------
@pytest.fixture
def template():
    return run_scf(ClusterOperators(Basis(Cluster(3), 2, 3)), 0.2, 1.0)


def scripted_runs(monkeypatch, template, script):
    """Make each run return the next (status, energy) of ``script``."""
    remaining = list(script)

    def fake_run(operators, J, U, field_x, field_y, settings):
        status, energy = remaining.pop(0)
        converged = status in ("converged", "alternating")
        return dataclasses.replace(
            template, status=status, converged=converged, E_total=energy, chi_init_x=field_x
        )

    monkeypatch.setattr(sectors_module, "run_scf", fake_run)


def single_sector(**options):
    return run_sector_search(Cluster(3), 2, [0.2], [0.5], N_values=[3], **options)


def test_lowest_converged_run_is_kept(monkeypatch, template):
    scripted_runs(monkeypatch, template, [("converged", 2.0), ("converged", 1.0), ("converged", 3.0)])
    sector = single_sector().sectors[(0.2, 3)]
    assert sector.E_N == 1.0
    assert sector.best.chi_init_x == 0.3
    assert len(sector.runs) == 3


def test_unconverged_runs_are_ignored_even_with_a_lower_energy(monkeypatch, template):
    scripted_runs(monkeypatch, template, [("iteration_limit", -9.0), ("converged", 1.0), ("solver_failure", -8.0)])
    assert single_sector().sectors[(0.2, 3)].E_N == 1.0


def test_alternating_runs_count_as_converged(monkeypatch, template):
    scripted_runs(monkeypatch, template, [("alternating", 0.5), ("converged", 1.0), ("converged", 2.0)])
    search = single_sector()
    assert search.sectors[(0.2, 3)].E_N == 0.5
    assert search.points[0].run_status == "alternating"


def test_sector_without_a_converged_run_fails(monkeypatch, template):
    scripted_runs(monkeypatch, template, [("iteration_limit", 1.0)] * 3)
    search = single_sector()
    sector = search.sectors[(0.2, 3)]
    assert sector.failed
    assert sector.E_N is None
    assert sector.failure_reasons == ("iteration_limit",) * 3

    point = search.points[0]
    assert point.Omega is None and point.N_best is None and point.filling is None
    assert point.tie is False


def test_failed_sector_is_left_out_of_the_selection(monkeypatch, template):
    # N = 2 fails, although its energy would otherwise make it the best sector.
    script = [("iteration_limit", -5.0)] * 3 + [("converged", 1.0)] * 3
    scripted_runs(monkeypatch, template, script)
    search = run_sector_search(Cluster(3), 2, [0.2], [0.5], N_values=[2, 3])
    assert search.sectors[(0.2, 2)].failed
    assert search.points[0].N_best == 3


def test_sector_emptied_by_a_dipole_window_fails():
    window = DipoleWindow(px_min=100, px_max=200)
    search = run_sector_search(Cluster(3), 2, [0.2], [0.5], N_values=[3], window=window)
    assert search.sectors[(0.2, 3)].failure_reasons == ("empty_basis",)
    assert search.points[0].N_best is None


# ---------------------------------------------------------------------------------------
# Values reported for each point
# ---------------------------------------------------------------------------------------
def test_point_describes_the_selected_run():
    search = run_sector_search(Cluster(4), 4, [0.1], [1.2])
    point = search.points[0]
    best = search.sectors[(0.1, point.N_best)].best
    assert point.chi_mean_abs == best.chi_mean_abs
    assert point.degeneracy == best.degeneracy
    assert point.chi_init_x == best.chi_init_x
    assert point.Omega == pytest.approx(best.E_total - 1.2 * point.N_best, abs=1e-12)


def test_degeneracy_of_the_selected_run_is_reported():
    point = run_sector_search(Cluster(4), 3, [0.1], [0.0], N_values=[1], initial_fields=[0.3]).points[0]
    assert point.degeneracy == 2
    assert point.first_degenerate_iteration == 1


def test_default_initial_fields():
    assert DEFAULT_INITIAL_FIELDS == (0.05, 0.3, 1.0)
    search = run_sector_search(Cluster(3), 2, [0.2], [0.5], N_values=[3])
    assert [run.chi_init_x for run in search.sectors[(0.2, 3)].runs] == [0.05, 0.3, 1.0]


def test_initial_fields_can_differ_between_directions():
    search = run_sector_search(
        Cluster(2, 2), 2, [0.2], [0.5], N_values=[4], initial_fields=[(0.4, 0.2)]
    )
    run = search.sectors[(0.2, 4)].runs[0]
    assert (run.chi_init_x, run.chi_init_y) == (0.4, 0.2)


def test_points_are_ordered_by_J_then_mu():
    search = run_sector_search(Cluster(3), 2, [0.1, 0.2], [0.5, 1.5], N_values=[2, 3])
    assert [(p.J, p.mu) for p in search.points] == [(0.1, 0.5), (0.1, 1.5), (0.2, 0.5), (0.2, 1.5)]
    assert [p.mu for p in search.points_at(0.2)] == [0.5, 1.5]


def test_energy_definition_reaches_the_sector_energies():
    def energy(mode):
        search = run_sector_search(
            Cluster(4), 4, [0.005], [0.0], N_values=[5], initial_fields=[0.3],
            settings=ScfSettings(energy_mode=mode),
        )
        assert search.energy_mode == mode
        return search.sectors[(0.005, 5)].E_N

    assert energy(ENERGY_NEW_CHI) == pytest.approx(0.98958780, abs=1e-7)
    assert energy(ENERGY_INPUT_BOUNDARY) == pytest.approx(0.994657, abs=1e-5)


# ---------------------------------------------------------------------------------------
# Requested range of N
# ---------------------------------------------------------------------------------------
def test_sectors_near_filling():
    assert sectors_near_filling(Cluster(4), 4) == tuple(range(4, 13))
    assert sectors_near_filling(Cluster(3, 2), 4, half_width=3) == tuple(range(9, 16))


def test_sectors_near_filling_stays_in_the_allowed_range():
    assert sectors_near_filling(Cluster(2), 4, half_width=9) == tuple(range(0, 9))


@pytest.mark.parametrize("mu,N_best,edge", [(-5.0, 2, True), (0.6, 4, False), (9.0, 6, True)])
def test_edge_of_a_partial_range_is_flagged(mu, N_best, edge):
    point = run_sector_search(Cluster(4), 4, [0.0], [mu], N_values=range(2, 7)).points[0]
    assert point.N_best == N_best
    assert point.at_window_edge is edge


@pytest.mark.parametrize("mu,N_best", [(-5.0, 0), (9.0, 8)])
def test_physical_limits_are_not_flagged(mu, N_best):
    point = run_sector_search(Cluster(2), 4, [0.0], [mu]).points[0]
    assert point.N_best == N_best
    assert not point.at_window_edge


# ---------------------------------------------------------------------------------------
# Run log
# ---------------------------------------------------------------------------------------
def test_log_identifies_J_mu_and_the_iteration(caplog):
    with caplog.at_level(logging.INFO, logger="dcgmf.run"):
        run_sector_search(Cluster(4), 3, [0.1], [0.4], N_values=[1], initial_fields=[0.3])
    assert caplog.messages == [
        "[run] J=0.1 N=1 chi_init=0.3 iteration=1: found 2 degenerate ground states, "
        "using their equal-weight average",
        "[run] J=0.1 N=1 chi_init=0.3 converged at iteration=3: "
        "2 degenerate ground states in 3 of 3 iterations",
        "[sector] J=0.1 mu=0.4 N_best=1 chi_init=0.3: 2 degenerate ground states, "
        "first found at iteration=1; N_best is at the edge of the requested N values",
    ]


def test_log_of_an_ordinary_point(caplog):
    with caplog.at_level(logging.INFO, logger="dcgmf.run"):
        run_sector_search(Cluster(2), 2, [0.0], [0.5], initial_fields=[0.3])
    assert caplog.messages[-1] == "[sector] J=0 mu=0.5 N_best=2 chi_init=0.3: 1 ground state"


def test_log_notes_alternating_runs_and_ties(caplog):
    with caplog.at_level(logging.INFO, logger="dcgmf.run"):
        run_sector_search(Cluster(4), 4, [0.005], [0.0], N_values=[5], initial_fields=[0.3])
        run_sector_search(Cluster(4), 4, [0.0], [1.0], initial_fields=[0.3])
    sector_lines = [m for m in caplog.messages if m.startswith("[sector]")]
    assert "converged as an alternating pair" in sector_lines[0]
    assert "tie with N=5, 6, 7, 8" in sector_lines[1]


def test_log_records_failed_sectors(caplog, monkeypatch, template):
    scripted_runs(monkeypatch, template, [("iteration_limit", 1.0)] * 3)
    with caplog.at_level(logging.INFO, logger="dcgmf.run"):
        single_sector()
    assert "[sector] J=0.2 N=3 failed: iteration_limit, iteration_limit, iteration_limit" in caplog.messages
    assert "[sector] J=0.2 mu=0.5: no sector converged" in caplog.messages


def test_logging_settings_are_restored_after_a_search():
    logger = logging.getLogger("dcgmf.run")
    level, propagate, handlers = logger.level, logger.propagate, list(logger.handlers)
    run_sector_search(Cluster(3), 2, [0.2], [0.5], N_values=[3])
    assert (logger.level, logger.propagate, logger.handlers) == (level, propagate, handlers)


class ListHandler(logging.Handler):
    """Keep every message it receives, with an optional shared list of events."""

    def __init__(self, events=None):
        super().__init__(level=logging.INFO)
        self.events = [] if events is None else events

    def emit(self, record):
        self.events.append(("log", record.getMessage()))


@pytest.fixture
def run_logger_handler():
    """Attach a handler directly to the run logger, as the command line does."""
    logger = logging.getLogger("dcgmf.run")
    handler = ListHandler()
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    yield handler
    logger.removeHandler(handler)
    logger.setLevel(level)


def test_handler_on_the_run_logger_receives_each_message_once(run_logger_handler):
    run_sector_search(Cluster(4), 3, [0.1], [0.4], N_values=[1], initial_fields=[0.3])
    messages = [message for _, message in run_logger_handler.events]
    assert messages == [
        "[run] J=0.1 N=1 chi_init=0.3 iteration=1: found 2 degenerate ground states, "
        "using their equal-weight average",
        "[run] J=0.1 N=1 chi_init=0.3 converged at iteration=3: "
        "2 degenerate ground states in 3 of 3 iterations",
        "[sector] J=0.1 mu=0.4 N_best=1 chi_init=0.3: 2 degenerate ground states, "
        "first found at iteration=1; N_best is at the edge of the requested N values",
    ]


# ---------------------------------------------------------------------------------------
# Sectors reported as they finish
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize("workers", [1, 2])
def test_each_sector_is_reported_once_in_task_order(workers):
    seen = []
    search = run_sector_search(
        Cluster(3), 2, [0.0, 0.2], [0.5], N_values=[3, 2], initial_fields=[0.3],
        workers=workers, on_sector=lambda sector: seen.append((sector.J, sector.N)),
    )
    # Sorted by N, then by J, whatever the number of processes.
    assert seen == [(0.0, 2), (0.2, 2), (0.0, 3), (0.2, 3)]
    assert set(seen) == set(search.sectors)


def test_run_messages_are_logged_before_their_sector_is_reported(run_logger_handler):
    events = run_logger_handler.events
    run_sector_search(
        Cluster(3), 2, [0.0, 0.2], [0.5], N_values=[2, 3], initial_fields=[0.3],
        on_sector=lambda sector: events.append(("sector", sector.J, sector.N)),
    )
    # Between two reported sectors, the log holds exactly the [run] messages of the second.
    previous = 0
    for position, event in enumerate(events):
        if event[0] == "sector":
            J, N = event[1], event[2]
            between = [message for _, message in events[previous:position]]
            assert between and all(f"[run] J={J:g} N={N} " in message for message in between)
            previous = position + 1
    assert all(message.startswith("[sector]") for _, message in events[previous:])


def test_sector_table_matches_the_search():
    options = dict(
        cluster=Cluster(4), nmax=3, J_values=[0.0, 0.1], N_values=[3, 4], initial_fields=[0.3, 1.0]
    )
    table = run_sector_table(**options)
    search = run_sector_search(mu_values=[0.5], **options)
    assert table.keys() == search.sectors.keys()
    for key, sector in table.items():
        assert sector.E_N == search.sectors[key].E_N  # The same computation, so exactly equal.


def test_sector_table_defaults_to_every_N():
    table = run_sector_table(Cluster(2), 2, [0.1], initial_fields=[0.3])
    assert sorted(N for _, N in table) == [0, 1, 2, 3, 4]


@pytest.mark.parametrize("workers", [1, 2])
def test_an_error_in_the_sector_report_stops_the_search(workers):
    def fail(sector):
        raise RuntimeError("disk full")

    with pytest.raises(RuntimeError, match="disk full"):
        run_sector_search(
            Cluster(3), 2, [0.0, 0.1, 0.2], [0.5], N_values=[2, 3], initial_fields=[0.3],
            workers=workers, on_sector=fail,
        )


# ---------------------------------------------------------------------------------------
# Parallel runs
# ---------------------------------------------------------------------------------------
def test_parallel_search_matches_the_serial_search(caplog):
    options = dict(cluster=Cluster(4), nmax=3, J_values=[0.0, 0.1], mu_values=[0.4, 1.3], N_values=[3, 4, 5])
    with caplog.at_level(logging.INFO, logger="dcgmf.run"):
        serial = run_sector_search(workers=1, **options)
        serial_log = list(caplog.messages)
        caplog.clear()
        parallel = run_sector_search(workers=2, **options)
        parallel_log = list(caplog.messages)

    assert parallel_log == serial_log
    assert [p.N_best for p in parallel.points] == [p.N_best for p in serial.points]
    for key, sector in serial.sectors.items():
        assert parallel.sectors[key].E_N == pytest.approx(sector.E_N, abs=1e-8)


def test_parallel_search_starts_the_requested_workers(monkeypatch):
    created = []
    real_pool = sectors_module.ProcessPoolExecutor

    def recording_pool(max_workers, mp_context):
        created.append(max_workers)
        return real_pool(max_workers=max_workers, mp_context=mp_context)

    monkeypatch.setattr(sectors_module, "ProcessPoolExecutor", recording_pool)
    run_sector_search(Cluster(2), 2, [0.1], [0.5], N_values=[2], initial_fields=[0.3], workers=3)
    assert created == [3]


def test_serial_search_starts_no_workers(monkeypatch):
    def forbidden_pool(*args, **kwargs):
        raise AssertionError("a serial search must not start worker processes")

    monkeypatch.setattr(sectors_module, "ProcessPoolExecutor", forbidden_pool)
    run_sector_search(Cluster(2), 2, [0.1], [0.5], N_values=[2], initial_fields=[0.3])


def test_thread_settings_are_restored_after_a_parallel_search(monkeypatch):
    monkeypatch.setenv("OMP_NUM_THREADS", "7")
    monkeypatch.delenv("MKL_NUM_THREADS", raising=False)
    run_sector_search(Cluster(2), 2, [0.1], [0.5], N_values=[2], initial_fields=[0.3], workers=2)
    import os

    assert os.environ["OMP_NUM_THREADS"] == "7"
    assert "MKL_NUM_THREADS" not in os.environ


def test_searches_are_reproducible():
    options = dict(cluster=Cluster(4), nmax=3, J_values=[0.1], mu_values=[0.8], N_values=[4, 5])
    first = run_sector_search(**options)
    second = run_sector_search(**options)
    assert first.points == second.points


# ---------------------------------------------------------------------------------------
# Invalid input
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "options",
    [
        {"J_values": []},
        {"J_values": [0.1, -0.1]},  # J must not be negative.
        {"mu_values": []},
        {"N_values": []},
        {"N_values": [-1]},
        {"N_values": [7]},
        {"initial_fields": []},
        {"initial_fields": [(0.1, 0.2, 0.3)]},
        {"workers": 0},
    ],
)
def test_invalid_requests_are_rejected(options):
    arguments = dict(cluster=Cluster(3), nmax=2, J_values=[0.1], mu_values=[0.5])
    arguments.update(options)
    with pytest.raises(ValueError):
        run_sector_search(**arguments)


def test_negative_J_is_rejected_by_the_sector_table():
    with pytest.raises(ValueError, match="J must not be negative"):
        run_sector_table(Cluster(3), 2, [-0.1], N_values=[3])


# ---------------------------------------------------------------------------------------
# Continuing a search from completed sectors
# ---------------------------------------------------------------------------------------
def test_completed_sectors_are_not_run_again():
    options = dict(cluster=Cluster(3), nmax=2, J_values=[0.0, 0.2], mu_values=[0.5, 1.5],
                   N_values=[2, 3, 4], initial_fields=[0.3, 1.0])  # fmt: skip
    full = run_sector_search(**options)

    # Pretend that a stopped search finished the sectors with N = 2.
    completed = {key: sector for key, sector in full.sectors.items() if key[1] == 2}
    reported = []
    resumed = run_sector_search(**options, completed=completed,
                                on_sector=lambda sector: reported.append((sector.J, sector.N)))  # fmt: skip

    # Only the other sectors were run and reported, and the completed ones are kept as given.
    assert reported == [(0.0, 3), (0.2, 3), (0.0, 4), (0.2, 4)]
    assert all(resumed.sectors[key] is sector for key, sector in completed.items())
    assert resumed.sectors.keys() == full.sectors.keys()
    for key, sector in full.sectors.items():
        assert resumed.sectors[key].E_N == sector.E_N
    assert resumed.points == full.points


def test_completed_sectors_must_belong_to_the_search():
    table = run_sector_table(Cluster(3), 2, [0.1], N_values=[3], initial_fields=[0.3])
    with pytest.raises(ValueError, match="not part of this search"):
        run_sector_table(Cluster(3), 2, [0.2], N_values=[3], completed=table)
