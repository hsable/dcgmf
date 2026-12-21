"""Tests for the command dcgmf: run, check and export."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import dcgmf.cli as cli
import dcgmf.output as output_module
from dcgmf import (
    Basis,
    Cluster,
    DipoleWindow,
    __version__,
    count_configurations,
    read_records,
    run_sector_search,
    run_sector_table,
)
from dcgmf.cli import main

SOURCE = Path(__file__).resolve().parents[1] / "src"

# A phase diagram small enough to run in about a second.
PHASE_DIAGRAM = {
    "mode": "phase_diagram",
    "cluster": {"Lx": 3},
    "nmax": 2,
    "J": [0.0, 0.2],
    "mu": {"start": 0.5, "stop": 1.5, "step": 0.5},
    "N": {"start": 2, "stop": 4},
    "initial_fields": [0.3, 1.0],
    "notes": "test run",
}


def write_config(folder, data=None, name="config.json", **changes):
    """Write a configuration file and return its path."""
    data = dict(PHASE_DIAGRAM if data is None else data)
    data.update(changes)
    path = Path(folder) / name
    path.write_text(json.dumps(data))
    return path


def records_of(path, kind):
    return [record for record in read_records(path) if record["record"] == kind]


@pytest.fixture(autouse=True)
def no_slurm(monkeypatch):
    """Run every test as if outside Slurm, unless the test sets the variable itself."""
    monkeypatch.delenv("SLURM_CPUS_PER_TASK", raising=False)


# ---------------------------------------------------------------------------------------
# dcgmf run
# ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def finished_run(tmp_path_factory):
    """Run the small phase diagram once through the command line."""
    folder = tmp_path_factory.mktemp("run")
    config = write_config(folder)
    status = main(["run", str(config)])
    return status, folder


def test_run_writes_header_records_and_summary(finished_run):
    status, folder = finished_run
    assert status == 0
    records = read_records(folder / "results.jsonl")
    kinds = [record["record"] for record in records]
    assert kinds[0] == "header" and kinds[-1] == "summary"
    assert kinds.count("run") == 2 * 3 * 2  # J values x N values x initial fields
    assert kinds.count("sector") == 2 * 3
    assert kinds.count("point") == 2 * 3  # J values x mu values

    header = records[0]
    assert header["software_version"] == __version__ and header["mode"] == "phase_diagram"
    assert header["inputs"]["mu_values"] == [0.5, 1.0, 1.5]
    assert header["inputs"]["notes"] == "test run"
    assert header["config_as_written"]["J"] == [0.0, 0.2]
    assert header["workers"] == 1


def test_run_lines_come_just_before_their_sector_line(finished_run):
    _, folder = finished_run
    records = read_records(folder / "results.jsonl")
    for position, record in enumerate(records):
        if record["record"] == "sector":
            runs = records[position - 2 : position]
            assert all(run["record"] == "run" for run in runs)
            assert all((run["J"], run["N"]) == (record["J"], record["N"]) for run in runs)


def test_run_results_equal_the_python_api(finished_run):
    _, folder = finished_run
    search = run_sector_search(
        Cluster(3), 2, [0.0, 0.2], [0.5, 1.0, 1.5], N_values=[2, 3, 4], initial_fields=[0.3, 1.0]
    )
    for record in records_of(folder / "results.jsonl", "sector"):
        assert record["E_N"] == search.sectors[(record["J"], record["N"])].E_N
    points = records_of(folder / "results.jsonl", "point")
    assert [(p["J"], p["mu"], p["N_best"], p["Omega"]) for p in points] == [
        (p.J, p.mu, p.N_best, p.Omega) for p in search.points
    ]


def test_run_writes_the_log(finished_run):
    _, folder = finished_run
    log = (folder / "results.log").read_text().splitlines()
    assert any(line.startswith("[run] J=0.2 N=3 chi_init=0.3 converged") for line in log)
    assert sum(line.startswith("[sector] J=") for line in log) == 6


def test_run_prints_progress(tmp_path, capsys):
    main(["run", str(write_config(tmp_path))])
    printed = capsys.readouterr().out
    assert "workers:        1 (default; use --workers to change it)" in printed
    assert "[100%] 6 of 6 sectors done, 0 failed" in printed
    assert "finished in" in printed


def test_run_never_replaces_results_by_accident(tmp_path, capsys):
    config = write_config(tmp_path)
    assert main(["run", str(config)]) == 0
    first = (tmp_path / "results.jsonl").read_text()

    assert main(["run", str(config)]) == 2
    assert "already exists. Use --resume to continue it, --overwrite" in capsys.readouterr().err
    assert (tmp_path / "results.jsonl").read_text() == first

    assert main(["run", str(config), "--overwrite"]) == 0


def test_output_option_gets_its_own_log(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    assert main(["run", str(write_config(tmp_path)), "--output", "other/part.jsonl"]) == 0
    assert (tmp_path / "other" / "part.jsonl").exists()
    assert (tmp_path / "other" / "part.log").exists()
    assert not (tmp_path / "results.jsonl").exists()


def test_fixed_N_mode(tmp_path):
    data = {"mode": "fixed_N", "cluster": {"Lx": 3}, "nmax": 2, "J": [0.2], "N": [3, 4],
            "initial_fields": [0.3]}  # fmt: skip
    assert main(["run", str(write_config(tmp_path, data))]) == 0
    path = tmp_path / "results.jsonl"
    assert records_of(path, "point") == []
    assert records_of(path, "summary")[0]["points"] == 0
    table = run_sector_table(Cluster(3), 2, [0.2], N_values=[3, 4], initial_fields=[0.3])
    for record in records_of(path, "sector"):
        assert record["E_N"] == table[(record["J"], record["N"])].E_N


def test_configuration_errors_are_reported_without_a_traceback(tmp_path, capsys):
    config = write_config(tmp_path, nmax=0)
    assert main(["run", str(config)]) == 2
    error = capsys.readouterr().err
    assert error.startswith("dcgmf: error: ") and "nmax: must be at least 1" in error
    assert "Traceback" not in error
    assert not (tmp_path / "results.jsonl").exists()


# ---------------------------------------------------------------------------------------
# Number of workers
# ---------------------------------------------------------------------------------------
@pytest.fixture
def requested_workers(monkeypatch):
    """Record the number of workers the command asks for, and run with one process."""
    requested = []
    real_search = cli.run_sector_search

    def recording_search(**options):
        requested.append(options["workers"])
        return real_search(**dict(options, workers=1))

    monkeypatch.setattr(cli, "run_sector_search", recording_search)
    return requested


def test_workers_come_from_slurm(tmp_path, monkeypatch, requested_workers):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "32")
    assert main(["run", str(write_config(tmp_path))]) == 0
    assert requested_workers == [32]
    assert read_records(tmp_path / "results.jsonl")[0]["workers"] == 32


def test_workers_option_overrides_slurm(tmp_path, monkeypatch, requested_workers):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "32")
    assert main(["run", str(write_config(tmp_path)), "--workers", "3"]) == 0
    assert requested_workers == [3]


def test_bad_worker_counts_are_rejected(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("SLURM_CPUS_PER_TASK", "many")
    assert main(["run", str(write_config(tmp_path))]) == 2
    assert "SLURM_CPUS_PER_TASK is 'many'" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        main(["run", str(write_config(tmp_path)), "--workers", "0"])


# ---------------------------------------------------------------------------------------
# dcgmf check
# ---------------------------------------------------------------------------------------
def test_check_reports_dimensions_without_running(tmp_path, capsys):
    data = dict(PHASE_DIAGRAM, cluster={"Lx": 3, "Ly": 3}, nmax=4, N=[17, 18])
    assert main(["check", str(write_config(tmp_path, data))]) == 0
    printed = capsys.readouterr().out
    counts = count_configurations(9, 4)
    assert f"    18   {counts[18]:>12,}" in printed
    assert "largest sector: N = 18, 180,325 states" in printed
    assert "results:" in printed and "(new)" in printed
    assert not (tmp_path / "results.jsonl").exists()


def test_check_counts_the_states_inside_a_window(tmp_path, capsys):
    window = {"px_min": -2, "px_max": 2}
    data = dict(PHASE_DIAGRAM, N=[3], window=window)
    assert main(["check", str(write_config(tmp_path, data))]) == 0
    dimension = Basis(Cluster(3), 2, 3, DipoleWindow(px_min=-2, px_max=2)).dimension
    assert dimension == 5
    assert f"     3   {dimension:>12,}" in capsys.readouterr().out


# ---------------------------------------------------------------------------------------
# dcgmf export
# ---------------------------------------------------------------------------------------
def data_rows(path):
    """Return the numeric rows of a table, without comments and blank lines."""
    lines = Path(path).read_text().splitlines()
    return [line.split() for line in lines if line and not line.startswith("#")]


def table_value(text):
    return None if text == "NaN" else float(text)


def test_export_writes_the_tables(finished_run, tmp_path):
    _, folder = finished_run
    assert main(["export", str(folder / "results.jsonl"), "--directory", str(tmp_path)]) == 0

    # The selection is made again from the sector energies. It must agree with the points
    # written by dcgmf run.
    points = records_of(folder / "results.jsonl", "point")
    rows = data_rows(tmp_path / "phase_diagram.dat")
    assert len(rows) == len(points) == 6
    for row, point in zip(rows, points):
        assert float(row[0]) == point["J"] and float(row[1]) == point["mu"]
        assert int(row[2]) == point["N_best"]
        assert float(row[5]) == pytest.approx(point["Omega"], rel=1e-11, abs=1e-12)
        for column, name in [(16, "kappa"), (20, "kappa_plateau"), (21, "mu_minus"), (22, "mu_plus")]:
            assert table_value(row[column - 1]) == pytest.approx(point[name], rel=1e-11)
    # 27 columns, then the mean and variance of the one row's dipole label.
    assert all(len(row) == 29 for row in rows)

    # Column 27: E(N+1) + E(N-1) - 2 E(N) of the selected sector, from the sector energies. It is
    # missing where N_best + 1 or N_best - 1 lies outside the computed N = 2, 3, 4.
    energies = {(s["J"], s["N"]): s["E_N"] for s in records_of(folder / "results.jsonl", "sector")}
    found = 0
    for row, point in zip(rows, points):
        J, N = point["J"], point["N_best"]
        if (J, N + 1) in energies and (J, N - 1) in energies:
            expected = energies[(J, N + 1)] + energies[(J, N - 1)] - 2 * energies[(J, N)]
            assert float(row[26]) == pytest.approx(expected, rel=1e-11, abs=1e-12)
            found += 1
        else:
            assert row[26] == "NaN"
    assert found >= 1

    sectors = data_rows(tmp_path / "sectors.dat")
    assert len(sectors) == 6 and all(len(row) == 9 for row in sectors)

    # One line per site for each point, and per degenerate state when there are several.
    runs = {(run["J"], run["N"]): run for run in records_of(folder / "results.jsonl", "run")}
    expected = 0
    for point in points:
        states = runs[(point["J"], point["N_best"])]["degenerate_states"]
        expected += 3 * (1 + (len(states) if len(states) > 1 else 0))
    profiles = data_rows(tmp_path / "profiles.dat")
    assert len(profiles) == expected and all(len(row) == 10 for row in profiles)

    # One onset line per mu.
    assert len(data_rows(tmp_path / "chi_onset.dat")) == 3

    # Blank lines separate the values of J, and the preamble records the provenance.
    text = (tmp_path / "phase_diagram.dat").read_text()
    assert "\n\n" in text and "# inputs: {" in text and "git_commit" in text
    assert f"format_version {output_module.FORMAT_VERSION}" in text


def test_profile_lines_hold_the_values_of_the_selected_run(finished_run, tmp_path):
    _, folder = finished_run
    assert main(["export", str(folder / "results.jsonl"), "--directory", str(tmp_path)]) == 0
    point = records_of(folder / "results.jsonl", "point")[-1]  # J = 0.2, mu = 1.5
    sector = [s for s in records_of(folder / "results.jsonl", "sector")
              if (s["J"], s["N"]) == (point["J"], point["N_best"])][0]  # fmt: skip
    runs = [r for r in records_of(folder / "results.jsonl", "run")
            if (r["J"], r["N"]) == (point["J"], point["N_best"])]  # fmt: skip
    run = runs[sector["best_run"]]

    lines = [row for row in data_rows(tmp_path / "profiles.dat")
             if float(row[0]) == point["J"] and float(row[1]) == point["mu"] and row[3] == "0"]  # fmt: skip
    assert [int(row[4]) for row in lines] == [0, 1, 2]
    for x, row in enumerate(lines):
        assert float(row[6]) == pytest.approx(run["density"][0][x], rel=1e-11)
        assert float(row[7]) == pytest.approx(run["onsite_var"][0][x], rel=1e-11, abs=1e-15)
        bond = run["chi_x"][0][x] if x < 2 else None
        assert table_value(row[8]) == pytest.approx(bond, rel=1e-11)
        assert row[9] == "NaN"  # One row: no y bonds.


def test_export_at_chemical_potentials_not_in_the_configuration(finished_run, tmp_path, capsys):
    _, folder = finished_run
    path = folder / "results.jsonl"
    arguments = ["export", str(path), "--directory", str(tmp_path), "--mu", "0.7", "1.2"]
    assert main(arguments) == 0
    rows = data_rows(tmp_path / "phase_diagram.dat")
    assert [(float(row[0]), float(row[1])) for row in rows] == [
        (0.0, 0.7), (0.0, 1.2), (0.2, 0.7), (0.2, 1.2)
    ]  # fmt: skip

    # The same selection as a search run with these chemical potentials.
    search = run_sector_search(
        Cluster(3), 2, [0.0, 0.2], [0.7, 1.2], N_values=[2, 3, 4], initial_fields=[0.3, 1.0]
    )
    for row, point in zip(rows, search.points):
        assert int(row[2]) == point.N_best
        assert table_value(row[15]) == pytest.approx(point.kappa, rel=1e-8)
    assert "mu = 0.7: chi_mean_abs" in capsys.readouterr().out


def strip_to_version_1(source, target):
    """Write a copy of a results file without the values added in format version 2."""
    added_run = ("px_row_mean", "px_row_var", "py_column_mean", "py_column_var",
                 "onsite_var", "onsite_var_mean")  # fmt: skip
    added_point = ("mu_minus", "mu_plus", "N_below", "N_above", "kappa", "delta_mu",
                   "N_window_low", "N_window_high", "kappa_plateau")  # fmt: skip
    lines = []
    for record in read_records(source):
        if record["record"] == "header":
            record["format_version"] = 1
        if record["record"] == "run":
            for name in added_run:
                del record[name]
            for state in record["degenerate_states"] or []:
                del state["onsite_var"]
        if record["record"] == "point":
            for name in added_point:
                del record[name]
        lines.append(json.dumps(record))
    target.write_text("\n".join(lines) + "\n")


def test_export_reads_files_of_format_version_1(finished_run, tmp_path):
    _, folder = finished_run
    old = tmp_path / "old.jsonl"
    strip_to_version_1(folder / "results.jsonl", old)
    assert main(["export", str(old)]) == 0
    assert main(["export", str(folder / "results.jsonl"), "--directory", str(tmp_path / "new")]) == 0

    for old_row, new_row in zip(data_rows(tmp_path / "phase_diagram.dat"),
                                data_rows(tmp_path / "new" / "phase_diagram.dat")):  # fmt: skip
        # Values of version 1, and those computed from the sector energies, are the same.
        assert old_row[:14] == new_row[:14] and old_row[15:27] == new_row[15:27]
        # Values that version 1 did not store are missing.
        assert old_row[14] == "NaN" and old_row[27:] == ["NaN", "NaN"]
    assert all(row[7] == "NaN" for row in data_rows(tmp_path / "profiles.dat"))


def test_export_leaves_out_J_values_with_missing_sectors(finished_run, tmp_path, capsys):
    _, folder = finished_run
    # Remove the sector (0.2, 3) and its two run lines.
    kept = []
    for line in (folder / "results.jsonl").read_text().splitlines():
        record = json.loads(line)
        if record["record"] == "run" and (record["J"], record["N"]) == (0.2, 3):
            continue
        if record["record"] == "sector" and (record["J"], record["N"]) == (0.2, 3):
            continue
        kept.append(line)
    partial = tmp_path / "partial.jsonl"
    partial.write_text("\n".join(kept) + "\n")

    assert main(["export", str(partial)]) == 0
    assert "left out of the (J, mu) tables: 0.2" in capsys.readouterr().out
    assert {float(row[0]) for row in data_rows(tmp_path / "phase_diagram.dat")} == {0.0}


def test_export_threshold_of_the_onset(finished_run, tmp_path):
    _, folder = finished_run
    path = str(folder / "results.jsonl")
    assert main(["export", path, "--directory", str(tmp_path), "--chi-threshold", "100"]) == 0
    rows = data_rows(tmp_path / "chi_onset.dat")
    assert all(row[2] == "NaN" for row in rows)  # No J has chi_mean_abs above 100.
    assert "threshold 100" in (tmp_path / "chi_onset.dat").read_text()
    with pytest.raises(SystemExit):
        main(["export", path, "--chi-threshold", "-1"])


def test_export_of_fixed_N_results_needs_chemical_potentials(tmp_path, capsys):
    data = {"mode": "fixed_N", "cluster": {"Lx": 3}, "nmax": 2, "J": [0.2], "N": "all"}
    assert main(["run", str(write_config(tmp_path, data))]) == 0
    path = str(tmp_path / "results.jsonl")
    assert main(["export", path]) == 0
    assert "use --mu" in capsys.readouterr().out
    assert not (tmp_path / "phase_diagram.dat").exists()

    assert main(["export", path, "--mu", "1.0"]) == 0
    assert len(data_rows(tmp_path / "phase_diagram.dat")) == 1


def test_export_refuses_a_sector_without_its_runs(finished_run, tmp_path, capsys):
    _, folder = finished_run
    lines = (folder / "results.jsonl").read_text().splitlines()
    first_run = next(i for i, line in enumerate(lines) if '"record": "run"' in line)
    damaged = tmp_path / "damaged.jsonl"
    damaged.write_text("\n".join(lines[:first_run] + lines[first_run + 1 :]) + "\n")
    assert main(["export", str(damaged)]) == 2
    assert "but 1 run lines come before it" in capsys.readouterr().err


def test_export_combines_files_with_different_J(tmp_path):
    for J, name in [(0.0, "a"), (0.2, "b")]:
        folder = tmp_path / name
        folder.mkdir()
        assert main(["run", str(write_config(folder, J=[J]))]) == 0
    files = [str(tmp_path / name / "results.jsonl") for name in "ab"]
    assert main(["export", *files, "--directory", str(tmp_path)]) == 0
    J_values = sorted({float(row[0]) for row in data_rows(tmp_path / "phase_diagram.dat")})
    assert J_values == [0.0, 0.2]


def test_export_refuses_files_that_do_not_match(tmp_path, capsys):
    for name, changes in [("a", {}), ("b", {"nmax": 3})]:
        folder = tmp_path / name
        folder.mkdir()
        assert main(["run", str(write_config(folder, J=[0.2], **changes))]) == 0
    files = [str(tmp_path / name / "results.jsonl") for name in "ab"]
    assert main(["export", *files]) == 2
    assert "they differ in nmax" in capsys.readouterr().err


def test_export_refuses_overlapping_files(finished_run, capsys):
    _, folder = finished_run
    path = str(folder / "results.jsonl")
    assert main(["export", path, path, "--directory", str(folder / "twice")]) == 2
    assert "appears more than once" in capsys.readouterr().err


def test_export_of_an_unfinished_run(finished_run, tmp_path, capsys):
    _, folder = finished_run
    # Keep the header and the first two sectors: a job stopped by its time limit.
    lines = (folder / "results.jsonl").read_text().splitlines()
    sector_lines = [i for i, line in enumerate(lines) if '"record": "sector"' in line]
    partial = tmp_path / "partial.jsonl"
    partial.write_text("\n".join(lines[: sector_lines[1] + 1]) + "\n")

    assert main(["export", str(partial)]) == 0
    printed = capsys.readouterr().out
    assert "has no summary line" in printed and "phase_diagram.dat was not written" in printed
    assert len(data_rows(tmp_path / "sectors.dat")) == 2
    assert not (tmp_path / "phase_diagram.dat").exists()


def test_failed_values_are_written_as_NaN(tmp_path):
    data = {"mode": "fixed_N", "cluster": {"Lx": 3}, "nmax": 2, "J": [0.2], "N": [3],
            "window": {"px_min": 100, "px_max": 100}}  # fmt: skip
    assert main(["run", str(write_config(tmp_path, data))]) == 0
    assert main(["export", str(tmp_path / "results.jsonl")]) == 0
    row = data_rows(tmp_path / "sectors.dat")[0]
    assert row[:3] == ["0.2", "3", "NaN"] and row[-1] == "0"


# ---------------------------------------------------------------------------------------
# dcgmf run --resume
# ---------------------------------------------------------------------------------------
def content_records(path):
    """Index the run, sector and point lines of a results file, which must not change."""
    table = {}
    for record in read_records(path):
        kind = record["record"]
        if kind == "run":
            table[(kind, record["J"], record["N"], str(record["chi_init_x"]))] = record
        elif kind == "sector":
            table[(kind, record["J"], record["N"])] = record
        elif kind == "point":
            table[(kind, record["J"], record["mu"])] = record
    return table


def stopped_copy(source, target, sectors):
    """Write the start of a results file as a job stopped by its time limit would leave it:
    the first sectors complete, one run line of the next sector, and a line cut off."""
    lines = Path(source).read_text().splitlines()
    sector_lines = [i for i, line in enumerate(lines) if '"record": "sector"' in line]
    end = sector_lines[sectors - 1] + 1
    Path(target).write_text("\n".join(lines[: end + 1]) + "\n" + lines[end + 1][:40])


def test_resume_without_a_file_starts_a_new_run(tmp_path):
    assert main(["run", str(write_config(tmp_path)), "--resume"]) == 0
    records = read_records(tmp_path / "results.jsonl")
    assert records[-1]["record"] == "summary" and records[-1]["resumes"] == 0
    assert "resume" not in [record["record"] for record in records]


def test_resume_of_a_finished_file_does_nothing(finished_run, tmp_path, capsys):
    _, folder = finished_run
    before = (folder / "results.jsonl").read_text()
    assert main(["run", str(folder / "config.json"), "--resume"]) == 0
    assert "already complete" in capsys.readouterr().out
    assert (folder / "results.jsonl").read_text() == before


def test_resume_completes_a_stopped_run_with_the_same_results(finished_run, tmp_path, capsys):
    _, folder = finished_run
    config = write_config(tmp_path)
    stopped_copy(folder / "results.jsonl", tmp_path / "results.jsonl", sectors=2)
    (tmp_path / "results.log").write_text("earlier session\n")

    assert main(["run", str(config), "--resume"]) == 0
    assert "2 of 6 sectors are complete and kept; 2 line(s)" in capsys.readouterr().out

    # The same runs, sectors and points as the run that was not stopped.
    assert content_records(tmp_path / "results.jsonl") == content_records(folder / "results.jsonl")
    records = read_records(tmp_path / "results.jsonl")
    resume = [record for record in records if record["record"] == "resume"]
    assert len(resume) == 1 and resume[0]["kept_sectors"] == 2 and resume[0]["remaining_sectors"] == 4
    assert resume[0]["dropped_lines"] == 2 and records[-1]["resumes"] == 1

    # The log of the earlier session is kept, and the continuation is marked.
    log = (tmp_path / "results.log").read_text()
    assert log.startswith("earlier session\n[resume] ")
    assert "2 of 6 sectors kept, 2 line(s) dropped, 4 sectors to run" in log


def test_resume_refuses_a_file_with_other_inputs(finished_run, tmp_path, capsys):
    _, folder = finished_run
    stopped_copy(folder / "results.jsonl", tmp_path / "results.jsonl", sectors=2)
    before = (tmp_path / "results.jsonl").read_text()
    config = write_config(tmp_path, initial_fields=[0.3], notes="other notes may differ")
    assert main(["run", str(config), "--resume"]) == 2
    assert "different inputs (initial_fields)" in capsys.readouterr().err
    assert (tmp_path / "results.jsonl").read_text() == before


def test_resume_refuses_a_file_of_another_commit(finished_run, tmp_path, monkeypatch, capsys):
    _, folder = finished_run
    stopped_copy(folder / "results.jsonl", tmp_path / "results.jsonl", sectors=2)
    header = json.loads((tmp_path / "results.jsonl").read_text().splitlines()[0])
    if header["git_commit"] is None:
        pytest.skip("the package does not run from a git clone here")
    monkeypatch.setattr(cli, "source_revision", lambda: ("f" * 40, False))
    assert main(["run", str(write_config(tmp_path)), "--resume"]) == 2
    assert "but the code is now at commit ffffffffff" in capsys.readouterr().err


def test_resume_refuses_a_damaged_file_and_overwrite(finished_run, tmp_path, capsys):
    _, folder = finished_run
    lines = (folder / "results.jsonl").read_text().splitlines()
    (tmp_path / "results.jsonl").write_text(lines[0] + "\n{broken\n" + "\n".join(lines[1:]) + "\n")
    config = str(write_config(tmp_path))
    assert main(["run", config, "--resume"]) == 2
    assert "cannot resume" in capsys.readouterr().err
    assert main(["run", config, "--resume", "--overwrite"]) == 2
    assert "cannot be used together" in capsys.readouterr().err


def test_resume_of_an_empty_file_starts_again(tmp_path):
    (tmp_path / "results.jsonl").write_text("")
    assert main(["run", str(write_config(tmp_path)), "--resume"]) == 0
    assert read_records(tmp_path / "results.jsonl")[-1]["record"] == "summary"


# ---------------------------------------------------------------------------------------
# dcgmf run --part I --parts K
# ---------------------------------------------------------------------------------------
FIVE_J = [0.0, 0.05, 0.1, 0.15, 0.2]


def test_parts_take_every_kth_J_and_write_their_own_files(tmp_path):
    config = str(write_config(tmp_path, J=FIVE_J))
    assert main(["run", config, "--part", "0", "--parts", "2"]) == 0
    assert main(["run", config, "--part", "1", "--parts", "2", "--resume"]) == 0

    first = read_records(tmp_path / "results.part0of2.jsonl")
    second = read_records(tmp_path / "results.part1of2.jsonl")
    assert first[0]["inputs"]["J_values"] == [0.0, 0.1, 0.2]
    assert second[0]["inputs"]["J_values"] == [0.05, 0.15]
    assert first[0]["part"] == {"index": 0, "count": 2, "all_J_values": FIVE_J}
    assert first[0]["inputs"]["output"].endswith("results.part0of2.jsonl")
    assert (tmp_path / "results.part0of2.log").exists() and (tmp_path / "results.part1of2.log").exists()
    assert {record["J"] for record in second if record["record"] == "sector"} == {0.05, 0.15}


def test_combined_parts_give_the_tables_of_one_run(tmp_path, capsys):
    config = str(write_config(tmp_path, J=FIVE_J))
    for part in ("0", "1", "2"):
        assert main(["run", config, "--part", part, "--parts", "3"]) == 0
    assert main(["run", config, "--output", str(tmp_path / "whole.jsonl")]) == 0
    parts = [str(tmp_path / f"results.part{i}of3.jsonl") for i in range(3)]
    assert main(["export", *parts, "--directory", str(tmp_path / "parts")]) == 0
    assert main(["export", str(tmp_path / "whole.jsonl"), "--directory", str(tmp_path / "whole")]) == 0
    for table in ("phase_diagram.dat", "profiles.dat", "chi_onset.dat", "sectors.dat"):
        assert data_rows(tmp_path / "parts" / table) == data_rows(tmp_path / "whole" / table)
    text = (tmp_path / "parts" / "phase_diagram.dat").read_text()
    assert "part 2 of 3" in text and "J values of the whole scan: [0.0, 0.05, 0.1, 0.15, 0.2]" in text

    # A missing part is named.
    capsys.readouterr()
    assert main(["export", parts[0], parts[2], "--directory", str(tmp_path / "two")]) == 0
    assert "missing part 1 of 3" in capsys.readouterr().out


def test_parts_of_different_splits_are_not_combined(tmp_path, capsys):
    config = str(write_config(tmp_path, J=FIVE_J))
    assert main(["run", config, "--part", "0", "--parts", "2"]) == 0
    assert main(["run", config, "--part", "1", "--parts", "3"]) == 0
    files = [str(tmp_path / "results.part0of2.jsonl"), str(tmp_path / "results.part1of3.jsonl")]
    assert main(["export", *files]) == 2
    assert "parts of different splits" in capsys.readouterr().err


@pytest.mark.parametrize(
    "options, message",
    [
        (["--part", "1"], "--part and --parts must be given together"),
        (["--parts", "2"], "--part and --parts must be given together"),
        (["--part", "2", "--parts", "2"], "it must be smaller than --parts (2); got 2"),
        (["--part", "7", "--parts", "8"], "part 7 of 8 has no J values: the configuration has only 5"),
    ],
)
def test_part_options_are_checked(tmp_path, capsys, options, message):
    config = str(write_config(tmp_path, J=FIVE_J))
    assert main(["run", config, *options]) == 2
    assert message in capsys.readouterr().err
    assert not list(tmp_path.glob("*.jsonl"))


def test_check_describes_one_part(tmp_path, capsys):
    config = str(write_config(tmp_path, J=FIVE_J))
    assert main(["check", config, "--part", "1", "--parts", "2"]) == 0
    printed = capsys.readouterr().out
    assert "part:           1 of 2 (counted from 0): 2 of 5 J values" in printed
    assert "results.part1of2.jsonl (new)" in printed


def test_part_file_names_are_padded_for_large_splits():
    assert cli._part_path(Path("r.jsonl"), 3, 8) == Path("r.part3of8.jsonl")
    assert cli._part_path(Path("a/r.jsonl"), 3, 16) == Path("a/r.part03of16.jsonl")
    assert cli._part_path(Path("r.log"), 0, 101) == Path("r.part000of101.log")


# ---------------------------------------------------------------------------------------
# "gaps" mode
# ---------------------------------------------------------------------------------------
GAPS = {"mode": "gaps", "cluster": {"Lx": 5}, "nmax": 3, "filling": 1, "J": [0.0, 0.05, 0.1, 0.15]}


def test_gaps_mode_runs_and_exports(tmp_path, capsys):
    config = str(write_config(tmp_path, GAPS))
    assert main(["run", config]) == 0
    records = read_records(tmp_path / "results.jsonl")
    gaps = [record for record in records if record["record"] == "gap"]
    assert [gap["J"] for gap in gaps] == [0.0, 0.05, 0.1, 0.15]
    assert records[-1]["record"] == "summary" and records[-1]["gaps"] == 4
    assert not [record for record in records if record["record"] in ("run", "sector", "point")]
    assert "4 values of J, 0 not ok" in capsys.readouterr().out
    log = (tmp_path / "results.log").read_text()
    assert log.count("[gap] J=") == 4 and "dipole_gap" not in log
    assert not [gap for gap in gaps if "dipole_gap" in gap]

    assert main(["export", str(tmp_path / "results.jsonl"), "--mu", "1.0"]) == 0
    assert '--mu has no effect on results of "gaps" mode' in capsys.readouterr().out
    rows = data_rows(tmp_path / "gaps.dat")
    assert len(rows) == 4 and all(len(row) == 11 for row in rows)
    for row, gap in zip(rows, gaps):
        assert float(row[3]) == pytest.approx(gap["charge_gap"], rel=1e-11)
        assert float(row[6]) == pytest.approx(gap["charge_gap_relaxed"], rel=1e-11)
    assert rows[0][3:6] == ["1", "1", "0"]  # J = 0, filling 1: Delta_c = U, mu_c+ = U, mu_c- = 0.
    assert "dipole_gap" not in (tmp_path / "gaps.dat").read_text()
    assert not (tmp_path / "sectors.dat").exists()


def test_gaps_mode_check_lists_the_sectors(tmp_path, capsys):
    assert main(["check", str(write_config(tmp_path, GAPS))]) == 0
    printed = capsys.readouterr().out
    assert "filling:        1 (N = 5, reference dipole moment P = 0)" in printed
    assert "N+1,P=0" in printed and "all sectors:" in printed
    even = dict(GAPS, cluster={"Lx": 4})
    assert main(["check", str(write_config(tmp_path, even, name="even.json"))]) == 0
    assert "Lx is even, so the charge gap at P = 0 does not exist" in capsys.readouterr().out


def test_gaps_mode_resumes_and_splits(tmp_path):
    config = str(write_config(tmp_path, GAPS))
    assert main(["run", config, "--output", str(tmp_path / "whole.jsonl")]) == 0
    whole = [record for record in read_records(tmp_path / "whole.jsonl") if record["record"] == "gap"]

    # A job stopped after two values of J, while writing the third line.
    lines = (tmp_path / "whole.jsonl").read_text().splitlines()
    (tmp_path / "results.jsonl").write_text("\n".join(lines[:3]) + "\n" + lines[3][:30])
    assert main(["run", config, "--resume"]) == 0
    records = read_records(tmp_path / "results.jsonl")
    assert [record for record in records if record["record"] == "gap"] == whole
    resume = [record for record in records if record["record"] == "resume"]
    assert resume[0]["kept_sectors"] == 2 and resume[0]["dropped_lines"] == 1

    # Two parts, combined by export, give the table of one run.
    for part in ("0", "1"):
        assert main(["run", config, "--part", part, "--parts", "2"]) == 0
    files = [str(tmp_path / f"results.part{i}of2.jsonl") for i in range(2)]
    assert main(["export", *files, "--directory", str(tmp_path / "parts")]) == 0
    assert main(["export", str(tmp_path / "whole.jsonl"), "--directory", str(tmp_path / "one")]) == 0
    assert data_rows(tmp_path / "parts" / "gaps.dat") == data_rows(tmp_path / "one" / "gaps.dat")


# ---------------------------------------------------------------------------------------
# The command as a separate program
# ---------------------------------------------------------------------------------------
def test_python_dash_m_runs_with_worker_processes(tmp_path):
    config = write_config(tmp_path)
    environment = dict(os.environ, PYTHONPATH=str(SOURCE))
    environment.pop("SLURM_CPUS_PER_TASK", None)
    completed = subprocess.run(
        [sys.executable, "-m", "dcgmf", "run", str(config), "--workers", "2"],
        capture_output=True, text=True, env=environment, timeout=300,
    )
    assert completed.returncode == 0, completed.stderr
    assert "workers:        2 (--workers)" in completed.stdout
    records = read_records(tmp_path / "results.jsonl")
    assert records[-1]["record"] == "summary" and records[0]["workers"] == 2

    # The same numbers as a run in one process.
    serial = run_sector_search(
        Cluster(3), 2, [0.0, 0.2], [0.5, 1.0, 1.5], N_values=[2, 3, 4], initial_fields=[0.3, 1.0]
    )
    for record in records_of(tmp_path / "results.jsonl", "sector"):
        assert record["E_N"] == pytest.approx(serial.sectors[(record["J"], record["N"])].E_N, abs=1e-8)


def test_version(capsys):
    with pytest.raises(SystemExit) as caught:
        main(["--version"])
    assert caught.value.code == 0
    assert capsys.readouterr().out.strip() == f"dcgmf {__version__}"
