"""Tests for the JSON Lines results."""

import json
import math
import re
import shutil
from pathlib import Path

import numpy as np
import pytest

import dcgmf.output as output_module
from dcgmf import (
    Basis,
    Cluster,
    ClusterOperators,
    DipoleWindow,
    __version__,
    read_records,
    run_scf,
    run_sector_search,
    run_sector_table,
)
from dcgmf.output import (
    EXTRA_RUN_FIELDS,
    MAIN_RUN_FIELDS,
    JsonlWriter,
    header_record,
    plain,
    point_record,
    resume_record,
    run_from_record,
    run_record,
    scan_for_resume,
    sector_from_records,
    sector_record,
    source_revision,
    summary_record,
)

# The main fields of a run record, in their order.
MAIN_NAMES = """
Lx Ly nmax N J U kappa px_min px_max py_min py_max chi_init_x chi_init_y dimension converged
iterations residual_chi residual_E eigen_residual gap near_degenerate E0 E_const E_total
E_total_per_site density chi_x chi_y chi_x_mean_abs chi_y_mean_abs chi_mean_abs px_mean px_var
py_mean py_var
""".split()


def as_json(record):
    """Write a record as one line and read it back, as a results file does."""
    return json.loads(json.dumps(record, allow_nan=False))


@pytest.fixture(scope="module")
def run_2d():
    """One converged run on a cluster with two rows, so that both bond directions exist."""
    operators = ClusterOperators(Basis(Cluster(3, 2), nmax=2, N=6))
    return run_scf(operators, J=0.3, chi_init_x=0.3)


# ---------------------------------------------------------------------------------------
# Run records
# ---------------------------------------------------------------------------------------
def test_main_names_are_all_present_in_order(run_2d):
    assert list(MAIN_RUN_FIELDS) == MAIN_NAMES
    record = as_json(run_record(run_2d))
    names = list(record)
    assert names[0] == "record" and record["record"] == "run"
    assert names[1 : 1 + len(MAIN_NAMES)] == MAIN_NAMES
    assert names[1 + len(MAIN_NAMES) :] == list(EXTRA_RUN_FIELDS) + ["degenerate_states"]


def test_arrays_have_the_documented_indexing(run_2d):
    record = as_json(run_record(run_2d))
    Lx, Ly = 3, 2
    assert np.array(record["density"]).shape == (Ly, Lx)  # [y][x]
    assert np.array(record["chi_x"]).shape == (Ly, Lx - 1)  # [y][m]
    assert np.array(record["chi_y"]).shape == (Lx, Ly - 1)  # [x][m]
    assert np.allclose(record["density"], run_2d.density)
    assert np.allclose(record["chi_x"], run_2d.chi_x)
    assert np.allclose(record["chi_y"], run_2d.chi_y)


def test_added_values_have_the_indexing_of_the_cluster(run_2d):
    record = as_json(run_record(run_2d))
    Lx, Ly = 3, 2
    assert np.array(record["px_row_mean"]).shape == (Ly,)  # [y]
    assert np.array(record["px_row_var"]).shape == (Ly,)
    assert np.array(record["py_column_mean"]).shape == (Lx,)  # [x]
    assert np.array(record["py_column_var"]).shape == (Lx,)
    assert np.array(record["onsite_var"]).shape == (Ly, Lx)  # [y][x]
    assert np.allclose(record["onsite_var"], run_2d.onsite_var)
    assert record["onsite_var_mean"] == run_2d.onsite_var_mean


def test_values_survive_the_round_trip_exactly(run_2d):
    record = as_json(run_record(run_2d))
    for name in ("E0", "E_const", "E_total", "chi_mean_abs", "eigen_residual", "J", "U"):
        assert record[name] == getattr(run_2d, name)  # JSON keeps all 17 digits.
    assert record["converged"] is True and record["near_degenerate"] is False
    assert record["status"] == "converged"


def test_each_degenerate_state_is_written():
    operators = ClusterOperators(Basis(Cluster(4), nmax=3, N=1))
    run = run_scf(operators, J=0.1, chi_init_x=0.3)
    record = as_json(run_record(run))
    assert record["degeneracy"] == 2
    assert len(record["degenerate_states"]) == 2
    for state in record["degenerate_states"]:
        assert set(state) == {"chi_x", "chi_y", "chi_mean_abs", "density", "onsite_var"}
        assert np.array(state["density"]).shape == (1, 4)
        assert np.array(state["onsite_var"]).shape == (1, 4)


def test_one_row_cluster_has_no_y_values():
    operators = ClusterOperators(Basis(Cluster(3), nmax=2, N=3))
    record = as_json(run_record(run_scf(operators, J=0.2, chi_init_x=0.3)))
    assert record["chi_init_y"] is None
    assert record["chi_y_mean_abs"] is None
    assert record["chi_y"] == [[], [], []]  # [x][m] with no m.


# ---------------------------------------------------------------------------------------
# Sector, point and summary records
# ---------------------------------------------------------------------------------------
def test_sector_record_points_to_the_best_run():
    table = run_sector_table(Cluster(4), 3, [0.1], N_values=[4], initial_fields=[0.05, 0.3, 1.0])
    sector = table[(0.1, 4)]
    record = as_json(sector_record(sector))
    best = sector.runs[record["best_run"]]
    assert best is sector.best
    assert record["E_N"] == best.E_total
    assert record["runs"] == 3 and record["converged_runs"] == 3
    assert record["dimension"] == Basis(Cluster(4), 3, 4).dimension
    assert record["best_status"] == best.status and record["best_iterations"] == best.iterations


def test_sector_record_of_an_empty_sector():
    window = DipoleWindow(px_min=100, px_max=100)
    sector = run_sector_table(Cluster(3), 2, [0.1], N_values=[3], window=window)[(0.1, 3)]
    record = as_json(sector_record(sector))
    assert record["failed"] is True and record["failure_reasons"] == ["empty_basis"]
    assert record["dimension"] == 0 and record["runs"] == 0
    assert record["E_N"] is None and record["best_run"] is None


def test_point_and_summary_records():
    search = run_sector_search(Cluster(3), 2, [0.0, 0.2], [0.5, 1.5], N_values=[2, 3, 4])
    record = as_json(point_record(search.points[0]))
    assert record["record"] == "point"
    for name in ("mu", "Omega", "N_best", "filling", "tie"):
        assert name in record
    assert record["tied_N"] == list(search.points[0].tied_N)
    # The plateau of N_best and the compressibility.
    for name in ("mu_minus", "mu_plus", "N_below", "N_above", "kappa", "delta_mu",
                 "N_window_low", "N_window_high", "kappa_plateau"):  # fmt: skip
        assert record[name] == getattr(search.points[0], name)

    summary = as_json(summary_record(12.34, search.sectors.values(), len(search.points)))
    assert summary["record"] == "summary" and summary["elapsed_seconds"] == 12.3
    assert summary["sectors"] == 6 and summary["points"] == 4 and summary["failed_sectors"] == 0
    assert summary["runs"] == 18


# ---------------------------------------------------------------------------------------
# Header and provenance
# ---------------------------------------------------------------------------------------
def test_header_records_versions_and_inputs():
    header = as_json(header_record("fixed_N", {"Lx": 3, "nmax": 2}, {"nmax": 2}, workers=4))
    assert header["record"] == "header" and header["format"] == "dcgmf-jsonl"
    assert header["software_version"] == __version__
    assert "git_commit" in header and "source_modified" in header
    assert header["inputs"] == {"Lx": 3, "nmax": 2}
    assert header["config_as_written"] == {"nmax": 2}
    assert header["workers"] == 4 and header["mode"] == "fixed_N"


def test_git_commit_of_this_clone():
    repository = Path(output_module.__file__).resolve().parents[2]
    if shutil.which("git") is None or not (repository / ".git").exists():
        pytest.skip("the package does not run from a git clone here")
    commit, modified = source_revision()
    if commit is None:
        pytest.skip("the git repository has no commit yet")
    assert re.fullmatch(r"[0-9a-f]{40}", commit)
    assert modified in (True, False)


def test_no_commit_outside_a_git_clone(monkeypatch, tmp_path):
    (tmp_path / "__init__.py").write_text("")
    monkeypatch.setattr(output_module, "_PACKAGE_DIR", tmp_path)
    assert source_revision() == (None, None)


# ---------------------------------------------------------------------------------------
# Conversion to plain values
# ---------------------------------------------------------------------------------------
def test_plain_converts_numpy_values_and_non_finite_numbers():
    value = {
        "a": np.int64(3),
        "b": np.float64(0.5),
        "c": np.bool_(True),
        "d": np.array([[1.0, np.nan], [np.inf, 2.0]]),
        "e": (1, float("-inf")),
        "f": Path("x/y"),
    }
    converted = plain(value)
    assert converted == {"a": 3, "b": 0.5, "c": True, "d": [[1.0, None], [None, 2.0]], "e": [1, None], "f": "x/y"}
    assert type(converted["a"]) is int and type(converted["c"]) is bool
    json.dumps(converted, allow_nan=False)


def test_plain_rejects_unknown_types():
    with pytest.raises(TypeError, match="set"):
        plain({"a": {1, 2}})


# ---------------------------------------------------------------------------------------
# Writing and reading files
# ---------------------------------------------------------------------------------------
def header():
    return header_record("phase_diagram", {}, None, workers=1)


def test_writer_refuses_to_replace_a_file(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text("old")
    with pytest.raises(FileExistsError):
        JsonlWriter(path)
    with JsonlWriter(path, overwrite=True) as writer:
        writer.write(header())
    assert read_records(path)[0]["record"] == "header"


def test_each_record_is_one_line_saved_at_once(tmp_path):
    path = tmp_path / "results.jsonl"
    with JsonlWriter(path) as writer:
        writer.write(header())
        writer.write({"record": "test", "value": np.float64(math.nan)})
        # The file is complete on disk before the writer is closed.
        lines = path.read_text().splitlines()
        assert len(lines) == 2 and json.loads(lines[1]) == {"record": "test", "value": None}


def test_incomplete_last_line_is_skipped_with_a_warning(tmp_path):
    path = tmp_path / "results.jsonl"
    with JsonlWriter(path) as writer:
        writer.write(header())
        writer.write({"record": "sector", "J": 0.1})
    with open(path, "a") as file:
        file.write('{"record": "sector", "J": 0.')  # A job stopped in the middle of a line.
    with pytest.warns(UserWarning, match="incomplete last line 3"):
        records = read_records(path)
    assert [record["record"] for record in records] == ["header", "sector"]


def test_damaged_line_or_missing_header_is_an_error(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text(json.dumps(header()) + "\n{broken\n" + '{"record": "summary"}\n')
    with pytest.raises(ValueError, match="line 2: not valid JSON"):
        read_records(path)

    path.write_text('{"record": "run"}\n')
    with pytest.raises(ValueError, match="first line is not a header"):
        read_records(path)


# ---------------------------------------------------------------------------------------
# Reading runs and sectors back
# ---------------------------------------------------------------------------------------
@pytest.fixture(scope="module")
def search_2d():
    """A small 2D search whose sectors include degenerate ground states (at J = 0)."""
    return run_sector_search(Cluster(3, 2), 2, [0.0, 0.3], [0.5], N_values=[4, 6],
                             initial_fields=[0.3, 1.0])  # fmt: skip


def test_run_lines_read_back_exactly(search_2d):
    degeneracies = set()
    for sector in search_2d.sectors.values():
        for run in sector.runs:
            record = as_json(run_record(run))
            again = run_from_record(record)
            assert as_json(run_record(again)) == record
            assert again.chi_y.shape == run.chi_y.shape and again.onsite_var.shape == (2, 3)
            degeneracies.add(again.degeneracy)
    assert max(degeneracies) > 1  # Degenerate states were among them.


def test_one_row_run_reads_back_with_empty_y_bonds():
    run = run_scf(ClusterOperators(Basis(Cluster(3), nmax=2, N=3)), J=0.2, chi_init_x=0.3)
    again = run_from_record(as_json(run_record(run)))
    assert again.chi_y.shape == (3, 0) and again.chi_init_y is None
    assert again.E_total == run.E_total and np.array_equal(again.density, run.density)


def test_sector_reads_back_with_its_best_run(search_2d):
    sector = search_2d.sectors[(0.3, 6)]
    runs = [as_json(run_record(run)) for run in sector.runs]
    again = sector_from_records(as_json(sector_record(sector)), runs)
    assert again.best is again.runs[[run is sector.best for run in sector.runs].index(True)]
    assert again.E_N == sector.E_N and again.failure_reasons == sector.failure_reasons
    with pytest.raises(ValueError, match="has 2 runs, but 1 run lines"):
        sector_from_records(as_json(sector_record(sector)), runs[:1])


def test_run_lines_of_format_version_1_read_back():
    run = run_scf(ClusterOperators(Basis(Cluster(3), nmax=2, N=3)), J=0.2, chi_init_x=0.3)
    record = as_json(run_record(run))
    for name in ("px_row_mean", "px_row_var", "py_column_mean", "py_column_var",
                 "onsite_var", "onsite_var_mean"):  # fmt: skip
        del record[name]
    for state in record["degenerate_states"]:
        del state["onsite_var"]
    again = run_from_record(record)
    assert again.onsite_var is None and again.px_row_mean is None
    assert again.degenerate_states[0].onsite_var is None
    assert again.px_var == run.px_var


# ---------------------------------------------------------------------------------------
# Continuing a stopped calculation
# ---------------------------------------------------------------------------------------
def write_lines(path, records, tail=""):
    """Write records as a results file, followed by an unfinished line ``tail``."""
    path.write_text("".join(json.dumps(record) + "\n" for record in records) + tail)


def search_records(search):
    """Return the header, run and sector lines of a search, in the order a run writes them."""
    records = [header()]
    for sector in search.sectors.values():
        records += [as_json(run_record(run)) for run in sector.runs]
        records.append(as_json(sector_record(sector)))
    return records


def test_scan_keeps_complete_sectors_and_drops_the_rest(tmp_path, search_2d):
    records = search_records(search_2d)  # Header, then 4 sectors of 2 runs each.
    kept = records[: 1 + 3 * 2]  # Header and the first two sectors.
    path = tmp_path / "results.jsonl"
    # A run line of the third sector, then a line cut off while it was written.
    write_lines(path, kept + [records[7]], tail='{"record": "run", "J": 0.')
    state = scan_for_resume(path)
    assert not state.finished and state.resumes == 0
    assert state.dropped_lines == 2
    assert state.keep_bytes == sum(len(json.dumps(record)) + 1 for record in kept)
    assert list(state.sectors) == list(search_2d.sectors)[:2]
    for key, sector in state.sectors.items():
        assert sector.E_N == search_2d.sectors[key].E_N


def test_scan_drops_points_of_an_unfinished_selection(tmp_path, search_2d):
    records = search_records(search_2d) + [as_json(point_record(search_2d.points[0]))]
    path = tmp_path / "results.jsonl"
    write_lines(path, records)
    state = scan_for_resume(path)
    assert len(state.sectors) == 4 and state.dropped_lines == 1


def test_scan_of_finished_empty_and_damaged_files(tmp_path, search_2d):
    path = tmp_path / "results.jsonl"
    write_lines(path, search_records(search_2d) + [{"record": "summary"}])
    assert scan_for_resume(path).finished

    path.write_text("")
    assert scan_for_resume(path) is None

    records = search_records(search_2d)
    path.write_text(json.dumps(records[0]) + "\n{broken\n" + json.dumps(records[1]) + "\n")
    with pytest.raises(ValueError, match="line 2: not valid JSON"):
        scan_for_resume(path)


def test_scan_counts_earlier_continuations(tmp_path, search_2d):
    records = search_records(search_2d)
    resume = resume_record(workers=2, kept_sectors=2, dropped_lines=0, remaining_sectors=2)
    path = tmp_path / "results.jsonl"
    write_lines(path, records[:7] + [as_json(resume)] + records[7:])
    state = scan_for_resume(path)
    assert state.resumes == 1 and len(state.sectors) == 4 and state.dropped_lines == 0


def test_writer_continues_after_the_kept_part(tmp_path):
    path = tmp_path / "results.jsonl"
    path.write_text('{"record": "header"}\n{"record": "sector"}\n{"record": "ru')
    with JsonlWriter(path, continue_at=len('{"record": "header"}\n{"record": "sector"}\n')) as writer:
        writer.write({"record": "resume"})
    assert path.read_text().splitlines() == ['{"record": "header"}', '{"record": "sector"}', '{"record": "resume"}']
