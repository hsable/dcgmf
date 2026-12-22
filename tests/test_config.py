"""Tests for the configuration file."""

import json

import numpy as np
import pytest

from dcgmf import (
    DEFAULT_INITIAL_FIELDS,
    Cluster,
    ConfigError,
    DipoleWindow,
    ScfSettings,
    load_config,
    parse_config,
    sectors_near_filling,
)


def phase_diagram(**changes):
    """A small valid phase-diagram configuration, with some keys changed or removed."""
    data = {"mode": "phase_diagram", "cluster": {"Lx": 4}, "nmax": 3, "J": 0.1, "mu": 1.0}
    data.update(changes)
    return {key: value for key, value in data.items() if value is not ...}


def fixed_N(**changes):
    """A small valid fixed-N configuration."""
    data = {"mode": "fixed_N", "cluster": {"Lx": 4}, "nmax": 3, "J": 0.1, "N": 8}
    data.update(changes)
    return {key: value for key, value in data.items() if value is not ...}


def error_of(data, tmp_path):
    """Return the message of the error that parsing ``data`` raises."""
    with pytest.raises(ConfigError) as caught:
        parse_config(data, base=tmp_path)
    return str(caught.value)


# ---------------------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------------------
def test_defaults_are_filled_in(tmp_path):
    config = parse_config(phase_diagram(), base=tmp_path)
    assert config.cluster == Cluster(4, 1)
    assert config.U == 1.0
    assert config.N_values == tuple(range(13))  # "all": 0 to nmax * Lx * Ly.
    assert config.window is None
    assert config.initial_fields == DEFAULT_INITIAL_FIELDS
    assert config.settings == ScfSettings()
    assert config.output == tmp_path.resolve() / "results.jsonl"
    assert config.log == tmp_path.resolve() / "results.log"


def test_inputs_record_every_value_and_can_be_written_as_json(tmp_path):
    config = parse_config(phase_diagram(J={"start": 0, "stop": 0.1, "step": 0.05}), base=tmp_path)
    inputs = json.loads(json.dumps(config.inputs(), allow_nan=False))
    assert inputs["J_values"] == [0.0, 0.05, 0.1]
    assert inputs["mu_values"] == [1.0]
    assert inputs["N_values"] == list(range(13))
    assert inputs["scf"]["energy_mode"] == "input_boundary"
    assert inputs["window"] == {"px_min": None, "px_max": None, "py_min": None, "py_max": None}


# ---------------------------------------------------------------------------------------
# Values of J and mu
# ---------------------------------------------------------------------------------------
def test_range_includes_both_ends_and_is_rounded(tmp_path):
    config = parse_config(
        phase_diagram(
            J={"start": 0.0, "stop": 0.15, "step": 0.00125},
            mu={"start": 1.0, "stop": 2.0, "step": 0.001},
        ),
        base=tmp_path,
    )
    assert len(config.J_values) == 121 and config.J_values[-1] == 0.15
    assert config.J_values[3] == 0.00375  # Not 0.0037500000000000003.
    assert list(config.J_values) == np.round(0.00125 * np.arange(121), 6).tolist()
    assert len(config.mu_values) == 1001 and config.mu_values[-1] == 2.0
    assert config.mu_values[1] == 1.001


def test_range_with_one_value(tmp_path):
    config = parse_config(phase_diagram(J={"start": 0.1, "stop": 0.1, "step": 0.01}), base=tmp_path)
    assert config.J_values == (0.1,)


@pytest.mark.parametrize(
    "spec,message",
    [
        ({"start": 0, "stop": 0.1, "step": 0.03}, "not a whole number of steps"),
        ({"start": 0, "stop": 0.1, "step": 0}, "J.step: must be positive"),
        ({"start": 0.2, "stop": 0.1, "step": 0.01}, "below start"),
        ({"start": 0, "stop": 0.1}, "J.step: this key is required"),
        ({"start": 0, "stop": 1, "step": 1e-7}, "more than the limit"),
        ({"begin": 0, "stop": 0.1, "step": 0.01}, 'unknown key "begin"'),
        ([], "the list is empty"),
        ("0.1", "J: must be a number"),
    ],
)
def test_bad_ranges_are_rejected(spec, message, tmp_path):
    assert message in error_of(phase_diagram(J=spec), tmp_path)


def test_lists_keep_their_order_and_drop_repeats(tmp_path):
    config = parse_config(phase_diagram(J=[0.2, 0.1, 0.2], mu=[1.5]), base=tmp_path)
    assert config.J_values == (0.2, 0.1)
    assert config.mu_values == (1.5,)


# ---------------------------------------------------------------------------------------
# Values of N
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "spec,expected",
    [
        (5, (5,)),
        ([9, 5, 9, 7], (5, 7, 9)),
        ("all", tuple(range(13))),
        ({"start": 4, "stop": 8}, (4, 5, 6, 7, 8)),
        ({"start": 4, "stop": 8, "step": 2}, (4, 6, 8)),
    ],
)
def test_forms_of_N(spec, expected, tmp_path):
    assert parse_config(phase_diagram(N=spec), base=tmp_path).N_values == expected


def test_N_near_filling_matches_the_helper(tmp_path):
    config = parse_config(phase_diagram(N={"near_filling": 2.0, "half_width": 3}), base=tmp_path)
    assert config.N_values == sectors_near_filling(Cluster(4), 3, 2.0, 3)


@pytest.mark.parametrize(
    "spec,message",
    [
        (13, "N: 13 is outside 0 to nmax * Lx * Ly = 12"),
        ([-1, 2], "N: -1 is outside"),
        (4.5, "N: must be an integer"),
        ({"start": 8, "stop": 4}, "below start"),
        ({"near_filling": 2.0}, "N.half_width: this key is required"),
        ("some", 'N: must be an integer, a list, "all"'),
    ],
)
def test_bad_N_values_are_rejected(spec, message, tmp_path):
    assert message in error_of(phase_diagram(N=spec), tmp_path)


# ---------------------------------------------------------------------------------------
# The two modes
# ---------------------------------------------------------------------------------------
def test_phase_diagram_needs_mu(tmp_path):
    assert "mu: this key is required" in error_of(phase_diagram(mu=...), tmp_path)


def test_negative_J_is_rejected(tmp_path):
    # J must not be negative. J = 0 itself is allowed.
    message = error_of(phase_diagram(J=[0.1, -0.05]), tmp_path)
    assert "J: must not be negative, got -0.05" in message
    assert parse_config(phase_diagram(J={"start": 0.0, "stop": 0.1, "step": 0.05}), base=tmp_path)


def test_fixed_N_needs_N_and_has_no_mu(tmp_path):
    config = parse_config(fixed_N(N=[8, 9]), base=tmp_path)
    assert config.mu_values is None and config.N_values == (8, 9)
    assert config.inputs()["mu_values"] is None
    assert "N: this key is required" in error_of(fixed_N(N=...), tmp_path)
    assert 'mu: not used in "fixed_N" mode' in error_of(fixed_N(mu=1.0), tmp_path)


def test_unknown_mode_is_rejected(tmp_path):
    message = error_of(phase_diagram(mode="grid"), tmp_path)
    assert 'mode: must be one of "phase_diagram", "fixed_N", "gaps", got "grid"' in message


# ---------------------------------------------------------------------------------------
# Unknown keys and wrong types
# ---------------------------------------------------------------------------------------
def test_misspelled_key_is_rejected_with_a_suggestion(tmp_path):
    data = phase_diagram()
    data["nmx"] = data.pop("nmax")
    assert 'unknown key "nmx" (did you mean "nmax"?)' in error_of(data, tmp_path)


@pytest.mark.parametrize(
    "changes,message",
    [
        (dict(nmax=4.5), "nmax: must be an integer, got 4.5"),
        (dict(nmax=True), "nmax: must be an integer, got true"),
        (dict(nmax=0), "nmax: must be at least 1"),
        (dict(cluster={"Lx": 1}), "cluster.Lx: must be at least 2"),
        (dict(cluster={"Lx": 3, "Lz": 2}), 'cluster: unknown key "Lz"'),
        (dict(cluster=4), "cluster: must be a JSON object"),
        (dict(U=0), "U: must be positive"),
        (dict(scf={"t_max": "100"}), "scf.t_max: must be an integer"),
        (dict(scf={"energy_mode": "old_chi"}), "scf: energy_mode must be one of"),
        (dict(scf={"alpha": 0}), "scf: alpha must lie in (0, 1]"),
        (dict(scf={"eps_chi": 0}), "scf.eps_chi: must be positive"),
        (dict(scf={"mixing": 0.5}), 'scf: unknown key "mixing"'),
        (dict(notes=3), "notes: must be text"),
    ],
)
def test_wrong_values_are_rejected(changes, message, tmp_path):
    assert message in error_of(phase_diagram(**changes), tmp_path)


def test_loop_settings_are_passed_on(tmp_path):
    scf = {"energy_mode": "input_boundary", "t_max": 500, "eps_E": 1e-10, "seed": 7}
    config = parse_config(phase_diagram(scf=scf), base=tmp_path)
    assert config.settings == ScfSettings(
        energy_mode="input_boundary", t_max=500, eps_E=1e-10, seed=7
    )


# ---------------------------------------------------------------------------------------
# Window and initial fields
# ---------------------------------------------------------------------------------------
@pytest.mark.parametrize(
    "spec,expected",
    [
        (None, None),
        ({"px_min": None, "px_max": None}, None),
        ({"px_min": -2, "px_max": 2}, DipoleWindow(px_min=-2, px_max=2)),
        (
            {"px_min": -2, "px_max": 2, "py_min": 0, "py_max": 1},
            DipoleWindow(px_min=-2, px_max=2, py_min=0, py_max=1),
        ),
    ],
)
def test_window(spec, expected, tmp_path):
    assert parse_config(phase_diagram(window=spec), base=tmp_path).window == expected


def test_window_needs_both_bounds(tmp_path):
    assert "window: px window needs both bounds" in error_of(phase_diagram(window={"px_min": 0}), tmp_path)


def test_initial_fields_can_be_numbers_or_pairs(tmp_path):
    config = parse_config(phase_diagram(initial_fields=[0.3, [0.1, 0.2]]), base=tmp_path)
    assert config.initial_fields == (0.3, (0.1, 0.2))
    assert config.inputs()["initial_fields"] == [0.3, [0.1, 0.2]]


@pytest.mark.parametrize(
    "spec,message",
    [
        ([], "initial_fields: must be a non-empty list"),
        ([0.3, [0.1, 0.2, 0.3]], "initial_fields[1]: a pair must have 2 values"),
        (["a"], "initial_fields[0]: must be a number"),
    ],
)
def test_bad_initial_fields_are_rejected(spec, message, tmp_path):
    assert message in error_of(phase_diagram(initial_fields=spec), tmp_path)


# ---------------------------------------------------------------------------------------
# Files
# ---------------------------------------------------------------------------------------
def test_relative_paths_follow_the_configuration_file(tmp_path):
    folder = tmp_path / "runs" / "a"
    folder.mkdir(parents=True)
    path = folder / "config.json"
    path.write_text(json.dumps(phase_diagram(output="out/data.jsonl")))
    config = load_config(path)
    assert config.output == folder.resolve() / "out" / "data.jsonl"
    assert config.log == folder.resolve() / "out" / "data.log"
    assert config.source == path.resolve()


def test_explicit_log_and_absolute_output(tmp_path):
    config = parse_config(
        phase_diagram(output=str(tmp_path / "x.jsonl"), log="my.log"), base=tmp_path / "base"
    )
    assert config.output == (tmp_path / "x.jsonl").resolve()
    assert config.log == (tmp_path / "base" / "my.log").resolve()


def test_log_and_results_cannot_be_the_same_file(tmp_path):
    assert "same file" in error_of(phase_diagram(output="a.jsonl", log="a.jsonl"), tmp_path)


def test_file_errors_name_the_file_and_the_position(tmp_path):
    path = tmp_path / "config.json"
    path.write_text('{"mode": "phase_diagram",\n "nmax": 3,,\n}')
    with pytest.raises(ConfigError, match=r"config\.json: not valid JSON: .* line 2"):
        load_config(path)

    path.write_text('{"mode": "fixed_N", "nmax": 3, "nmax": 4}')
    with pytest.raises(ConfigError, match='the key "nmax" appears twice'):
        load_config(path)

    path.write_text(json.dumps(phase_diagram(nmax=0)))
    with pytest.raises(ConfigError, match=r"config\.json: nmax: must be at least 1"):
        load_config(path)

    with pytest.raises(ConfigError, match="cannot read the file"):
        load_config(tmp_path / "missing.json")


def test_notes_and_the_file_as_written_are_kept(tmp_path):
    data = phase_diagram(notes=["first line", "second line"])
    config = parse_config(data, base=tmp_path)
    assert config.notes == ["first line", "second line"]
    assert config.as_written == data


# ---------------------------------------------------------------------------------------
# "gaps" mode
# ---------------------------------------------------------------------------------------
def gaps(**changes):
    """A small valid configuration of "gaps" mode."""
    data = {"mode": "gaps", "cluster": {"Lx": 5}, "nmax": 4, "filling": 2, "J": [0.0, 0.1]}
    data.update(changes)
    return {key: value for key, value in data.items() if value is not ...}


def test_gaps_mode(tmp_path):
    config = parse_config(gaps(scf={"seed": 3, "dense_limit": 50}), base=tmp_path)
    assert config.mode == "gaps" and config.filling == 2
    assert config.N_values == (10,) and config.mu_values is None and config.window is None
    assert config.settings.seed == 3 and config.settings.dense_limit == 50
    inputs = config.inputs()
    assert inputs["filling"] == 2 and inputs["mode"] == "gaps"
    json.dumps(inputs)


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"filling": ...}, "filling: this key is required"),
        ({"filling": 0}, "filling: must be at least 1"),
        ({"filling": 4}, "filling: must be at most nmax - 1 = 3"),
        ({"filling": 1.5}, "filling: must be an integer"),
        ({"cluster": {"Lx": 3, "Ly": 2}}, 'cluster.Ly: "gaps" mode handles clusters with one row'),
        ({"mu": 1.0}, 'mu: not used in "gaps" mode'),
        ({"N": 10}, 'N: not used in "gaps" mode'),
        ({"window": {"px_min": 0, "px_max": 0}}, 'window: not used in "gaps" mode'),
        ({"initial_fields": [0.3]}, 'initial_fields: not used in "gaps" mode'),
        ({"scf": {"alpha": 0.5}}, 'scf.alpha: not used in "gaps" mode'),
        ({"J": [-0.1]}, "J: must not be negative"),
    ],
)
def test_gaps_mode_rejects_wrong_values(changes, message, tmp_path):
    assert message in error_of(gaps(**changes), tmp_path)


def test_filling_belongs_to_gaps_mode(tmp_path):
    assert 'filling: used only in "gaps" mode' in error_of(phase_diagram(filling=2), tmp_path)
    assert parse_config(phase_diagram(), base=tmp_path).inputs()["filling"] is None
