"""Tests for the examples: configuration files and Slurm scripts.

The scripts cannot be submitted here, so the tests check what can be checked without Slurm:
the configurations are valid, the scripts are valid bash with the required placeholders, every
dcgmf command in them is accepted by the command line, and one script runs end to end.
"""

import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from dcgmf import load_config, read_records
from dcgmf.cli import build_parser

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"
CONFIGS = sorted(EXAMPLES.glob("*.json"))
SCRIPTS = sorted(EXAMPLES.glob("*.sbatch"))

# Values put in place of the shell variables of the dcgmf command lines.
SHELL_VALUES = {
    '"$CONFIG"': "config.json",
    '"$PART"': "0",
    '"$PARTS"': "8",
    '"$workers"': "1",
    '"benchmark_$pass.jsonl"': "benchmark_serial.jsonl",
}


def test_every_example_is_present():
    assert [path.name for path in CONFIGS] == [
        "benchmark_3x3_N18.json", "cut_9x1.json", "gaps_7x1.json", "phase_diagram_6x1.json"
    ]  # fmt: skip
    assert [path.name for path in SCRIPTS] == [
        "benchmark_3x3.sbatch", "job_array.sbatch", "single_node.sbatch"
    ]  # fmt: skip


@pytest.mark.parametrize("path", CONFIGS, ids=lambda path: path.name)
def test_configurations_are_valid(path):
    config = load_config(path)
    assert config.output.parent == EXAMPLES  # Results go next to the configuration.


def test_gaps_example_has_an_odd_number_of_sites():
    config = load_config(EXAMPLES / "gaps_7x1.json")
    assert config.mode == "gaps" and config.cluster.Lx % 2 == 1 and config.filling == 2


def test_benchmark_is_the_3x3_case():
    config = load_config(EXAMPLES / "benchmark_3x3_N18.json")
    assert (config.cluster.Lx, config.cluster.Ly, config.nmax) == (3, 3, 4)
    assert config.N_values == (18,) and config.window is None


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda path: path.name)
def test_scripts_are_valid_bash_with_placeholders(path):
    if shutil.which("bash") is None:
        pytest.skip("bash is not available")
    subprocess.run(["bash", "-n", str(path)], check=True)
    text = path.read_text()
    # Placeholders for account and partition, which each user fills in.
    assert "#SBATCH --account=<ACCOUNT>" in text
    assert "#SBATCH --partition=<PARTITION>" in text
    assert text.startswith("#!/bin/bash\n")


def dcgmf_commands(path):
    """Return the arguments of every dcgmf command in a script, with sample values."""
    text = path.read_text().replace("\\\n", " ")  # Join continued lines.
    commands = []
    for line in text.splitlines():
        match = re.search(r'"\$DCGMF" (.*?)(?:>|\|\||$)', line)
        if match:
            arguments = match.group(1)
            for variable, value in SHELL_VALUES.items():
                arguments = arguments.replace(variable, value)
            assert "$" not in arguments, f"unknown variable in: {line.strip()}"
            commands.append(shlex.split(arguments))
    return commands


@pytest.mark.parametrize("path", SCRIPTS, ids=lambda path: path.name)
def test_script_commands_are_accepted(path):
    commands = dcgmf_commands(path)
    assert commands
    parser = build_parser()
    for arguments in commands:
        parser.parse_args(arguments)  # Exits, and fails the test, on an unknown option.
    # Every script that runs a calculation can be submitted again after a time limit, apart
    # from the benchmark, which replaces its own files on purpose.
    runs = [arguments for arguments in commands if arguments[0] == "run"]
    if path.name != "benchmark_3x3.sbatch":
        assert runs and all("--resume" in arguments for arguments in runs)


def test_array_range_matches_the_number_of_parts():
    text = (EXAMPLES / "job_array.sbatch").read_text()
    last = int(re.search(r"#SBATCH --array=0-(\d+)", text).group(1))
    parts = int(re.search(r"PARTS=\$\{PARTS:-(\d+)\}", text).group(1))
    assert last + 1 == parts
    assert "--part \"$PART\" --parts \"$PARTS\"" in text


def test_single_node_script_runs_end_to_end(tmp_path):
    """Run the script with bash, as Slurm would, on a configuration that takes a second."""
    dcgmf = Path(sys.prefix) / "bin" / "dcgmf"
    if shutil.which("bash") is None or not dcgmf.exists():
        pytest.skip("needs bash and the dcgmf command installed in this environment")
    shutil.copy(EXAMPLES / "single_node.sbatch", tmp_path)
    config = {"mode": "phase_diagram", "cluster": {"Lx": 3}, "nmax": 2, "J": [0.0, 0.2],
              "mu": [0.5, 1.0], "output": "tiny.jsonl"}  # fmt: skip
    (tmp_path / "tiny.json").write_text(json.dumps(config))
    environment = dict(os.environ, DCGMF_VENV=sys.prefix, SLURM_CPUS_PER_TASK="2")

    for attempt in range(2):  # The second submission finds the finished file.
        completed = subprocess.run(
            ["bash", "single_node.sbatch", "tiny.json"],
            cwd=tmp_path, env=environment, capture_output=True, text=True, timeout=300,
        )  # fmt: skip
        assert completed.returncode == 0, completed.stderr
    assert "already complete" in completed.stdout
    records = read_records(tmp_path / "tiny.jsonl")
    assert records[0]["workers"] == 2 and records[-1]["record"] == "summary"
