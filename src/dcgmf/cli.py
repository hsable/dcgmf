"""The command ``dcgmf``.

Usage::

    dcgmf run CONFIG [--workers N] [--output FILE] [--log FILE] [--overwrite | --resume]
                     [--part I --parts K]
    dcgmf check CONFIG [--workers N] [--output FILE] [--log FILE] [--part I --parts K]
    dcgmf export RESULTS [RESULTS ...] [--directory DIR] [--mu MU [MU ...]] [--chi-threshold X]
    dcgmf --version

``run`` performs the calculation that a configuration file describes (see ``config.py``). It
writes a JSON Lines results file (see ``output.py``) and a run log, and prints its progress.
``check`` reads the configuration and reports the size of the calculation without running it.
``export`` turns results files into tables for gnuplot (see ``export.py``). Every sector of a
``J`` is stored, so ``--mu`` can select the sectors at chemical potentials that the
configuration did not list, without a new run.

Number of worker processes: ``--workers`` if given, otherwise the Slurm variable
``SLURM_CPUS_PER_TASK`` if it is set, otherwise 1.

Long calculations on a cluster:

* ``--resume`` continues a run stopped by a time limit. The complete sectors in its results
  file are kept and the others are run. Without a results file, a new run starts, so the same
  command serves for the first submission and every resubmission. A file made with other
  inputs, or by another git commit, is refused.
* ``--part I --parts K`` runs part ``I`` (counted from 0) of a scan split into ``K`` parts,
  for example as a Slurm job array with ``--part $SLURM_ARRAY_TASK_ID``. Part ``I`` takes the
  J values at positions ``I, I + K, I + 2K, ...`` with every N, and writes its own files,
  such as ``results.part3of8.jsonl``. ``dcgmf export`` combines the parts and names any that
  are missing.

Exit status: 0 on success, 2 for a problem with the command or the configuration. Other
errors show Python's error report, so that their cause can be found.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import logging
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

from ._version import __version__
from .basis import Basis, DipoleWindow, count_configurations
from .config import (
    MODE_GAPS,
    MODE_PHASE_DIAGRAM,
    ConfigError,
    RunConfig,
    default_log,
    load_config,
)
from .export import (
    chi_onsets,
    complete_J_values,
    load_results,
    missing_parts,
    select_points,
    write_gap_table,
    write_onset_table,
    write_point_table,
    write_profile_table,
    write_sector_table,
)
from .gaps import SECTORS as _GAP_SECTORS
from .gaps import STATUS_OK as GAP_STATUS_OK
from .gaps import GapResult, run_gap_scan
from .observables import DEFAULT_CHI_THRESHOLD, ChiOnset
from .output import (
    JsonlWriter,
    ResumeState,
    gap_record,
    header_record,
    plain,
    point_record,
    resume_record,
    run_record,
    scan_for_resume,
    sector_record,
    source_revision,
    summary_record,
)
from .sectors import SectorResult, run_sector_search, run_sector_table

# Rough memory of one worker: a fixed part plus a part per basis state of its largest sector.
# Measured peaks with nmax = 4 were 0.43 to 0.50 GB for the 3x3 cluster at N = 18 (180,325
# states) and 0.32 GB for the 9x1 cluster near N = 18 (about 175,000 states), which is
# 1.8 to 2.5 kB per state above the fixed part. 3 kB leaves a margin.
_MEMORY_FIXED_GB = 0.1
_MEMORY_PER_STATE_GB = 3e-6

# With a dipole window, ``check`` enumerates each basis to count it, up to this many states.
_ENUMERATION_LIMIT = 2_000_000


class UsageError(Exception):
    """A problem with the command line, reported without Python's error report."""


# ---------------------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------------------
def say(text: str = "") -> None:
    """Print one line at once. Slurm otherwise holds printed text back until the job ends."""
    print(text, flush=True)


def resolve_workers(requested: Optional[int]) -> Tuple[int, str]:
    """Return the number of worker processes and where that number came from."""
    if requested is not None:
        return requested, "--workers"
    text = os.environ.get("SLURM_CPUS_PER_TASK")
    if text:
        try:
            value = int(text)
        except ValueError:
            raise UsageError(f"SLURM_CPUS_PER_TASK is {text!r}, which is not a whole number") from None
        if value < 1:
            raise UsageError(f"SLURM_CPUS_PER_TASK is {value}, but at least 1 worker is needed")
        return value, "SLURM_CPUS_PER_TASK"
    return 1, "default; use --workers to change it"


def _positive_integer(text: str) -> int:
    """Read a command-line value that must be a whole number of at least 1."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def _non_negative_integer(text: str) -> int:
    """Read a command-line value that must be a whole number of at least 0."""
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number") from None
    if value < 0:
        raise argparse.ArgumentTypeError(f"must be at least 0, got {value}")
    return value


def _non_negative_number(text: str) -> float:
    """Read a command-line value that must be a number of at least 0."""
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a number") from None
    if not value >= 0:  # Also rejects NaN.
        raise argparse.ArgumentTypeError(f"must be at least 0, got {text}")
    return value


def _value_range(values) -> str:
    """Describe a list of values in a few words."""
    if len(values) == 1:
        return f"1 value: {values[0]:g}"
    return f"{len(values)} values from {min(values):g} to {max(values):g}"


def _describe(config: RunConfig) -> List[str]:
    """Return the lines that describe a configuration, shared by ``run`` and ``check``."""
    cluster = config.cluster
    if config.mode == MODE_GAPS:
        N = config.N_values[0]
        lines = [
            f"mode:           {config.mode}",
            f"cluster:        {cluster.Lx}x{cluster.Ly} ({cluster.n_sites} sites), "
            f"nmax {config.nmax}, U {config.U:g}",
            f"J:              {_value_range(config.J_values)}",
            f"filling:        {config.filling} (N = {N}, reference dipole moment P = 0)",
            f"work:           {len(config.J_values)} values of J, {len(_GAP_SECTORS)} ground-state "
            "calculations each, fields switched off",
        ]
        if cluster.Lx % 2 == 0:
            lines.append(
                "note:           Lx is even, so the charge gap at P = 0 does not exist; "
                "the charge gap with P relaxed is given"
            )
        return lines
    fields = ", ".join(
        f"[{field[0]:g}, {field[1]:g}]" if isinstance(field, tuple) else f"{field:g}"
        for field in config.initial_fields
    )
    lines = [
        f"mode:           {config.mode}",
        f"cluster:        {cluster.Lx}x{cluster.Ly} ({cluster.n_sites} sites), "
        f"nmax {config.nmax}, U {config.U:g}",
        f"J:              {_value_range(config.J_values)}",
    ]
    if config.mu_values is not None:
        lines.append(f"mu:             {_value_range(config.mu_values)}")
    lines += [
        f"N:              {_value_range(config.N_values)}",
        f"window:         {config.window if config.window else 'none'}",
        f"initial fields: {fields}",
        f"energy_mode:    {config.settings.energy_mode}",
        f"work:           {len(config.J_values) * len(config.N_values)} sectors, "
        f"{len(config.J_values) * len(config.N_values) * len(config.initial_fields)} "
        "self-consistent runs",
    ]
    return lines


# ---------------------------------------------------------------------------------------
# dcgmf run
# ---------------------------------------------------------------------------------------
class _RunLog:
    """Send the run log to a file while a calculation runs, then restore the logger.

    With ``append``, a continued calculation adds to the log of its earlier sessions.
    """

    def __init__(self, path: Path, append: bool = False) -> None:
        self.path = path
        self.mode = "a" if append else "w"
        self.logger = logging.getLogger("dcgmf.run")

    def __enter__(self) -> "_RunLog":
        self.saved = (self.logger.level, self.logger.propagate)
        # A file handler saves each message at once, so the log can be followed with tail -f.
        self.handler = logging.FileHandler(self.path, mode=self.mode, encoding="utf-8")
        self.handler.setFormatter(logging.Formatter("%(message)s"))
        self.logger.addHandler(self.handler)
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False  # Keep the detailed log out of the printed output.
        return self

    def __exit__(self, *exception) -> None:
        self.logger.removeHandler(self.handler)
        self.handler.close()
        self.logger.setLevel(self.saved[0])
        self.logger.propagate = self.saved[1]


class _Progress:
    """Print one line each time another percent of the work has finished.

    The work is counted in ``unit``: sectors, or values of J in "gaps" mode.
    """

    def __init__(self, total: int, start: float, unit: str = "sectors") -> None:
        self.total, self.start, self.unit = total, start, unit
        self.done = self.failed = 0
        self.last_percent = -1

    def update(self, failed: bool) -> None:
        self.done += 1
        self.failed += failed
        percent = 100 * self.done // self.total
        # At most 101 lines, however much work there is.
        if percent > self.last_percent:
            self.last_percent = percent
            elapsed = time.monotonic() - self.start
            say(
                f"[{percent:3d}%] {self.done} of {self.total} {self.unit} done, "
                f"{self.failed} failed, {elapsed:.1f} s"
            )


def _part_path(path: Path, index: int, count: int) -> Path:
    """Return the file name of one part: ``results.jsonl`` becomes ``results.part3of8.jsonl``.

    The index is padded with zeros to the width of the largest index, so that the parts of a
    large split are listed in order.
    """
    width = len(str(count - 1))
    return path.with_name(f"{path.stem}.part{index:0{width}d}of{count}{path.suffix}")


def _select_part(config: RunConfig, arguments: argparse.Namespace) -> Tuple[RunConfig, Optional[dict]]:
    """Keep the values of J of one part of a split scan, if a part was requested.

    Part ``i`` of ``k`` takes the J values at positions ``i, i + k, i + 2k, ...``. Interleaving
    gives every part a similar mix of fast and slow values of J. Every N stays in every part,
    because the selection of N at one J needs all N at that J.
    """
    index, count = arguments.part, arguments.parts
    if index is None and count is None:
        return config, None
    if index is None or count is None:
        raise UsageError("--part and --parts must be given together")
    if index >= count:
        raise UsageError(f"--part counts from 0, so it must be smaller than --parts ({count}); got {index}")
    J_values = config.J_values[index::count]
    if not J_values:
        raise UsageError(
            f"part {index} of {count} has no J values: the configuration has only "
            f"{len(config.J_values)}"
        )
    part = {"index": index, "count": count, "all_J_values": list(config.J_values)}
    return dataclasses.replace(config, J_values=tuple(J_values)), part


def _files(config: RunConfig, arguments: argparse.Namespace, part: Optional[dict]) -> Tuple[Path, Path]:
    """Return the results file and the run log of this calculation."""
    output = Path(arguments.output).resolve() if arguments.output else config.output
    if arguments.log:
        log = Path(arguments.log).resolve()
    elif arguments.output:
        log = default_log(output)  # A new results file gets its own log.
    else:
        log = config.log
    # The parts of a split scan each get their own files.
    if part is not None:
        output = _part_path(output, part["index"], part["count"])
        log = _part_path(log, part["index"], part["count"])
    if log == output:
        raise UsageError(f"the run log and the results would be the same file, {output}")
    return output, log


def _inputs(config: RunConfig, output: Path, log: Path) -> dict:
    """Return the inputs for the header, with the files actually used."""
    inputs = config.inputs()
    inputs["output"], inputs["log"] = str(output), str(log)
    return inputs


# Inputs that may change between the sessions of one calculation: where its files are, and
# the free-text notes. Everything else must stay the same for a calculation to be continued.
_RESUME_MAY_DIFFER = ("config_file", "output", "log", "notes")


def _check_resume(state: ResumeState, mode: str, inputs: dict, part: Optional[dict], output: Path) -> None:
    """Refuse to continue a results file that was made by another calculation or code."""
    header = state.header

    # Step 1: the same calculation. The inputs are compared as they are stored in the file.
    def stored(value):
        return json.loads(json.dumps(plain(value)))

    old = {key: value for key, value in header["inputs"].items() if key not in _RESUME_MAY_DIFFER}
    new = {key: value for key, value in stored(inputs).items() if key not in _RESUME_MAY_DIFFER}
    differing = sorted(key for key in set(old) | set(new) if old.get(key) != new.get(key))
    if header.get("mode") != mode:
        differing.insert(0, "mode")
    if header.get("part") != stored(part):
        differing.append("part")
    if differing:
        raise UsageError(
            f"cannot resume {output}: it was made with different inputs ({', '.join(differing)}). "
            "Use --output for a new file, or --overwrite to replace it."
        )

    # Step 2: the same code, so that one file holds the results of one code version.
    commit, modified = source_revision()
    old_commit = header.get("git_commit")
    if old_commit is not None and commit is not None and old_commit != commit:
        raise UsageError(
            f"cannot resume {output}: it was made by commit {old_commit[:10]}, but the code is "
            f"now at commit {commit[:10]}. Check out that commit to continue, or start a new file."
        )
    if header.get("software_version") != __version__:
        raise UsageError(
            f"cannot resume {output}: it was made by dcgmf {header.get('software_version')}, "
            f"but this is dcgmf {__version__}"
        )
    if old_commit is None or commit is None or modified or header.get("source_modified"):
        say("warning: the code has changes that are not committed, or is not in a git clone, so "
            "it cannot be confirmed that the code is the same as in the earlier session")


def _command_run(arguments: argparse.Namespace) -> int:
    # Step 1: read the configuration and settle the part, the files and the number of workers.
    config = load_config(arguments.config)
    config, part = _select_part(config, arguments)
    output, log = _files(config, arguments, part)
    workers, workers_source = resolve_workers(arguments.workers)
    inputs = _inputs(config, output, log)

    # Step 2: never replace earlier results by accident; continue a stopped run if asked.
    if arguments.resume and arguments.overwrite:
        raise UsageError("--resume and --overwrite cannot be used together")
    state: Optional[ResumeState] = None
    replace = arguments.overwrite
    if output.exists():
        if not arguments.resume and not arguments.overwrite:
            raise UsageError(
                f"{output} already exists. Use --resume to continue it, --overwrite to replace "
                "it, or --output to choose another file."
            )
        if arguments.resume:
            try:
                state = scan_for_resume(output)
            except ValueError as error:
                raise UsageError(f"cannot resume: {error}") from None
            if state is None:
                replace = True  # An empty file, left by a job stopped before its first line.
            elif state.finished:
                say(f"{output} is already complete (it ends with a summary line); nothing to do")
                return 0
            else:
                _check_resume(state, config.mode, inputs, part, output)
    resuming = state is not None
    output.parent.mkdir(parents=True, exist_ok=True)
    log.parent.mkdir(parents=True, exist_ok=True)

    # Step 3: say what will be done.
    commit, modified = source_revision()
    revision = "not in a git clone" if commit is None else f"commit {commit[:10]}"
    if modified:
        revision += ", with changes not yet committed"
    say(f"dcgmf {__version__} ({revision})")
    say(f"config:         {config.source}")
    if part is not None:
        say(f"part:           {part['index']} of {part['count']} (counted from 0): "
            f"{len(config.J_values)} of {len(part['all_J_values'])} J values")
    for line in _describe(config):
        say(line)
    say(f"workers:        {workers} ({workers_source})")
    say(f"results:        {output}")
    say(f"log:            {log}")
    # The unit of work: a (J, N) sector, or in "gaps" mode a value of J.
    gaps_mode = config.mode == MODE_GAPS
    unit = "J values" if gaps_mode else "sectors"
    total = len(config.J_values) if gaps_mode else len(config.J_values) * len(config.N_values)
    kept = (len(state.gaps) if gaps_mode else len(state.sectors)) if resuming else 0
    if resuming:
        say(f"resume:         {kept} of {total} {unit} are complete and kept; "
            f"{state.dropped_lines} line(s) after the last complete one dropped")

    # Step 4: run, writing each result as soon as it finishes. A continued file is first cut
    # after its last complete result, and the log is continued rather than replaced.
    start = time.monotonic()
    progress = _Progress(total - kept, start, unit)
    continue_at = state.keep_bytes if resuming else None
    resumes = state.resumes + 1 if resuming else 0
    with _RunLog(log, append=resuming), JsonlWriter(output, replace, continue_at) as writer:
        if resuming:
            writer.write(resume_record(workers, kept, state.dropped_lines, total - kept))
            logging.getLogger("dcgmf.run").info(
                "[resume] %s: %d of %d %s kept, %d line(s) dropped, %d %s to run",
                time.strftime("%Y-%m-%d %H:%M:%S"), kept, total, unit, state.dropped_lines,
                total - kept, unit,
            )
        else:
            writer.write(header_record(config.mode, inputs, config.as_written, workers, part))

        if gaps_mode:
            # The charge gaps at each J: one line per J, saved at once.
            def on_result(result: GapResult) -> None:
                writer.write(gap_record(result))
                progress.update(result.status != GAP_STATUS_OK)

            gap_results = run_gap_scan(
                config.cluster, config.nmax, config.filling, config.J_values, config.U,
                config.settings, workers, on_result,
                completed=state.gaps if resuming else None,
            )  # fmt: skip
            elapsed = time.monotonic() - start
            writer.write(summary_record(elapsed, (), 0, resumes, gaps=len(gap_results)))
            return _report_gaps(gap_results, elapsed, log)

        def on_sector(sector: SectorResult) -> None:
            for run in sector.runs:
                writer.write(run_record(run), flush=False)
            writer.write(sector_record(sector))  # Saves the sector and its runs together.
            progress.update(sector.failed)

        common = dict(
            cluster=config.cluster,
            nmax=config.nmax,
            J_values=config.J_values,
            N_values=config.N_values,
            U=config.U,
            window=config.window,
            initial_fields=config.initial_fields,
            settings=config.settings,
            workers=workers,
            on_sector=on_sector,
            completed=state.sectors if resuming else None,
        )
        if config.mode == MODE_PHASE_DIAGRAM:
            search = run_sector_search(mu_values=config.mu_values, **common)
            # Step 5: the selected sector at each (J, mu), once all sectors are known.
            for point in search.points:
                writer.write(point_record(point), flush=False)
            sectors, points = search.sectors, len(search.points)
        else:
            sectors, points = run_sector_table(**common), 0

        # Step 6: the summary line marks the file as complete.
        elapsed = time.monotonic() - start
        writer.write(summary_record(elapsed, sectors.values(), points, resumes))

    # Step 7: report.
    failed = sum(sector.failed for sector in sectors.values())
    say(f"finished in {elapsed:.1f} s: {len(sectors)} sectors, {failed} failed, {points} (J, mu) points")
    if failed:
        say(f"the failed sectors are listed in {log}")
    return 0


def _report_gaps(results, elapsed: float, log: Path) -> int:
    """Print the closing lines of a "gaps" run."""
    failed = [result.J for result in results if result.status != GAP_STATUS_OK]
    say(f"finished in {elapsed:.1f} s: {len(results)} values of J, {len(failed)} not ok")
    if failed:
        say(f"the values of J that are not ok are listed in {log}")
    return 0


# ---------------------------------------------------------------------------------------
# dcgmf check
# ---------------------------------------------------------------------------------------
def _command_check(arguments: argparse.Namespace) -> int:
    config = load_config(arguments.config)
    config, part = _select_part(config, arguments)
    output, log = _files(config, arguments, part)
    workers, workers_source = resolve_workers(arguments.workers)
    say(f"config:         {config.source} (valid)")
    if part is not None:
        say(f"part:           {part['index']} of {part['count']} (counted from 0): "
            f"{len(config.J_values)} of {len(part['all_J_values'])} J values")
    for line in _describe(config):
        say(line)
    if config.mode == MODE_GAPS:
        return _check_gaps(config, workers, workers_source, output, log)

    # Step 1: basis dimension of each N. Without a window it is counted without building the
    # basis. With a window, each basis is built and counted, if that is affordable.
    counts = count_configurations(config.cluster.n_sites, config.nmax)
    say("")
    say("     N   basis states")
    dimensions = []
    for N in config.N_values:
        dimension, note = counts[N], ""
        if config.window is not None:
            if counts[N] <= _ENUMERATION_LIMIT:
                dimension = Basis(config.cluster, config.nmax, N, config.window).dimension
            else:
                note = "  (at most; too large to count the window here)"
        dimensions.append(dimension)
        say(f"{N:6d}   {dimension:>12,}{note}")

    # Step 2: rough memory. Several workers can hold large sectors at the same time.
    largest = max(dimensions)
    largest_N = config.N_values[dimensions.index(largest)]
    per_worker = _MEMORY_FIXED_GB + _MEMORY_PER_STATE_GB * largest
    say("")
    say(f"largest sector: N = {largest_N}, {largest:,} states")
    say(
        f"memory (rough): {per_worker:.2f} GB per worker, {workers * per_worker:.2f} GB for "
        f"{workers} worker(s)"
    )
    say("                (estimate from 3x3 and 9x1 measurements with nmax = 4)")
    say(f"workers:        {workers} ({workers_source})")

    # Step 3: where the results would go.
    state = "exists; run needs --resume or --overwrite" if output.exists() else "new"
    say(f"results:        {output} ({state})")
    say(f"log:            {log}")
    return 0


def _check_gaps(config: RunConfig, workers: int, workers_source: str, output: Path, log: Path) -> int:
    """Report the sectors of a "gaps" calculation and a rough memory estimate."""
    # Step 1: the size of each sector. A sector at fixed P is built and counted, if affordable.
    N = config.N_values[0]
    counts = count_configurations(config.cluster.n_sites, config.nmax)
    say("")
    say("  sector       N    p label   basis states")
    total, approximate = 0, False
    for name, dN, p in _GAP_SECTORS:
        dimension, note = counts[N + dN], ""
        if p is not None:
            if counts[N + dN] <= _ENUMERATION_LIMIT:
                window = DipoleWindow(px_min=p, px_max=p)
                dimension = Basis(config.cluster, config.nmax, N + dN, window).dimension
            else:
                note, approximate = "  (at most; too large to count here)", True
        total += dimension
        label = "every" if p is None else str(p)
        say(f"  {name:10s} {N + dN:4d} {label:>9s}   {dimension:>12,}{note}")

    # Step 2: rough memory. Each worker keeps the operators of all five sectors.
    per_worker = _MEMORY_FIXED_GB + _MEMORY_PER_STATE_GB * total
    say("")
    say(f"all sectors:    {total:,} states{' at most' if approximate else ''}")
    say(
        f"memory (rough): {per_worker:.2f} GB per worker, {workers * per_worker:.2f} GB for "
        f"{workers} worker(s); each worker keeps all sectors"
    )
    say(f"workers:        {workers} ({workers_source})")

    # Step 3: where the results would go.
    state = "exists; run needs --resume or --overwrite" if output.exists() else "new"
    say(f"results:        {output} ({state})")
    say(f"log:            {log}")
    return 0


# ---------------------------------------------------------------------------------------
# dcgmf export
# ---------------------------------------------------------------------------------------
def _describe_onset(onset: ChiOnset) -> str:
    """Describe the onset of the bond field at one mu in one line."""
    where = f"mu = {onset.mu:g}: chi_mean_abs"
    if onset.J_above is None:
        return f"{where} stays at or below {onset.threshold:g} for every J"
    if onset.J_below is None:
        return f"{where} is above {onset.threshold:g} already at the first J = {onset.J_above:g}"
    return (
        f"{where} rises above {onset.threshold:g} between J = {onset.J_below:g} and "
        f"J = {onset.J_above:g} (N_best {onset.N_below} and {onset.N_above})"
    )


def _command_export(arguments: argparse.Namespace) -> int:
    paths = [Path(path) for path in arguments.results]
    for path in paths:
        if not path.exists():
            raise UsageError(f"{path} does not exist")
    try:
        results = load_results(paths)
    except ValueError as error:
        raise UsageError(str(error)) from None

    directory = Path(arguments.directory) if arguments.directory else paths[0].resolve().parent
    directory.mkdir(parents=True, exist_ok=True)

    # Step 1: a file without a summary line comes from a job that stopped early, and a split
    # scan may lack some of its parts.
    for path, finished in zip(paths, results.finished):
        if not finished:
            say(f"warning: {path} has no summary line, so its calculation did not finish")
    count, missing = missing_parts(results)
    if missing:
        names = ", ".join(map(str, missing))
        say(f"warning: missing {'part' if len(missing) == 1 else 'parts'} {names} of {count} "
            "(counted from 0), so the tables lack their J values")

    # Results of "gaps" mode have one table of their own.
    if results.headers[0]["mode"] == MODE_GAPS:
        if arguments.mu:
            say('warning: --mu has no effect on results of "gaps" mode')
        path = write_gap_table(results, directory / "gaps.dat")
        say(f"{len(results.gaps)} values of J")
        say(f"wrote {path}")
        return 0

    # Step 2: the sector table holds every sector found.
    written = [write_sector_table(results, directory / "sectors.dat")]

    # Step 3: the chemical potentials: those given here, otherwise those of the configuration.
    mu_values = arguments.mu if arguments.mu else results.inputs.get("mu_values")
    complete, incomplete = complete_J_values(results)
    points: list = []
    if mu_values:
        if incomplete:
            say(
                f"warning: {len(incomplete)} J value(s) do not have all their sectors and are "
                f"left out of the (J, mu) tables: {', '.join(f'{J:g}' for J in incomplete)}"
            )
        # Step 4: select the sector at each (J, mu) and write the tables that need it.
        points = select_points(results, mu_values)
        if points:
            onsets = chi_onsets(points, arguments.chi_threshold)
            written += [
                write_point_table(results, points, directory / "phase_diagram.dat"),
                write_profile_table(results, points, directory / "profiles.dat"),
                write_onset_table(results, onsets, directory / "chi_onset.dat"),
            ]
            if len(onsets) <= 10:  # A short list is useful on the screen; a long one is not.
                for onset in onsets:
                    say(_describe_onset(onset))
        else:
            say("warning: no J value has all its sectors, so phase_diagram.dat was not written")
    else:
        say("no chemical potentials: use --mu to select the sector at chosen values of mu")

    say(f"{len(results.sectors)} sectors, {len(points)} (J, mu) points")
    for path in written:
        say(f"wrote {path}")
    return 0


# ---------------------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    """Return the parser of the command line."""
    parser = argparse.ArgumentParser(
        prog="dcgmf",
        description="Cluster Gutzwiller mean-field theory for the dipole-conserving "
        "Bose-Hubbard model.",
    )
    parser.add_argument("--version", action="version", version=f"dcgmf {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    def add_part_options(command: argparse.ArgumentParser) -> None:
        command.add_argument(
            "--part",
            type=_non_negative_integer,
            metavar="I",
            help="run only part I of the J values, counted from 0, for example "
            "$SLURM_ARRAY_TASK_ID; needs --parts",
        )
        command.add_argument(
            "--parts",
            type=_positive_integer,
            metavar="K",
            help="number of parts: part I takes the J values at positions I, I+K, I+2K, ...",
        )

    run = commands.add_parser("run", help="run the calculation in a configuration file")
    run.add_argument("config", help="configuration file (JSON)")
    run.add_argument("--workers", type=_positive_integer, help="number of worker processes")
    run.add_argument("--output", help="results file, instead of the one in the configuration")
    run.add_argument("--log", help="run log, instead of the one in the configuration")
    run.add_argument("--overwrite", action="store_true", help="replace an existing results file")
    run.add_argument(
        "--resume",
        action="store_true",
        help="continue a stopped run from its results file; without such a file, start a new one",
    )
    add_part_options(run)
    run.set_defaults(handler=_command_run)

    check = commands.add_parser("check", help="check a configuration and report the size of its work")
    check.add_argument("config", help="configuration file (JSON)")
    check.add_argument("--workers", type=_positive_integer, help="number of worker processes")
    check.add_argument("--output", help="results file, instead of the one in the configuration")
    check.add_argument("--log", help="run log, instead of the one in the configuration")
    add_part_options(check)
    check.set_defaults(handler=_command_check)

    export = commands.add_parser("export", help="write gnuplot tables from results files")
    export.add_argument("results", nargs="+", help="results files (JSON Lines)")
    export.add_argument("--directory", help="folder for the tables; default: that of the first file")
    export.add_argument(
        "--mu",
        nargs="+",
        type=float,
        metavar="MU",
        help="chemical potentials at which to select the sectors; default: those of the "
        "configuration",
    )
    export.add_argument(
        "--chi-threshold",
        type=_non_negative_number,
        default=DEFAULT_CHI_THRESHOLD,
        metavar="X",
        help=f"chi_mean_abs above this value counts as nonzero in chi_onset.dat "
        f"(default {DEFAULT_CHI_THRESHOLD:g})",
    )
    export.set_defaults(handler=_command_export)
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    """Run the command line and return the exit status."""
    arguments = build_parser().parse_args(argv)
    try:
        return arguments.handler(arguments)
    except (ConfigError, UsageError) as error:
        print(f"dcgmf: error: {error}", file=sys.stderr, flush=True)
        return 2
