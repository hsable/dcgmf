"""The input file: one JSON configuration describes one calculation.

Example, a phase diagram of the 6x1 cluster::

    {
      "mode": "phase_diagram",
      "cluster": {"Lx": 6, "Ly": 1},
      "nmax": 4,
      "J":  {"start": 0.0, "stop": 0.15, "step": 0.00125},
      "mu": {"start": 1.0, "stop": 2.0,  "step": 0.001},
      "scf": {"energy_mode": "input_boundary"}
    }

Keys
----
``mode`` (required)
    ``"phase_diagram"``: run every requested ``N`` and select a sector at each ``mu``.
    ``"fixed_N"``: run the requested ``N`` only. Energies are reported at ``mu = 0``.
    ``"gaps"``: charge gaps of the cluster at integer filling, with the fields
    switched off (see ``gaps.py``). Uses ``cluster`` (one row), ``nmax``, ``U``, ``J``,
    ``filling``, and of ``scf`` only ``seed`` and ``dense_limit``.
``cluster`` (required)
    ``{"Lx": integer >= 2, "Ly": integer >= 1}``. ``Ly`` defaults to 1.
``nmax`` (required)
    Largest occupation of a site, an integer >= 1.
``U``
    On-site interaction, a positive number. Default 1.
``J`` (required)
    Dipole hopping strengths: a number, a list, or a range ``{"start", "stop", "step"}``.
    Every value must be at least 0.
``mu``
    Chemical potentials, in the same forms as ``J``. Required in ``phase_diagram`` mode and
    not allowed in ``fixed_N`` mode.
``N``
    Particle numbers: an integer, a list, ``"all"``, a range ``{"start", "stop"}`` with an
    optional integer ``"step"``, or ``{"near_filling": f, "half_width": k}``, meaning every
    ``N`` within ``k`` of ``f * Lx * Ly``. Required in ``fixed_N`` mode. Default ``"all"`` in
    ``phase_diagram`` mode, which is every ``N`` from 0 to ``nmax * Lx * Ly``.
``filling``
    In ``"gaps"`` mode only, and required there: the integer number of bosons per site, from
    1 to ``nmax - 1``. The reference particle number is ``filling * Lx``.
``window``
    Dipole window ``{"px_min", "px_max", "py_min", "py_max"}``. A direction whose two bounds
    are left out or ``null`` has no window. Default ``null``: no window.
``initial_fields``
    List of initial bond fields. Each is a number, used on x and y bonds, or a pair
    ``[x, y]``. Default ``[0.05, 0.3, 1.0]``.
``scf``
    Settings of the self-consistency loop. Keys left out keep their defaults:
    ``alpha`` 1.0, ``eps_chi`` 1e-8, ``eps_E`` 1e-8, ``t_max`` 10000, ``kappa`` 1.0,
    ``seed`` 0, ``energy_mode`` ``"new_chi"`` (or ``"input_boundary"``),
    ``alternating_window`` 5, ``dense_limit`` 100.
``output``
    Results file. Default ``"results.jsonl"``.
``log``
    Run log. Default: the results file with the extension ``.log``.
``notes``
    Free text, or a list of lines, copied into the results file. JSON has no comments, so
    this key takes their place.

Rules
-----
* Relative paths in ``output`` and ``log`` are relative to the folder of the configuration
  file, so a job finds them wherever it starts.
* A range includes both ends, and ``stop - start`` must be a whole number of steps. Its
  values are rounded to 12 decimal places, so that ``0.00125 * 3`` becomes ``0.00375``.
* Repeated values in a list are dropped. ``N`` values are sorted.
* Unknown keys and repeated keys are errors, so a misspelled key cannot be silently ignored.
"""

from __future__ import annotations

import dataclasses
import difflib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

from .basis import Cluster, DipoleWindow
from .scf import ScfSettings
from .sectors import DEFAULT_INITIAL_FIELDS, sectors_near_filling

# The kinds of calculation.
MODE_PHASE_DIAGRAM = "phase_diagram"
MODE_FIXED_N = "fixed_N"
MODE_GAPS = "gaps"
MODES = (MODE_PHASE_DIAGRAM, MODE_FIXED_N, MODE_GAPS)

# Keys allowed at the top level of the file.
_TOP_LEVEL_KEYS = (
    "mode", "cluster", "nmax", "U", "J", "mu", "N", "filling", "window",
    "initial_fields", "scf", "output", "log", "notes",
)  # fmt: skip

# Keys of the other modes that "gaps" mode does not use, and the loop settings it does use.
_NOT_IN_GAPS_MODE = ("mu", "N", "window", "initial_fields")
_SCF_KEYS_IN_GAPS_MODE = ("seed", "dense_limit")

# Settings of the loop that the file may change, with the type each must have.
_SCF_TYPES = {
    "alpha": "number",
    "eps_chi": "number",
    "eps_E": "number",
    "t_max": "integer",
    "kappa": "number",
    "seed": "integer",
    "energy_mode": "string",
    "alternating_window": "integer",
    "dense_limit": "integer",
}

DEFAULT_OUTPUT = "results.jsonl"

# Values of a range are rounded to this many decimal places.
_RANGE_DECIMALS = 12

# A range with more values than this is almost certainly a mistake in "step".
_MAX_RANGE_VALUES = 1_000_000

# One initial field as given: a number, or a pair (x bonds, y bonds).
InitialField = Union[float, Tuple[float, float]]


class ConfigError(ValueError):
    """A configuration that cannot be used. The message names the key at fault."""


# ---------------------------------------------------------------------------------------
# The checked configuration
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class RunConfig:
    """A checked configuration, with defaults filled in and ranges expanded."""

    mode: str
    cluster: Cluster
    nmax: int
    U: float
    J_values: Tuple[float, ...]
    mu_values: Optional[Tuple[float, ...]]  # None in fixed_N mode.
    N_values: Tuple[int, ...]  # Sorted, without repeats.
    window: Optional[DipoleWindow]
    initial_fields: Tuple[InitialField, ...]
    settings: ScfSettings
    output: Path  # Absolute path of the results file.
    log: Path  # Absolute path of the run log.
    filling: Optional[int] = None  # Bosons per site, in "gaps" mode only.
    notes: Union[str, List[str], None] = None
    source: Optional[Path] = None  # The file this configuration was read from.
    as_written: Optional[dict] = None  # The JSON object exactly as read.

    def inputs(self) -> dict:
        """Return every input as plain values, for the header of the results file."""
        window = self.window or DipoleWindow()
        return {
            "mode": self.mode,
            "Lx": self.cluster.Lx,
            "Ly": self.cluster.Ly,
            "nmax": self.nmax,
            "U": self.U,
            "J_values": list(self.J_values),
            "mu_values": None if self.mu_values is None else list(self.mu_values),
            "N_values": list(self.N_values),
            "filling": self.filling,
            "window": dataclasses.asdict(window),
            "initial_fields": [
                list(field) if isinstance(field, tuple) else field for field in self.initial_fields
            ],
            "scf": dataclasses.asdict(self.settings),
            "config_file": None if self.source is None else str(self.source),
            "output": str(self.output),
            "log": str(self.log),
            "notes": self.notes,
        }


def default_log(output: Path) -> Path:
    """Return the run log that goes with a results file: the same name, ending in ``.log``."""
    return output.with_suffix(".log")


# ---------------------------------------------------------------------------------------
# Checks of single values
# ---------------------------------------------------------------------------------------
def _is_integer(value) -> bool:
    # JSON true and false arrive as bool, which Python counts as int. They are not numbers here.
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value) -> bool:
    return _is_integer(value) or isinstance(value, float)


def _integer(value, where: str, minimum: Optional[int] = None) -> int:
    """Return ``value`` if it is an integer of at least ``minimum``."""
    if not _is_integer(value):
        raise ConfigError(f"{where}: must be an integer, got {json.dumps(value)}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{where}: must be at least {minimum}, got {value}")
    return value


def _number(value, where: str) -> float:
    """Return ``value`` as a float if it is a number."""
    if not _is_number(value):
        raise ConfigError(f"{where}: must be a number, got {json.dumps(value)}")
    return float(value)


def _check_keys(data, allowed, where: str) -> None:
    """Reject a non-object, and any key not in ``allowed``, suggesting the closest allowed key."""
    if not isinstance(data, dict):
        raise ConfigError(f"{where}: must be a JSON object {{...}}, got {json.dumps(data)}")
    for key in data:
        if key not in allowed:
            close = difflib.get_close_matches(key, allowed, n=1)
            hint = f' (did you mean "{close[0]}"?)' if close else ""
            allowed_text = ", ".join(allowed)
            raise ConfigError(f'{where}: unknown key "{key}"{hint}. Allowed keys: {allowed_text}')


def _required(data: dict, key: str, where: str = ""):
    """Return ``data[key]``, or fail with a message naming the missing key."""
    if key not in data:
        raise ConfigError(f'{where}{key}: this key is required')
    return data[key]


# ---------------------------------------------------------------------------------------
# Lists and ranges of values
# ---------------------------------------------------------------------------------------
def _range_values(spec: dict, where: str) -> Tuple[float, ...]:
    """Expand ``{"start", "stop", "step"}`` into its values, both ends included."""
    _check_keys(spec, ("start", "stop", "step"), where)
    start = _number(_required(spec, "start", f"{where}."), f"{where}.start")
    stop = _number(_required(spec, "stop", f"{where}."), f"{where}.stop")
    step = _number(_required(spec, "step", f"{where}."), f"{where}.step")
    if step <= 0:
        raise ConfigError(f"{where}.step: must be positive, got {step:g}")
    if stop < start:
        raise ConfigError(f"{where}: stop {stop:g} is below start {start:g}")

    # The number of steps must be whole, apart from rounding errors such as 120.00000000000001.
    steps = (stop - start) / step
    whole = round(steps)
    if abs(steps - whole) > 1e-6:
        raise ConfigError(
            f"{where}: (stop - start) / step = {steps:.6g} is not a whole number of steps"
        )
    if whole + 1 > _MAX_RANGE_VALUES:
        raise ConfigError(f"{where}: {whole + 1} values is more than the limit of {_MAX_RANGE_VALUES}")

    # Compute each value from start, not by repeated addition, so that errors do not build up.
    return tuple(round(start + k * step, _RANGE_DECIMALS) for k in range(whole + 1))


def _real_values(spec, where: str) -> Tuple[float, ...]:
    """Read ``J`` or ``mu``: a number, a list of numbers, or a range."""
    if isinstance(spec, dict):
        values = _range_values(spec, where)
    elif isinstance(spec, list):
        if not spec:
            raise ConfigError(f"{where}: the list is empty")
        values = tuple(_number(value, f"{where}[{i}]") for i, value in enumerate(spec))
    else:
        values = (_number(spec, where),)
    return tuple(dict.fromkeys(values))  # Drop repeats and keep the order.


def _N_values(spec, cluster: Cluster, nmax: int) -> Tuple[int, ...]:
    """Read ``N`` in any of its forms, and check that every value is possible."""
    capacity = nmax * cluster.n_sites

    # Step 1: expand the form that was used.
    if spec == "all":
        values = list(range(capacity + 1))
    elif isinstance(spec, dict) and ("near_filling" in spec or "half_width" in spec):
        _check_keys(spec, ("near_filling", "half_width"), "N")
        filling = _number(_required(spec, "near_filling", "N."), "N.near_filling")
        half_width = _integer(_required(spec, "half_width", "N."), "N.half_width", minimum=0)
        values = list(sectors_near_filling(cluster, nmax, filling, half_width))
    elif isinstance(spec, dict):
        _check_keys(spec, ("start", "stop", "step"), "N")
        start = _integer(_required(spec, "start", "N."), "N.start")
        stop = _integer(_required(spec, "stop", "N."), "N.stop")
        step = _integer(spec.get("step", 1), "N.step", minimum=1)
        if stop < start:
            raise ConfigError(f"N: stop {stop} is below start {start}")
        values = list(range(start, stop + 1, step))
    elif isinstance(spec, list):
        if not spec:
            raise ConfigError("N: the list is empty")
        values = [_integer(value, f"N[{i}]") for i, value in enumerate(spec)]
    elif _is_integer(spec):
        values = [spec]
    else:
        raise ConfigError(
            'N: must be an integer, a list, "all", {"start", "stop"} or '
            f'{{"near_filling", "half_width"}}, got {json.dumps(spec)}'
        )

    # Step 2: every N must fit in the cluster.
    for N in values:
        if not 0 <= N <= capacity:
            raise ConfigError(f"N: {N} is outside 0 to nmax * Lx * Ly = {capacity}")
    if not values:
        raise ConfigError("N: no values were selected")
    return tuple(sorted(set(values)))


# ---------------------------------------------------------------------------------------
# Window, initial fields and loop settings
# ---------------------------------------------------------------------------------------
def _window(spec) -> Optional[DipoleWindow]:
    """Read the dipole window. ``None`` means no window."""
    if spec is None:
        return None
    _check_keys(spec, ("px_min", "px_max", "py_min", "py_max"), "window")
    bounds = {}
    for key in ("px_min", "px_max", "py_min", "py_max"):
        value = spec.get(key)
        bounds[key] = None if value is None else _integer(value, f"window.{key}")
    if all(value is None for value in bounds.values()):
        return None
    try:
        return DipoleWindow(**bounds)
    except ValueError as error:
        raise ConfigError(f"window: {error}") from None


def _initial_fields(spec) -> Tuple[InitialField, ...]:
    """Read the initial fields: numbers, or pairs [x, y]."""
    if not isinstance(spec, list) or not spec:
        raise ConfigError(f"initial_fields: must be a non-empty list, got {json.dumps(spec)}")
    fields: List[InitialField] = []
    for i, field in enumerate(spec):
        where = f"initial_fields[{i}]"
        if isinstance(field, list):
            if len(field) != 2:
                raise ConfigError(f"{where}: a pair must have 2 values [x, y], got {len(field)}")
            fields.append((_number(field[0], f"{where}[0]"), _number(field[1], f"{where}[1]")))
        else:
            fields.append(_number(field, where))
    return tuple(fields)


def _settings(spec) -> ScfSettings:
    """Read the loop settings. Keys left out keep the defaults of ``ScfSettings``."""
    if spec is None:
        return ScfSettings()
    _check_keys(spec, tuple(_SCF_TYPES), "scf")

    values = {}
    for key, value in spec.items():
        where = f"scf.{key}"
        kind = _SCF_TYPES[key]
        if kind == "integer":
            values[key] = _integer(value, where)
        elif kind == "number":
            values[key] = _number(value, where)
        elif not isinstance(value, str):
            raise ConfigError(f"{where}: must be a string, got {json.dumps(value)}")
        else:
            values[key] = value

    # The convergence limits must be positive, or no run could ever converge.
    for key in ("eps_chi", "eps_E"):
        if key in values and values[key] <= 0:
            raise ConfigError(f"scf.{key}: must be positive, got {values[key]:g}")

    # ScfSettings checks the remaining ranges, such as 0 < alpha <= 1.
    try:
        return ScfSettings(**values)
    except ValueError as error:
        raise ConfigError(f"scf: {error}") from None


def _path(spec, where: str, base: Path) -> Path:
    """Read a file name. A relative name is taken relative to ``base``."""
    if not isinstance(spec, str) or not spec.strip():
        raise ConfigError(f"{where}: must be a file name, got {json.dumps(spec)}")
    path = Path(spec).expanduser()
    return (path if path.is_absolute() else base / path).resolve()


def _notes(spec) -> Union[str, List[str], None]:
    """Read the free-text notes: a string or a list of strings."""
    if spec is None or isinstance(spec, str):
        return spec
    if isinstance(spec, list) and all(isinstance(line, str) for line in spec):
        return list(spec)
    raise ConfigError(f"notes: must be text or a list of text lines, got {json.dumps(spec)}")


# ---------------------------------------------------------------------------------------
# Parts shared by every mode
# ---------------------------------------------------------------------------------------
def _model(data: dict) -> Tuple[Cluster, int, float]:
    """Read the cluster, the occupation cutoff and U."""
    cluster_spec = _required(data, "cluster")
    _check_keys(cluster_spec, ("Lx", "Ly"), "cluster")
    Lx = _integer(_required(cluster_spec, "Lx", "cluster."), "cluster.Lx", minimum=2)
    Ly = _integer(cluster_spec.get("Ly", 1), "cluster.Ly", minimum=1)
    nmax = _integer(_required(data, "nmax"), "nmax", minimum=1)
    U = _number(data.get("U", 1.0), "U")
    if U <= 0:
        raise ConfigError(f"U: must be positive, because tolerances are set relative to U; got {U:g}")
    return Cluster(Lx, Ly), nmax, U


def _J_values(data: dict) -> Tuple[float, ...]:
    """Read the values of J, which must not be negative."""
    J_values = _real_values(_required(data, "J"), "J")
    if min(J_values) < 0:
        raise ConfigError(f"J: must not be negative, got {min(J_values):g}")
    return J_values


def _files(data: dict, base: Path) -> Tuple[Path, Path]:
    """Read the results file and the run log. The log must not overwrite the results."""
    output = _path(data.get("output", DEFAULT_OUTPUT), "output", base)
    log = _path(data["log"], "log", base) if "log" in data else default_log(output)
    if log == output:
        raise ConfigError(f"log: the run log and the results would be the same file, {output}")
    return output, log


def _parse_gaps(data: dict, base: Path, source: Optional[Path]) -> RunConfig:
    """Check a configuration of "gaps" mode: charge gaps at integer filling."""
    # Step 1: keys of the other modes have no meaning here.
    for key in _NOT_IN_GAPS_MODE:
        if key in data:
            raise ConfigError(
                f'{key}: not used in "gaps" mode, which works at N = filling * Lx with the '
                "fields switched off"
            )
    scf = data.get("scf")
    if isinstance(scf, dict):
        for key in scf:
            if key in _SCF_TYPES and key not in _SCF_KEYS_IN_GAPS_MODE:
                raise ConfigError(
                    f'scf.{key}: not used in "gaps" mode, which has no self-consistency loop; '
                    f"only {' and '.join(_SCF_KEYS_IN_GAPS_MODE)} apply"
                )

    # Step 2: the cluster, the model and the filling. The gaps are defined for one row.
    cluster, nmax, U = _model(data)
    if cluster.Ly != 1:
        raise ConfigError('cluster.Ly: "gaps" mode handles clusters with one row (Ly = 1) only')
    filling = _integer(_required(data, "filling"), "filling", minimum=1)
    if filling > nmax - 1:
        raise ConfigError(
            f"filling: must be at most nmax - 1 = {nmax - 1}, so that a boson can be added to "
            f"every site; got {filling}"
        )

    output, log = _files(data, base)
    return RunConfig(
        mode=MODE_GAPS,
        cluster=cluster,
        nmax=nmax,
        U=U,
        J_values=_J_values(data),
        mu_values=None,
        N_values=(filling * cluster.n_sites,),  # The reference particle number.
        window=None,
        initial_fields=(),
        settings=_settings(scf),
        output=output,
        log=log,
        filling=filling,
        notes=_notes(data.get("notes")),
        source=source,
        as_written=data,
    )


# ---------------------------------------------------------------------------------------
# The whole file
# ---------------------------------------------------------------------------------------
def parse_config(
    data: dict, base: Optional[Path] = None, source: Optional[Path] = None
) -> RunConfig:
    """Check a configuration given as a dictionary, and return it with defaults filled in.

    ``base`` is the folder that relative file names refer to. It defaults to the current
    folder. ``source`` is the file the dictionary came from, if any.
    """
    base = Path.cwd() if base is None else Path(base)

    # Step 1: the file must be an object with known keys only.
    _check_keys(data, _TOP_LEVEL_KEYS, "configuration")

    # Step 2: the kind of calculation.
    mode = _required(data, "mode")
    if mode not in MODES:
        allowed = ", ".join(f'"{name}"' for name in MODES)
        raise ConfigError(f"mode: must be one of {allowed}, got {json.dumps(mode)}")
    if mode == MODE_GAPS:
        return _parse_gaps(data, base, source)
    if "filling" in data:
        raise ConfigError('filling: used only in "gaps" mode')

    # Step 3: the cluster and the model parameters.
    cluster, nmax, U = _model(data)

    # Step 4: the parameter grid. Which keys are required depends on the mode.
    J_values = _J_values(data)
    if mode == MODE_PHASE_DIAGRAM:
        mu_values = _real_values(_required(data, "mu"), "mu")
        N_values = _N_values(data.get("N", "all"), cluster, nmax)
    else:
        if "mu" in data:
            raise ConfigError(
                'mu: not used in "fixed_N" mode, whose runs report energies at mu = 0. '
                'Use "phase_diagram" mode to select sectors by mu.'
            )
        mu_values = None
        N_values = _N_values(_required(data, "N"), cluster, nmax)

    # Step 5: the remaining settings.
    window = _window(data.get("window"))
    fields = _initial_fields(data.get("initial_fields", list(DEFAULT_INITIAL_FIELDS)))
    settings = _settings(data.get("scf"))

    # Step 6: where the results go.
    output, log = _files(data, base)

    return RunConfig(
        mode=mode,
        cluster=cluster,
        nmax=nmax,
        U=U,
        J_values=J_values,
        mu_values=mu_values,
        N_values=N_values,
        window=window,
        initial_fields=fields,
        settings=settings,
        output=output,
        log=log,
        notes=_notes(data.get("notes")),
        source=source,
        as_written=data,
    )


def _reject_repeated_keys(pairs: list) -> Dict:
    """Build a JSON object, failing on a repeated key. JSON would otherwise keep the last one."""
    result = {}
    for key, value in pairs:
        if key in result:
            raise ConfigError(f'the key "{key}" appears twice in the same object')
        result[key] = value
    return result


def load_config(path: Union[str, Path]) -> RunConfig:
    """Read and check a configuration file. Every error message starts with the file name."""
    path = Path(path).expanduser().resolve()
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as error:
        raise ConfigError(f"{path}: cannot read the file ({error.strerror})") from None

    try:
        data = json.loads(text, object_pairs_hook=_reject_repeated_keys)
        return parse_config(data, base=path.parent, source=path)
    except json.JSONDecodeError as error:
        raise ConfigError(
            f"{path}: not valid JSON: {error.msg} at line {error.lineno}, column {error.colno}"
        ) from None
    except ConfigError as error:
        raise ConfigError(f"{path}: {error}") from None
