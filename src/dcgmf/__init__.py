"""Cluster Gutzwiller mean-field theory for the dipole-conserving Bose-Hubbard model."""

# Public classes and functions, re-exported so that users can write ``from dcgmf import Basis``.
from .basis import Basis, Cluster, DipoleWindow, count_configurations
from .config import ConfigError, RunConfig, load_config, parse_config
from .export import load_results
from .gaps import GapResult, run_gap_scan
from .observables import (
    DEFAULT_CHI_THRESHOLD,
    ChiOnset,
    Staircase,
    charge_gap,
    chi_onset,
    staircase,
)
from .output import read_records
from .operators import (
    BoundaryFields,
    ClusterOperators,
    bond_operator,
    boundary_fields,
    correlated_hop_operator,
    uniform_fields,
    validate_fields,
)
from .scf import (
    ENERGY_INPUT_BOUNDARY,
    ENERGY_MODES,
    ENERGY_NEW_CHI,
    DegenerateState,
    ScfResult,
    ScfSettings,
    constant_energy,
    run_scf,
)
from .sectors import (
    DEFAULT_INITIAL_FIELDS,
    MuPoint,
    SectorResult,
    SectorSearch,
    run_sector_search,
    run_sector_table,
    sectors_near_filling,
    select_sector,
)
from .solver import (
    BlockStructure,
    EigensolverError,
    FinalCheck,
    GroundManifold,
    GroundState,
    GroundStateSolver,
    find_blocks,
)

# Version of this package, recorded in every results file.
from ._version import __version__

# Names exported by ``from dcgmf import *``.
__all__ = [
    "Basis",
    "BlockStructure",
    "BoundaryFields",
    "ChiOnset",
    "Cluster",
    "ClusterOperators",
    "ConfigError",
    "DEFAULT_CHI_THRESHOLD",
    "DEFAULT_INITIAL_FIELDS",
    "DegenerateState",
    "DipoleWindow",
    "ENERGY_INPUT_BOUNDARY",
    "ENERGY_MODES",
    "ENERGY_NEW_CHI",
    "EigensolverError",
    "FinalCheck",
    "GapResult",
    "GroundManifold",
    "GroundState",
    "GroundStateSolver",
    "MuPoint",
    "RunConfig",
    "ScfResult",
    "ScfSettings",
    "SectorResult",
    "SectorSearch",
    "Staircase",
    "__version__",
    "bond_operator",
    "boundary_fields",
    "charge_gap",
    "chi_onset",
    "constant_energy",
    "correlated_hop_operator",
    "count_configurations",
    "find_blocks",
    "load_config",
    "load_results",
    "parse_config",
    "read_records",
    "run_gap_scan",
    "run_scf",
    "run_sector_search",
    "run_sector_table",
    "sectors_near_filling",
    "select_sector",
    "staircase",
    "uniform_fields",
    "validate_fields",
]
