"""Cluster geometry, dipole windows and the occupation basis.

The module has three building blocks, used in this order:

1. ``Cluster`` describes the open rectangular cluster and numbers its sites.
2. ``DipoleWindow`` holds the optional limits on the dipole labels ``p_x`` and ``p_y``.
3. ``Basis`` lists every allowed occupation configuration and can find the position of
   any configuration in that list.

A configuration is an integer array with one occupation per site. The allowed
configurations satisfy three conditions:

* Occupation cutoff: ``0 <= n_s <= nmax`` on every site.
* Particle number: the occupations add up to ``N``.
* Dipole window (optional): ``p_x`` and ``p_y`` lie within the chosen bounds.

The cutoff and the particle number are built into the enumeration, so states that break
them are never created. The dipole window is applied afterwards as a filter.
"""

from __future__ import annotations

import operator
from dataclasses import dataclass
from typing import Optional

import numpy as np

# Largest value a signed 64-bit integer can hold. Each configuration is stored as one
# integer key (see ``Basis.__init__``), and every possible key must fit below this limit.
_MAX_KEY = 2**63 - 1


# ---------------------------------------------------------------------------------------
# Cluster geometry
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Cluster:
    """Open rectangular cluster. Site ``(x, y)`` has index ``x + Lx * y``.

    Sites are numbered row by row. For ``Lx = 3`` and ``Ly = 2``::

        y = 1:   3  4  5
        y = 0:   0  1  2
    """

    Lx: int
    Ly: int = 1

    def __post_init__(self) -> None:
        # A cluster needs Lx >= 2 and Ly >= 1. A 1D calculation has Ly = 1.
        # ``operator.index`` also rejects non-integer sizes such as 3.0.
        if operator.index(self.Lx) < 2:
            raise ValueError(f"Lx must be at least 2, got {self.Lx}")
        if operator.index(self.Ly) < 1:
            raise ValueError(f"Ly must be at least 1, got {self.Ly}")

    @property
    def n_sites(self) -> int:
        """Total number of sites, ``N_s = Lx * Ly``."""
        return self.Lx * self.Ly

    def site(self, x: int, y: int = 0) -> int:
        """Return the index of site ``(x, y)``."""
        # Check the bounds explicitly. Without this, x = Lx would silently point to the
        # first site of the next row.
        if not (0 <= x < self.Lx and 0 <= y < self.Ly):
            raise ValueError(f"site ({x}, {y}) is outside a {self.Lx}x{self.Ly} cluster")
        return x + self.Lx * y

    @property
    def px_weights(self) -> np.ndarray:
        """Weight ``Lx - 1 - 2x`` of each site in the dipole label ``p_x``."""
        # x coordinate of every site in index order. For Lx = 3, Ly = 2: [0, 1, 2, 0, 1, 2].
        x = np.tile(np.arange(self.Lx, dtype=np.int64), self.Ly)
        # The weights are centred on the cluster. For Lx = 3 they are +2, 0, -2 along a row.
        return self.Lx - 1 - 2 * x

    @property
    def py_weights(self) -> np.ndarray:
        """Weight ``Ly - 1 - 2y`` of each site in the dipole label ``p_y``."""
        # y coordinate of every site in index order. For Lx = 3, Ly = 2: [0, 0, 0, 1, 1, 1].
        y = np.repeat(np.arange(self.Ly, dtype=np.int64), self.Lx)
        # For Ly = 1 every weight is 0, so p_y is always 0.
        return self.Ly - 1 - 2 * y


# ---------------------------------------------------------------------------------------
# Optional dipole window
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class DipoleWindow:
    """Inclusive dipole bounds. A direction with both bounds ``None`` is disabled."""

    px_min: Optional[int] = None
    px_max: Optional[int] = None
    py_min: Optional[int] = None
    py_max: Optional[int] = None

    def __post_init__(self) -> None:
        # Each direction is checked separately because each can be disabled on its own.
        bounds = (("px", self.px_min, self.px_max), ("py", self.py_min, self.py_max))
        for name, low, high in bounds:
            # A single bound is treated as a configuration mistake, not as a one-sided window.
            if (low is None) != (high is None):
                raise ValueError(f"{name} window needs both bounds or neither")
            # A reversed window could never contain a state.
            if low is not None and operator.index(low) > operator.index(high):
                raise ValueError(f"{name} window has min {low} above max {high}")


# ---------------------------------------------------------------------------------------
# Enumeration: occupation cutoff and particle number
# ---------------------------------------------------------------------------------------
def _enumerate_configurations(n_sites: int, nmax: int, N: int) -> np.ndarray:
    """Return all occupations with total ``N``, in ascending lexicographic order.

    The sites are filled one at a time. If ``R`` bosons are still unplaced and the later
    sites can hold at most ``C`` of them, the current site may take any occupation with

        ``max(R - C, 0) <= n <= min(R, nmax)``

    These limits enforce the cutoff and the exact particle number during construction.
    Every partial configuration can be completed, so no work is wasted on dead branches.

    Returns an integer array of shape ``(number of states, n_sites)``.
    """
    # Even with every site full, the cluster holds only nmax * n_sites bosons. A larger N
    # has no valid configuration, so return an empty table with the right number of columns.
    if N > nmax * n_sites:
        return np.zeros((0, n_sites), dtype=np.int32)

    # Current state of the construction:
    #   columns[s][i]  occupation chosen for site s in partial configuration i
    #   remaining[i]   bosons that partial configuration i has not placed yet
    # Before the first site there is one empty partial configuration with all N bosons left.
    remaining = np.array([N], dtype=np.int64)
    columns: list[np.ndarray] = []

    for site in range(n_sites):
        # Step 1: find the range of occupations allowed on this site.
        # ``capacity_after`` is the most bosons that the later sites can hold.
        capacity_after = nmax * (n_sites - site - 1)
        # Lower limit: bosons that the later sites cannot hold must stay on this site.
        # On the last site capacity_after = 0, so this site must take all remaining bosons.
        low = np.maximum(remaining - capacity_after, 0)
        # Upper limit: the occupation cutoff, or the number of bosons left if that is smaller.
        high = np.minimum(remaining, nmax)
        # Number of allowed values. This is at least 1 for every partial configuration.
        counts = high - low + 1

        # Step 2: branch each partial configuration once per allowed value.
        # The comments follow an example with counts = [2, 3] and low = [0, 1].
        # ``parents`` says which old configuration each new one comes from: [0, 0, 1, 1, 1].
        parents = np.repeat(np.arange(remaining.size), counts)
        # ``first_child`` is where each parent's branches begin in the new list: [0, 2].
        first_child = np.cumsum(counts) - counts
        # Each branch's position among its siblings, [0, 1, 0, 1, 2], is added to the parent's
        # lower limit. This gives the occupations low, low + 1, ..., high: [0, 1, 1, 2, 3].
        values = low[parents] + np.arange(parents.size) - first_child[parents]

        # Step 3: copy the earlier sites into the new branches and record this site.
        columns = [column[parents] for column in columns]
        columns.append(values.astype(np.int32))
        # Step 4: subtract the bosons just placed.
        remaining = remaining[parents] - values

    # Parents stay in order and values ascend within each parent, so the rows are already in
    # lexicographic order. Site 0 is the most significant position.
    return np.column_stack(columns)


def count_configurations(n_sites: int, nmax: int) -> list:
    """Return the number of configurations for every ``N`` from 0 to ``nmax * n_sites``.

    No dipole window is applied. Element ``N`` of the list is the dimension of the basis with
    ``N`` bosons. Nothing is enumerated, so this also works for clusters far too large to build.

    The count for ``N`` is the coefficient of ``x**N`` in ``(1 + x + ... + x**nmax)**n_sites``:
    each site contributes one factor, whose terms are its allowed occupations.
    """
    # counts[N] after k sites = number of ways to place N bosons on those k sites.
    # Python integers are exact at any size, so the counts never overflow.
    counts = [1]  # No sites yet: one way to place zero bosons.
    for _ in range(n_sites):
        # Adding a site with occupation n moves every count from N to N + n.
        extended = [0] * (len(counts) + nmax)
        for N, count in enumerate(counts):
            for n in range(nmax + 1):
                extended[N + n] += count
        counts = extended
    return counts


# ---------------------------------------------------------------------------------------
# The basis: allowed states, their dipole labels and fast lookup
# ---------------------------------------------------------------------------------------
class Basis:
    """Occupation configurations allowed by the cutoff, ``N`` and the dipole window.

    Attributes
    ----------
    configs : ndarray, shape (dimension, n_sites)
        Occupations in ascending lexicographic order.
    px, py : ndarray, shape (dimension,)
        Integer dipole labels of each state.
    """

    def __init__(
        self,
        cluster: Cluster,
        nmax: int,
        N: int,
        window: Optional[DipoleWindow] = None,
    ) -> None:
        # Block 1: validate the inputs.
        if operator.index(nmax) < 0:
            raise ValueError(f"nmax must be non-negative, got {nmax}")
        if operator.index(N) < 0:
            raise ValueError(f"N must be non-negative, got {N}")

        # Block 2: normalize the window. No window is the same as all directions disabled.
        if window is None:
            window = DipoleWindow()
        if cluster.Ly == 1:
            # A cluster with one row has p_y = 0 in every state, so no y window applies.
            window = DipoleWindow(px_min=window.px_min, px_max=window.px_max)

        self.cluster = cluster
        self.nmax = nmax
        self.N = N
        self.window = window

        # Block 3: prepare the integer key used for lookup.
        # A configuration is read as the digits of a number in base ``base``. No site can hold
        # more than min(nmax, N) bosons, so every occupation is a valid digit in this base.
        n_sites = cluster.n_sites
        base = min(nmax, N) + 1
        # base**n_sites - 1 is the largest possible key. It must fit in a 64-bit integer.
        if base**n_sites - 1 > _MAX_KEY:
            raise ValueError(
                f"configurations of {n_sites} sites in base {base} do not fit in 64 bits"
            )
        # Value of one boson on each site. Site 0 is the most significant digit, which makes
        # numeric key order the same as the lexicographic order of the configurations.
        self._place_values = np.array(
            [base ** (n_sites - 1 - site) for site in range(n_sites)], dtype=np.int64
        )

        # Block 4: list all states that satisfy the cutoff and the particle number.
        configs = _enumerate_configurations(n_sites, nmax, N)

        # Block 5: compute the dipole labels p_x and p_y of every state.
        px = configs @ cluster.px_weights
        py = configs @ cluster.py_weights

        # Block 6: apply the dipole window. Each enabled direction narrows the kept states.
        keep = np.ones(configs.shape[0], dtype=bool)
        if window.px_min is not None:
            keep &= (px >= window.px_min) & (px <= window.px_max)
        if window.py_min is not None:
            keep &= (py >= window.py_min) & (py <= window.py_max)

        # Block 7: store the final basis. Filtering keeps the order, so the keys stay sorted.
        self.configs = configs[keep]
        self.px = px[keep]
        self.py = py[keep]
        self._keys = self.configs @ self._place_values
        # Make the arrays read-only so that the basis cannot be changed by accident.
        for array in (self.configs, self.px, self.py, self._keys):
            array.flags.writeable = False

    @property
    def dimension(self) -> int:
        """Number of basis states."""
        return self.configs.shape[0]

    def index_of(self, configs: np.ndarray) -> np.ndarray:
        """Return basis indices of ``configs``, or -1 for configurations outside the basis.

        ``configs`` has shape ``(..., n_sites)`` and the result has shape ``(...)``.

        The value -1 implements the projection onto the basis: an operator term that leads to a
        configuration outside the basis contributes nothing.
        """
        # Step 1: check the input shape and start with every configuration marked as absent.
        configs = np.asarray(configs, dtype=np.int64)
        if configs.shape[-1:] != (self.cluster.n_sites,):
            raise ValueError(f"expected {self.cluster.n_sites} sites, got shape {configs.shape}")

        indices = np.full(configs.shape[:-1], -1, dtype=np.int64)
        if self.dimension == 0:
            return indices

        # Step 2: reject configurations that break the cutoff or the particle number.
        # Occupations outside the cutoff would alias other keys, so they are excluded first.
        valid = (
            np.all((configs >= 0) & (configs <= self.nmax), axis=-1)
            & (configs.sum(axis=-1) == self.N)
        )

        # Step 3: binary-search the sorted keys for the remaining configurations.
        keys = configs[valid] @ self._place_values
        # ``searchsorted`` can return one position past the end, so clip it to a valid index.
        positions = np.minimum(np.searchsorted(self._keys, keys), self.dimension - 1)

        # Step 4: keep only exact matches. A valid configuration can still be missing here
        # if the dipole window removed it.
        found = self._keys[positions] == keys
        indices[valid] = np.where(found, positions, -1)
        return indices

    def occupation_grid(self, index: int) -> np.ndarray:
        """Return the occupations of one state as an array indexed ``[y][x]``."""
        return self.configs[index].reshape(self.cluster.Ly, self.cluster.Lx)
