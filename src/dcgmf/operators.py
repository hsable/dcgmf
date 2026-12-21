"""Bond operators and the effective cluster Hamiltonian.

The effective Hamiltonian has three parts:

    H_C[chi] = H_onsite + H_intra + H_bdy[chi]

* ``H_onsite`` is diagonal in the occupation basis.
* ``H_intra`` holds the correlated hops whose three sites all lie inside the cluster.
* ``H_bdy`` holds the hops that cross the cluster edge. Each one is a real boundary field
  times a bond operator on an edge bond of the cluster.

Only the boundary fields change during the self-consistency loop. ``ClusterOperators``
therefore computes every matrix once and afterwards only refills the numerical values.

Matrix convention: ``M[i, j] = <state i| O |state j>``, so column ``j`` is the state that
the operator acts on and row ``i`` is the state it produces.
"""

from __future__ import annotations

from typing import Dict, NamedTuple, Optional, Tuple

import numpy as np
from scipy import sparse

from .basis import Basis, Cluster


# ---------------------------------------------------------------------------------------
# Mean fields and boundary closure
# ---------------------------------------------------------------------------------------
def uniform_fields(
    cluster: Cluster, value_x: float, value_y: Optional[float] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Return fields with one value on all x bonds and one value on all y bonds.

    ``chi_x`` is indexed ``[y][m]`` and ``chi_y`` is indexed ``[x][m]``.
    If ``value_y`` is omitted, the y bonds use ``value_x``.
    """
    if value_y is None:
        value_y = value_x
    chi_x = np.full((cluster.Ly, cluster.Lx - 1), value_x, dtype=float)
    # For Ly = 1 this array has zero columns, because the cluster has no y bonds.
    chi_y = np.full((cluster.Lx, cluster.Ly - 1), value_y, dtype=float)
    return chi_x, chi_y


def validate_fields(
    cluster: Cluster, chi_x: np.ndarray, chi_y: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, np.ndarray]:
    """Check the shape and type of the fields, and return them as real arrays."""
    # A cluster with one row has no y bonds, so its y fields may be left out.
    if chi_y is None:
        if cluster.Ly != 1:
            raise ValueError("chi_y is required when Ly >= 2")
        chi_y = np.zeros((cluster.Lx, 0))

    # The method uses real mean fields only.
    if np.iscomplexobj(chi_x) or np.iscomplexobj(chi_y):
        raise ValueError("mean fields must be real")

    chi_x = np.asarray(chi_x, dtype=float)
    chi_y = np.asarray(chi_y, dtype=float)

    # One field per interior bond: Lx - 1 bonds per row and Ly - 1 bonds per column.
    expected_x = (cluster.Ly, cluster.Lx - 1)
    expected_y = (cluster.Lx, cluster.Ly - 1)
    if chi_x.shape != expected_x:
        raise ValueError(f"chi_x must have shape {expected_x}, got {chi_x.shape}")
    if chi_y.shape != expected_y:
        raise ValueError(f"chi_y must have shape {expected_y}, got {chi_y.shape}")
    return chi_x, chi_y


class BoundaryFields(NamedTuple):
    """The fields on the bonds that cross the cluster edge."""

    x_left: np.ndarray  # f^{x,L}_y, indexed [y]
    x_right: np.ndarray  # f^{x,R}_y, indexed [y]
    y_bottom: np.ndarray  # f^{y,B}_x, indexed [x]
    y_top: np.ndarray  # f^{y,T}_x, indexed [x]


def boundary_fields(
    cluster: Cluster, chi_x: np.ndarray, chi_y: Optional[np.ndarray] = None
) -> BoundaryFields:
    """Return the fields on the bonds that cross the cluster edge.

    Each boundary field equals the interior field on the opposite edge of the cluster:

        f^{x,L}_y = chi^x_{Lx-2,y}     f^{x,R}_y = chi^x_{0,y}
        f^{y,B}_x = chi^y_{x,Ly-2}     f^{y,T}_x = chi^y_{x,0}
    """
    chi_x, chi_y = validate_fields(cluster, chi_x, chi_y)

    # chi_x[:, m] collects bond m of every row.
    x_left = chi_x[:, cluster.Lx - 2].copy()
    x_right = chi_x[:, 0].copy()

    # chi_y[:, m] collects bond m of every column. With one row there are no y boundaries.
    if cluster.Ly >= 2:
        y_bottom = chi_y[:, cluster.Ly - 2].copy()
        y_top = chi_y[:, 0].copy()
    else:
        y_bottom = np.zeros(0)
        y_top = np.zeros(0)
    return BoundaryFields(x_left, x_right, y_bottom, y_top)


# ---------------------------------------------------------------------------------------
# Elementary operators on the basis
# ---------------------------------------------------------------------------------------
def _move_matrix(basis: Basis, delta: np.ndarray, amplitudes: np.ndarray) -> sparse.csr_matrix:
    """Build the matrix of an operator that changes every state by the same ``delta``.

    ``amplitudes[j]`` is the matrix element from state ``j`` to the configuration
    ``configs[j] + delta``. Moves that leave the basis are dropped, which implements the
    projection ``P O P`` onto the basis.
    """
    # Only states with a nonzero amplitude can produce anything.
    sources = np.flatnonzero(amplitudes > 0)
    # Find each target in the basis. ``index_of`` returns -1 for a forbidden target.
    targets = basis.index_of(basis.configs[sources] + delta)
    allowed = targets >= 0

    dimension = basis.dimension
    matrix = sparse.csr_matrix(
        (amplitudes[sources[allowed]], (targets[allowed], sources[allowed])),
        shape=(dimension, dimension),
        dtype=float,
    )
    matrix.sort_indices()
    return matrix


def bond_operator(basis: Basis, to_site: int, from_site: int) -> sparse.csr_matrix:
    """Return the matrix of ``b^dagger_to b_from``.

    Moving one boson gives the element ``sqrt((n_to + 1) * n_from)``.
    """
    n_to = basis.configs[:, to_site].astype(np.int64)
    n_from = basis.configs[:, from_site].astype(np.int64)
    amplitudes = np.sqrt(((n_to + 1) * n_from).astype(float))

    delta = np.zeros(basis.cluster.n_sites, dtype=np.int32)
    delta[to_site] = 1
    delta[from_site] = -1
    return _move_matrix(basis, delta, amplitudes)


def correlated_hop_operator(
    basis: Basis, left: int, center: int, right: int
) -> sparse.csr_matrix:
    """Return the matrix of ``b^dagger_left b_center^2 b^dagger_right``.

    Two bosons leave the center, one to each neighbor. The matrix element is
    ``sqrt((n_left + 1) * (n_right + 1) * n_center * (n_center - 1))``.
    """
    n_left = basis.configs[:, left].astype(np.int64)
    n_center = basis.configs[:, center].astype(np.int64)
    n_right = basis.configs[:, right].astype(np.int64)
    # The integer product is formed first, so that only one square root is rounded.
    product = (n_left + 1) * (n_right + 1) * n_center * (n_center - 1)
    amplitudes = np.sqrt(product.astype(float))

    delta = np.zeros(basis.cluster.n_sites, dtype=np.int32)
    delta[left] = 1
    delta[right] = 1
    delta[center] = -2
    return _move_matrix(basis, delta, amplitudes)


# ---------------------------------------------------------------------------------------
# Effective cluster Hamiltonian
# ---------------------------------------------------------------------------------------
class ClusterOperators:
    """All operators of one basis, and fast assembly of ``H_C[chi]``.

    Attributes
    ----------
    bond_x : list of lists of csr_matrix
        ``bond_x[y][m]`` is the operator ``T^x_{m,y}``.
    bond_y : list of lists of csr_matrix
        ``bond_y[x][m]`` is the operator ``T^y_{x,m}``.
    intra_hopping : csr_matrix
        Sum of all intra-cluster hops and their Hermitian conjugates, without the ``-J``.
    interaction_diagonal : ndarray
        ``sum_s n_s (n_s - 1) / 2`` of each state, without the ``U``.
    """

    def __init__(self, basis: Basis) -> None:
        self.basis = basis
        self.cluster = basis.cluster

        # Block 1: the bond operators and the hops inside the cluster.
        self.bond_x, self.bond_y = self._build_bonds()
        self.intra_hopping = self._build_intra_hopping()
        occupations = basis.configs.astype(np.int64)
        self.interaction_diagonal = 0.5 * (occupations * (occupations - 1)).sum(axis=1)

        # Block 2: fix the sparsity pattern of H_C once.
        self._build_pattern()

    def _build_bonds(self) -> Tuple[list, list]:
        """Build ``T^x_{m,y}`` and ``T^y_{x,m}`` on every interior bond."""
        cluster = self.cluster
        Lx, Ly = cluster.Lx, cluster.Ly

        # T^x_{m,y} = b^dagger_{m,y} b_{m+1,y}: one boson moves from x = m + 1 to x = m.
        bond_x = [
            [
                bond_operator(self.basis, cluster.site(m, y), cluster.site(m + 1, y))
                for m in range(Lx - 1)
            ]
            for y in range(Ly)
        ]
        # T^y_{x,m} = b^dagger_{x,m} b_{x,m+1}: one boson moves from y = m + 1 to y = m.
        bond_y = [
            [
                bond_operator(self.basis, cluster.site(x, m), cluster.site(x, m + 1))
                for m in range(Ly - 1)
            ]
            for x in range(Lx)
        ]
        return bond_x, bond_y

    def _build_intra_hopping(self) -> sparse.csr_matrix:
        """Sum the three-site hops that lie fully inside the cluster."""
        cluster = self.cluster
        Lx, Ly = cluster.Lx, cluster.Ly

        # List every (left, center, right) triple. The center must have a neighbor on both
        # sides, so c runs from 1 to L - 2 along each row and each column.
        triples = [
            (cluster.site(c - 1, y), cluster.site(c, y), cluster.site(c + 1, y))
            for y in range(Ly)
            for c in range(1, Lx - 1)
        ]
        triples += [
            (cluster.site(x, c - 1), cluster.site(x, c), cluster.site(x, c + 1))
            for x in range(Lx)
            for c in range(1, Ly - 1)
        ]

        # Add each hop and its Hermitian conjugate. The matrices are real, so H.c. = transpose.
        dimension = self.basis.dimension
        total = sparse.csr_matrix((dimension, dimension), dtype=float)
        for left, center, right in triples:
            hop = correlated_hop_operator(self.basis, left, center, right)
            total = total + hop + hop.T
        total = sparse.csr_matrix(total)
        total.sort_indices()
        return total

    def _edge_bonds(self) -> Dict[Tuple[str, int, int], sparse.csr_matrix]:
        """Collect the bonds that carry boundary terms, keyed by ``(direction, line, m)``.

        These are the first and last bond of each row and column. For ``Lx = 2`` or ``Ly = 2``
        the two are the same bond, and the dictionary keeps a single entry.
        """
        Lx, Ly = self.cluster.Lx, self.cluster.Ly
        edges: Dict[Tuple[str, int, int], sparse.csr_matrix] = {}
        for y in range(Ly):
            for m in (0, Lx - 2):
                edges[("x", y, m)] = self.bond_x[y][m]
        if Ly >= 2:
            for x in range(Lx):
                for m in (0, Ly - 2):
                    edges[("y", x, m)] = self.bond_y[x][m]
        return edges

    def _build_pattern(self) -> None:
        """Merge all terms of ``H_C`` into one fixed sparse pattern.

        The positions of the nonzero elements do not depend on the fields. Each term therefore
        records where its values go, and ``hamiltonian`` only adds the scaled values.
        """
        dimension = self.basis.dimension
        # An element (row, column) is encoded as the single integer row * scale + column.
        scale = max(dimension, 1)

        # Step 1: encode the elements of each term.
        diagonal_keys = np.arange(dimension, dtype=np.int64) * (scale + 1)

        intra = self.intra_hopping.tocoo()
        intra_keys = intra.row.astype(np.int64) * scale + intra.col

        # Each edge term is T + T^dagger, so every element of T also appears transposed.
        edge_entries = {}
        for key, bond in self._edge_bonds().items():
            coo = bond.tocoo()
            rows = np.concatenate([coo.row, coo.col]).astype(np.int64)
            columns = np.concatenate([coo.col, coo.row]).astype(np.int64)
            values = np.concatenate([coo.data, coo.data])
            edge_entries[key] = (rows * scale + columns, values)

        # Step 2: the sorted, unique keys are the elements of the merged pattern, row by row.
        all_keys = np.unique(
            np.concatenate(
                [diagonal_keys, intra_keys] + [keys for keys, _ in edge_entries.values()]
            )
        )

        # Step 3: convert the merged pattern to the compressed sparse row arrays.
        pattern_rows = all_keys // scale
        self._indices = (all_keys % scale).astype(np.int32)
        self._indptr = np.zeros(dimension + 1, dtype=np.int32)
        self._indptr[1:] = np.cumsum(np.bincount(pattern_rows, minlength=dimension))
        self._pattern_size = all_keys.size

        # Step 4: record where the values of each term go in the merged data array.
        self._diagonal_positions = np.searchsorted(all_keys, diagonal_keys)
        self._intra_positions = np.searchsorted(all_keys, intra_keys)
        self._intra_values = intra.data
        self._edge_terms = {
            key: (np.searchsorted(all_keys, keys), values)
            for key, (keys, values) in edge_entries.items()
        }

    def _add_edge_term(
        self, data: np.ndarray, key: Tuple[str, int, int], coefficient: float
    ) -> None:
        """Add ``coefficient * (T + T^dagger)`` of one edge bond to the merged data array."""
        positions, values = self._edge_terms[key]
        data[positions] += coefficient * values

    def hamiltonian(
        self,
        J: float,
        U: float,
        chi_x: np.ndarray,
        chi_y: Optional[np.ndarray] = None,
        mu: float = 0.0,
    ) -> sparse.csr_matrix:
        """Return the real symmetric matrix ``H_C[chi]``."""
        # The model is defined for J >= 0 and U > 0.
        if J < 0:
            raise ValueError(f"J must be non-negative, got {J}")
        if U <= 0:
            raise ValueError(f"U must be positive, got {U}")

        fields = boundary_fields(self.cluster, chi_x, chi_y)
        Lx, Ly = self.cluster.Lx, self.cluster.Ly
        data = np.zeros(self._pattern_size)

        # On-site part. The total number operator equals N in this basis.
        data[self._diagonal_positions] += U * self.interaction_diagonal - mu * self.basis.N

        # Intra-cluster correlated hopping.
        data[self._intra_positions] -= J * self._intra_values

        # Boundary terms along x. For Lx = 2, m = 0 and m = Lx - 2 are the same bond, so both
        # boundary terms are added to it.
        for y in range(Ly):
            self._add_edge_term(data, ("x", y, 0), -J * fields.x_left[y])
            self._add_edge_term(data, ("x", y, Lx - 2), -J * fields.x_right[y])

        # Boundary terms along y, which exist only when the cluster has at least two rows.
        if Ly >= 2:
            for x in range(Lx):
                self._add_edge_term(data, ("y", x, 0), -J * fields.y_bottom[x])
                self._add_edge_term(data, ("y", x, Ly - 2), -J * fields.y_top[x])

        dimension = self.basis.dimension
        return sparse.csr_matrix(
            (data, self._indices, self._indptr), shape=(dimension, dimension), copy=False
        )
