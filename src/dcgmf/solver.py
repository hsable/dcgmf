"""Ground states of the cluster Hamiltonian, including degenerate ones.

The solver works in three stages:

1. **Find blocks.** Occupation states linked by a chain of nonzero matrix elements form one
   block. At a typical point the whole sector is one block. Several blocks appear only at
   special points, for example at ``J = 0``, where every occupation state is its own block.
2. **Solve each block.** The lowest state of each block is found on its own, so states from
   different blocks are never mixed. This is what keeps degenerate ground states well defined.
   A plain Lanczos run on the full matrix would instead return a mixture that depends on its
   start vector.
3. **Collect the ground states.** The lowest state of every block that reaches the overall
   lowest energy is a ground state.

Each block is solved by the cheapest suitable method:

=================  ==========================================================
Block size         Method
=================  ==========================================================
1 state            The diagonal matrix element is the energy
Up to 100 states   Dense symmetric solver (LAPACK)
Above 100 states   ARPACK, through repeated matrix-vector products (``eigsh``)
=================  ==========================================================

``final_check`` adds the more expensive checks that are needed only once, after convergence.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import ArpackError, LinearOperator, eigsh

# In units of U: energies closer than this count as degenerate.
DEGENERACY_TOLERANCE = 1e-9

# In units of U: matrix elements up to this size do not connect two states. Ignored elements
# add to the eigenvector residual, so this value is kept well below RESIDUAL_LIMIT, even when
# one state has many ignored elements.
CONNECTION_TOLERANCE = 1e-10

# Blocks up to this size use the dense solver.
DENSE_BLOCK_LIMIT = 100

# The eigenvector residual must not exceed this limit times max(U, 1).
RESIDUAL_LIMIT = 1e-9

# Relative accuracy requested from ARPACK.
_ARPACK_TOLERANCE = 1e-12
# Lanczos subspace sizes (ARPACK's ncv). Larger ones are tried only if a smaller one fails.
_ARPACK_SUBSPACES = (20, 40, 80)
# Largest number of ARPACK restarts for one subspace size.
_ARPACK_RESTARTS = 5000
# A warm-start vector with a norm below this value carries no useful information.
_EMPTY_GUESS_NORM = 1e-8


class EigensolverError(RuntimeError):
    """ARPACK did not converge, even with the largest subspace."""


# ---------------------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class GroundState:
    """One ground state, stored only on the basis states of its block."""

    energy: float
    indices: np.ndarray  # Basis states of the block, in ascending order.
    amplitudes: np.ndarray  # Normalized amplitudes on those basis states.

    def vector(self, dimension: int) -> np.ndarray:
        """Return the state as a full vector of the given dimension."""
        full = np.zeros(dimension)
        full[self.indices] = self.amplitudes
        return full


@dataclass(frozen=True)
class GroundManifold:
    """All ground states of one Hamiltonian."""

    energy: float  # Overall lowest energy.
    states: Tuple[GroundState, ...]  # One state per block that reaches that energy.
    n_blocks: int  # Number of disconnected blocks of the matrix.
    next_block_energy: Optional[float]  # Lowest energy among all other blocks.

    @property
    def degeneracy(self) -> int:
        """Number of degenerate ground states."""
        return len(self.states)


@dataclass(frozen=True)
class FinalCheck:
    """Checks made once on the last Hamiltonian of a run."""

    gap: Optional[float]  # Two lowest eigenvalues, with multiplicity. None for one state.
    residual: float  # Largest value of ||H v - E v|| over the ground states.
    residual_ok: bool  # True if the residual is within RESIDUAL_LIMIT.
    unique_lowest: bool  # True if no ground block has two equal lowest states.


@dataclass(frozen=True)
class BlockStructure:
    """How the basis states split into disconnected blocks."""

    n_blocks: int
    singletons: np.ndarray  # Basis states that form a block on their own.
    blocks: Tuple[np.ndarray, ...]  # Basis states of each block with two or more states.


# ---------------------------------------------------------------------------------------
# Finding the disconnected blocks
# ---------------------------------------------------------------------------------------
def _build_blocks(H: sparse.csr_matrix, connected: np.ndarray) -> BlockStructure:
    """Group the basis states, given which stored elements of ``H`` connect two states."""
    dimension = H.shape[0]

    # Step 1: build a graph with one node per basis state and one edge per connecting element.
    # ``kept_before[p]`` counts the connecting elements stored before position p.
    kept_before = np.concatenate([[0], np.cumsum(connected)])
    graph = sparse.csr_matrix(
        (np.ones(int(connected.sum())), H.indices[connected], kept_before[H.indptr]),
        shape=(dimension, dimension),
    )

    # Step 2: each connected component of the graph is one block.
    n_blocks, labels = connected_components(graph, directed=False)
    sizes = np.bincount(labels, minlength=n_blocks)

    # Step 3: keep one-state blocks in a single array. At J = 0 every state is its own block,
    # so a separate Python object for each one would be slow.
    is_single = sizes[labels] == 1
    singletons = np.flatnonzero(is_single)

    # Step 4: list the basis states of each larger block, in ascending order.
    others = np.flatnonzero(~is_single)
    ordered = others[np.argsort(labels[others], kind="stable")]
    large_sizes = sizes[sizes > 1]
    blocks = tuple(np.split(ordered, np.cumsum(large_sizes)[:-1])) if large_sizes.size else ()
    return BlockStructure(n_blocks, singletons, blocks)


def find_blocks(H: sparse.csr_matrix, tolerance: float) -> BlockStructure:
    """Return the blocks of ``H``. Elements of size ``tolerance`` or smaller do not connect."""
    H = sparse.csr_matrix(H)
    rows = np.repeat(np.arange(H.shape[0]), np.diff(H.indptr))
    return _build_blocks(H, (rows != H.indices) & (np.abs(H.data) > tolerance))


# ---------------------------------------------------------------------------------------
# ARPACK
# ---------------------------------------------------------------------------------------
def _arpack_lowest(operator, start: np.ndarray) -> Tuple[float, np.ndarray]:
    """Return the lowest eigenvalue and eigenvector of a real symmetric operator."""
    dimension = operator.shape[0]
    for subspace in _ARPACK_SUBSPACES:
        try:
            values, vectors = eigsh(
                operator,
                k=1,
                which="SA",  # Smallest algebraic eigenvalue.
                v0=start,
                ncv=min(subspace, dimension),
                tol=_ARPACK_TOLERANCE,
                maxiter=_ARPACK_RESTARTS,
            )
        except ArpackError:
            # Try again with a larger subspace.
            continue
        return float(values[0]), vectors[:, 0]
    raise EigensolverError(
        f"ARPACK did not converge for a block of {dimension} states "
        f"with subspace sizes {_ARPACK_SUBSPACES}"
    )


# ---------------------------------------------------------------------------------------
# The solver
# ---------------------------------------------------------------------------------------
class GroundStateSolver:
    """Find the ground states of successive Hamiltonians of one self-consistent run.

    One solver should be used for one run, because it remembers two things between calls:

    * the block structure, which is reused while the connections stay the same;
    * the previous lowest states, which are good starting vectors for ARPACK.
    """

    def __init__(self, U: float, seed: int = 0, dense_limit: int = DENSE_BLOCK_LIMIT) -> None:
        if U <= 0:
            raise ValueError(f"U must be positive, got {U}")
        self.U = U
        self.seed = seed
        self.dense_limit = dense_limit
        self.tolerance = DEGENERACY_TOLERANCE * U
        self.connection_tolerance = CONNECTION_TOLERANCE * U

        # Remembered sparsity pattern and block structure.
        self._indptr: Optional[np.ndarray] = None
        self._indices: Optional[np.ndarray] = None
        self._off_diagonal: Optional[np.ndarray] = None
        self._connected: Optional[np.ndarray] = None
        self.structure: Optional[BlockStructure] = None
        # Remembered lowest states, used as ARPACK starting vectors.
        self._guess: Optional[np.ndarray] = None

    def _uses_dense_solver(self, size: int) -> bool:
        """Return True if a block of this size goes to the dense solver."""
        # ARPACK needs a matrix that is larger than the states it computes.
        return size <= max(self.dense_limit, 3)

    def _update_blocks(self, H: sparse.csr_matrix) -> BlockStructure:
        """Return the block structure of ``H``, reusing the previous one if it still applies."""
        # Step 1: if the stored positions changed, forget everything derived from them.
        same_positions = (
            self._indptr is not None
            and np.array_equal(H.indptr, self._indptr)
            and np.array_equal(H.indices, self._indices)
        )
        if not same_positions:
            self._indptr = H.indptr.copy()
            self._indices = H.indices.copy()
            rows = np.repeat(np.arange(H.shape[0]), np.diff(H.indptr))
            self._off_diagonal = rows != H.indices
            self._connected = None

        # Step 2: find which elements connect two states for the current fields.
        connected = self._off_diagonal & (np.abs(H.data) > self.connection_tolerance)

        # Step 3: search for blocks only if the connections changed.
        if self._connected is None or not np.array_equal(connected, self._connected):
            self._connected = connected
            self.structure = _build_blocks(H, connected)
        return self.structure

    def _start_vector(self, indices: np.ndarray) -> np.ndarray:
        """Return the ARPACK starting vector of one block."""
        # The previous lowest state of this block is the best available guess.
        guess = self._guess[indices]
        if np.linalg.norm(guess) > _EMPTY_GUESS_NORM:
            return guess
        # Otherwise use a random vector. Tying its seed to the block keeps results reproducible.
        rng = np.random.default_rng([self.seed, int(indices[0])])
        return rng.standard_normal(indices.size)

    @staticmethod
    def _block_matrix(H: sparse.csr_matrix, indices: np.ndarray) -> sparse.csr_matrix:
        """Return the part of ``H`` inside one block."""
        # At a typical point the block is the whole matrix, and no extraction is needed.
        return H if indices.size == H.shape[0] else H[indices][:, indices]

    def _lowest_of_block(
        self, H: sparse.csr_matrix, indices: np.ndarray
    ) -> Tuple[float, np.ndarray]:
        """Return the lowest energy and normalized amplitudes of one block."""
        matrix = self._block_matrix(H, indices)
        if self._uses_dense_solver(indices.size):
            values, vectors = linalg.eigh(matrix.toarray(), subset_by_index=[0, 0])
            return float(values[0]), vectors[:, 0]

        energy, amplitudes = _arpack_lowest(matrix, self._start_vector(indices))
        self._guess[indices] = amplitudes
        return energy, amplitudes

    def solve(self, H: sparse.csr_matrix) -> GroundManifold:
        """Return all ground states of the real symmetric matrix ``H``."""
        dimension = H.shape[0]
        if dimension == 0:
            raise ValueError("cannot solve an empty matrix")
        if self._guess is None or self._guess.size != dimension:
            self._guess = np.zeros(dimension)

        structure = self._update_blocks(H)

        # Step 1: find the lowest state of every block with two or more basis states.
        solved = [(*self._lowest_of_block(H, indices), indices) for indices in structure.blocks]

        # Step 2: the energy of a one-state block is its diagonal element.
        single_energies = H.diagonal()[structure.singletons]

        # Step 3: find the overall lowest energy.
        lows: List[float] = [energy for energy, _, _ in solved]
        if single_energies.size:
            lows.append(float(single_energies.min()))
        lowest = min(lows)
        cutoff = lowest + self.tolerance

        # Step 4: every block that reaches the lowest energy contributes one ground state.
        states = [
            GroundState(energy, indices, amplitudes)
            for energy, amplitudes, indices in solved
            if energy < cutoff
        ]
        for position in np.flatnonzero(single_energies < cutoff):
            states.append(
                GroundState(
                    float(single_energies[position]),
                    structure.singletons[position : position + 1],
                    np.ones(1),
                )
            )
        # Order the states by their first basis state, so that the order is reproducible.
        states.sort(key=lambda state: int(state.indices[0]))

        # Step 5: record the lowest energy of the remaining blocks, which final_check needs.
        above = [energy for energy, _, _ in solved if energy >= cutoff]
        higher_singles = single_energies[single_energies >= cutoff]
        if higher_singles.size:
            above.append(float(higher_singles.min()))
        next_block_energy = min(above) if above else None

        return GroundManifold(lowest, tuple(states), structure.n_blocks, next_block_energy)

    def _second_level(self, H: sparse.csr_matrix, state: GroundState) -> float:
        """Return the second-lowest eigenvalue of the block that holds ``state``."""
        matrix = self._block_matrix(H, state.indices)
        if self._uses_dense_solver(state.indices.size):
            return float(linalg.eigvalsh(matrix.toarray())[1])

        # Deflation: lift the known state above the whole spectrum of the block, so that the
        # next state becomes the lowest one. The largest absolute row sum bounds every
        # eigenvalue (Gershgorin theorem), so this shift is large enough.
        known = state.amplitudes
        bound = float(np.asarray(abs(matrix).sum(axis=1)).max())
        shift = 2.0 * bound + 1.0

        def deflated(vector: np.ndarray) -> np.ndarray:
            return matrix @ vector + shift * known * (known @ vector)

        operator = LinearOperator(matrix.shape, matvec=deflated, dtype=float)

        # Start from a random vector with no overlap with the known state.
        rng = np.random.default_rng([self.seed, int(state.indices[0]), 1])
        start = rng.standard_normal(state.indices.size)
        start -= known * (known @ start)
        return _arpack_lowest(operator, start)[0]

    def final_check(self, H: sparse.csr_matrix, manifold: GroundManifold) -> FinalCheck:
        """Compute the gap and verify the ground states of the last Hamiltonian of a run."""
        dimension = H.shape[0]

        # Check 1: every ground state must satisfy the eigenvalue equation.
        residual = 0.0
        for state in manifold.states:
            vector = state.vector(dimension)
            residual = max(residual, float(np.linalg.norm(H @ vector - state.energy * vector)))

        # Check 2: each ground block must have one lowest state. If it has two, the rule has
        # no unique choice. Collect every low-lying level to obtain the gap as well.
        levels = [state.energy for state in manifold.states]
        unique_lowest = True
        for state in manifold.states:
            if state.indices.size > 1:
                second = self._second_level(H, state)
                levels.append(second)
                unique_lowest = unique_lowest and second - state.energy >= self.tolerance
        if manifold.next_block_energy is not None:
            levels.append(manifold.next_block_energy)

        # The gap is the difference of the two lowest levels, counted with multiplicity.
        levels.sort()
        gap = levels[1] - levels[0] if len(levels) >= 2 else None

        residual_ok = residual <= RESIDUAL_LIMIT * max(self.U, 1.0)
        return FinalCheck(gap, residual, residual_ok, unique_lowest)
