"""Values derived from the sector energies and from a scan in ``J``.

They need no new runs: they are computed from the energies ``E_N`` of the sectors at one
``J``, or from the selected sectors along a scan in ``J`` at one ``mu``.

**Steps of the particle number.** At one ``J``, the selected sector at chemical potential
``mu`` minimizes ``E_N - mu N``. As ``mu`` grows, the selected ``N`` rises in steps. The
selected sector ``N*`` at ``mu*`` stays selected on a plateau ``mu_minus < mu < mu_plus``:

* ``mu_plus = min over N > N* of (E_N - E_N*) / (N - N*)``, and ``N_above`` is the sector
  selected just above ``mu_plus``.
* ``mu_minus = max over N < N* of (E_N* - E_N) / (N* - N)``, and ``N_below`` is the sector
  selected just below ``mu_minus``.

Usually ``N_above = N* + 1`` and ``N_below = N* - 1``. A sector that is never selected, for
example when ``N`` jumps from 12 to 14, is skipped by these formulas.

**Compressibility, main form.** A centred difference
``kappa = [N(mu* + dmu) - N(mu* - dmu)] / (N_s * 2 dmu)``, with the half-width ``dmu`` grown
until the selected ``N`` differs from ``N*`` on both sides of ``mu*``. So
``dmu = max(mu* - mu_minus, mu_plus - mu*)``, and the end of the window that sets ``dmu``
lies just past its step. The other end can pass more than one step. The window always holds
the two steps that bound the plateau. With equally spaced steps, this form therefore equals
the plateau form below when ``mu*`` lies at an edge of its plateau, and twice the plateau
form when ``mu*`` lies at the middle.

**Compressibility, plateau form.** ``kappa_plateau = (N_above - N_below) / (2 N_s (mu_plus -
mu_minus))``. When both neighbouring steps change ``N`` by one, this is
``1 / (N_s (mu_plus - mu_minus))``: one particle per plateau width, per site.

**Edges of the computed range.** A sector outside the computed ``N`` values could be selected
in place of the lowest or highest computed sector. A value that depends on the lowest or
highest computed sector is therefore left as ``None``, unless that sector is ``N = 0`` or
``N = nmax * N_s``, beyond which there is nothing. Failed sectors are left out, as in the
selection itself.

**Charge gap.** ``Delta_c(N) = E_{N+1} + E_{N-1} - 2 E_N``, from the self-consistent energies
at ``mu = 0``: the cost of adding one particle minus the cost of removing one. It uses the
sectors ``N +- 1`` only, and is ``None`` if either was not computed or failed. It equals the
plateau width ``mu_plus - mu_minus`` when the sectors beyond the plateau are ``N +- 1``. It is
larger when adding or removing several particles at once costs less per particle.

**Onset of the bond field along J.** For one ``mu``, the last ``J`` at which ``chi_mean_abs``
is at or below a threshold, and the first ``J`` above it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Sequence, Tuple

# Slopes or energies this close to each other, in units of U, are treated as equal. It is the
# tie tolerance of the sector selection.
_TOLERANCE = 1e-10

# Default threshold on chi_mean_abs for the onset of the bond field. A run whose fields decay
# to zero stops with chi_mean_abs near its convergence limit eps_chi = 1e-8, far below this.
DEFAULT_CHI_THRESHOLD = 1e-6


# ---------------------------------------------------------------------------------------
# Steps of the particle number and the compressibility
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Staircase:
    """The plateau of the selected sector at one ``(J, mu)``, and the compressibility there.

    Every value that cannot be determined from the computed sectors is ``None``.
    """

    mu: float
    N_best: int
    mu_minus: Optional[float] = None  # Lower edge of the plateau of N_best.
    mu_plus: Optional[float] = None  # Upper edge of the plateau of N_best.
    N_below: Optional[int] = None  # Sector selected just below mu_minus.
    N_above: Optional[int] = None  # Sector selected just above mu_plus.
    kappa: Optional[float] = None  # Main form: centred difference over the window.
    delta_mu: Optional[float] = None  # Half-width of that window.
    N_window_low: Optional[int] = None  # Sector selected just outside the window, below.
    N_window_high: Optional[int] = None  # Sector selected just outside the window, above.
    kappa_plateau: Optional[float] = None  # Plateau form.


def _selected_just_beyond(energies: Dict[int, float], mu: float, above: bool, U: float) -> int:
    """Return the sector selected just above (or just below) the chemical potential ``mu``.

    At a step, two sectors have the same ``E_N - mu N``. Just above the step the larger one is
    selected, and just below it the smaller one.
    """
    values = {N: E - mu * N for N, E in energies.items()}
    lowest = min(values.values())
    candidates = [N for N, value in values.items() if value <= lowest + _TOLERANCE * U]
    return max(candidates) if above else min(candidates)


def _neighbour(
    energies: Dict[int, float], N_best: int, above: bool, U: float
) -> Tuple[Optional[float], Optional[int]]:
    """Return the edge of the plateau of ``N_best`` on one side, and the sector beyond it.

    Above: the smallest slope to a larger ``N``; among sectors with that slope (within the
    tolerance), the largest ``N`` is selected just beyond the edge. Below: the largest slope
    to a smaller ``N``; among those, the smallest ``N``.
    """
    E_best = energies[N_best]
    slopes = {
        N: (E - E_best) / (N - N_best)
        for N, E in energies.items()
        if (N > N_best if above else N < N_best)
    }
    if not slopes:
        return None, None  # No computed sector on this side.

    edge = min(slopes.values()) if above else max(slopes.values())
    if above:
        candidates = [N for N, slope in slopes.items() if slope <= edge + _TOLERANCE * U]
        return edge, max(candidates)
    candidates = [N for N, slope in slopes.items() if slope >= edge - _TOLERANCE * U]
    return edge, min(candidates)


def staircase(
    energies: Dict[int, float],
    mu: float,
    N_best: int,
    n_sites: int,
    capacity: int,
    U: float = 1.0,
) -> Staircase:
    """Return the plateau of ``N_best`` at ``mu`` and both forms of the compressibility.

    ``energies`` maps each usable sector ``N`` to ``E_N`` at one ``J``. ``N_best`` is the
    sector selected at ``mu``. ``capacity`` is ``nmax * n_sites``, the largest possible ``N``.
    """
    # Step 1: which sectors can be trusted. The lowest and highest computed sectors could be
    # replaced by sectors outside the computed range, unless they are the physical limits.
    lowest, highest = min(energies), max(energies)

    def trusted(N: Optional[int]) -> bool:
        if N is None:
            return False
        if N == lowest and N != 0:
            return False
        if N == highest and N != capacity:
            return False
        return True

    # Step 2: the edges of the plateau, and the sectors beyond them.
    mu_minus, N_below = _neighbour(energies, N_best, above=False, U=U)
    mu_plus, N_above = _neighbour(energies, N_best, above=True, U=U)
    if not trusted(N_below):
        mu_minus, N_below = None, None
    if not trusted(N_above):
        mu_plus, N_above = None, None
    result = dict(mu=mu, N_best=N_best, mu_minus=mu_minus, mu_plus=mu_plus,
                  N_below=N_below, N_above=N_above)  # fmt: skip
    if mu_minus is None or mu_plus is None:
        return Staircase(**result)

    # Step 3: the plateau form. A plateau of zero width (a sector that is selected at a single
    # mu only, a tie) has no finite value.
    width = mu_plus - mu_minus
    if width > 0:
        result["kappa_plateau"] = (N_above - N_below) / (2 * n_sites * width)

    # Step 4: the main form. The window half-width is set by the farther edge, so that the
    # selected N changes on both sides.
    distance_below, distance_above = mu - mu_minus, mu_plus - mu
    delta_mu = max(distance_below, distance_above)
    if delta_mu <= 0:
        return Staircase(**result)

    # The side that sets the width ends just past its step, so its sector is the neighbour
    # found above. This avoids testing a window end that lies exactly on a step. The other
    # side ends beyond its own edge, and its sector is found by a new selection there. Two
    # distances equal within the tolerance mean that both sides end at their steps.
    if distance_above >= distance_below - _TOLERANCE * U:
        N_high = N_above
    else:
        N_high = _selected_just_beyond(energies, mu + delta_mu, above=True, U=U)
    if distance_below >= distance_above - _TOLERANCE * U:
        N_low = N_below
    else:
        N_low = _selected_just_beyond(energies, mu - delta_mu, above=False, U=U)

    result.update(delta_mu=delta_mu, N_window_low=N_low, N_window_high=N_high)
    if trusted(N_low) and trusted(N_high):
        result["kappa"] = (N_high - N_low) / (n_sites * 2 * delta_mu)
    return Staircase(**result)


def charge_gap(energies: Dict[int, float], N: int) -> Optional[float]:
    """Return ``E_{N+1} + E_{N-1} - 2 E_N``, or ``None`` if one of the three is missing.

    ``energies`` maps each usable sector ``N`` to ``E_N`` at ``mu = 0``, at one ``J``.
    """
    if N not in energies or N + 1 not in energies or N - 1 not in energies:
        return None
    return energies[N + 1] + energies[N - 1] - 2 * energies[N]


# ---------------------------------------------------------------------------------------
# Onset of the bond field along J
# ---------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ChiOnset:
    """Where ``chi_mean_abs`` first rises above a threshold along a scan in ``J`` at one ``mu``.

    ``J_below`` is the last ``J`` before the onset, and ``J_above`` the first ``J`` above the
    threshold. ``J_below`` is ``None`` if the first ``J`` is already above it, and ``J_above``
    is ``None`` if no ``J`` is. The accuracy is set by the spacing of the ``J`` values.
    """

    mu: float
    threshold: float
    J_below: Optional[float] = None
    J_above: Optional[float] = None
    chi_below: Optional[float] = None
    chi_above: Optional[float] = None
    N_below: Optional[int] = None
    N_above: Optional[int] = None


def chi_onset(
    mu: float,
    scan: Sequence[Tuple[float, Optional[float], Optional[int]]],
    threshold: float = DEFAULT_CHI_THRESHOLD,
) -> ChiOnset:
    """Return the first onset of ``chi_mean_abs`` along a scan in ``J`` at one ``mu``.

    ``scan`` holds ``(J, chi_mean_abs, N_best)`` for each ``J``, in any order. Points without
    a value (no converged sector) are skipped, so the onset lies between two ``J`` that
    have values.
    """
    if threshold < 0:
        raise ValueError(f"the threshold must not be negative, got {threshold}")
    points = sorted((J, chi, N) for J, chi, N in scan if chi is not None)

    previous = None
    for J, chi, N in points:
        if chi > threshold:
            if previous is None:
                return ChiOnset(mu, threshold, J_above=J, chi_above=chi, N_above=N)
            return ChiOnset(mu, threshold, previous[0], J, previous[1], chi, previous[2], N)
        previous = (J, chi, N)

    # No J above the threshold: report the last J that was examined.
    if previous is None:
        return ChiOnset(mu, threshold)
    return ChiOnset(mu, threshold, J_below=previous[0], chi_below=previous[1], N_below=previous[2])
