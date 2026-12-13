"""Zero-dependency OpenSkill (Weng-Lin Plackett-Luce) multiplayer rating model.

Designed for 4-player (Yonma) and 3-player (Sanma) Riichi Mahjong free-for-all ladders:
- Standard OpenSkill defaults: ``mu_0 = 25.0``, ``sigma_0 = 25 / 3``, ``beta = sigma_0 / 2``,
  ``tau = sigma_0 / 100``, ``kappa = 1e-4``, conservative ``ordinal = mu - 3 * sigma``.
- Handles exact tie-breaking by averaging Plackett-Luce updates over all consistent strict
  orderings within tie groups (<= 24 permutations for 4P / <= 6 for 3P), guaranteeing strict
  symmetry and zero-sum mean updates on equal-rated tied finishes while remaining byte-for-byte
  identical to standard OpenSkill Plackett-Luce on all untied rankings.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations, product
import math
from typing import Sequence


MU_DEFAULT: float = 25.0
SIGMA_DEFAULT: float = 25.0 / 3.0
BETA_DEFAULT: float = SIGMA_DEFAULT / 2.0
TAU_DEFAULT: float = SIGMA_DEFAULT / 100.0
KAPPA_DEFAULT: float = 1e-4
Z_DEFAULT: float = 3.0
MAX_EXACT_TIE_GROUP_SIZE: int = 6
MAX_EXACT_TIE_ORDERS: int = 720

# Calibrated low-variance default for pinned benchmark anchor bots (mu=25.0, sigma=2.5 -> ordinal=17.5).
ANCHOR_PINNED_MU: float = 25.0
ANCHOR_PINNED_SIGMA: float = 2.5


@dataclass(frozen=True)
class OpenSkillRating:
    mu: float = MU_DEFAULT
    sigma: float = SIGMA_DEFAULT

    @property
    def ordinal(self) -> float:
        return self.mu - Z_DEFAULT * self.sigma


def ordinal(mu: float, sigma: float, z: float = Z_DEFAULT) -> float:
    """Conservative OpenSkill rating estimate ``mu - z * sigma`` (default ``z = 3``)."""
    return float(mu) - float(z) * float(sigma)


def _logaddexp(a: float, b: float) -> float:
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    if a >= b:
        return a + math.log1p(math.exp(b - a))
    return b + math.log1p(math.exp(a - b))


def _plackett_luce_strict(
    mus: Sequence[float],
    variances: Sequence[float],
    order: Sequence[int],
    *,
    c: float,
) -> tuple[list[float], list[float]]:
    """Compute Plackett-Luce ``(omega, delta)`` for a single strict ranking ``order``
    where ``order[0]`` is 1st place and ``order[-1]`` is last place.
    """
    if not math.isfinite(c) or c <= 0.0:
        raise ValueError(f"scale parameter c must be finite and > 0, got {c!r}")
    k = len(order)
    if k == 0:
        return [], []
    scaled = [mus[i] / c for i in range(k)]

    # Suffix log-sums L_pos = log(sum_{p >= pos} exp(mu[order[p]] / c)) via log-sum-exp
    suffix_log_sums = [0.0] * k
    acc = -math.inf
    for pos in range(k - 1, -1, -1):
        acc = _logaddexp(acc, scaled[order[pos]])
        suffix_log_sums[pos] = acc

    omegas = [0.0] * k
    deltas = [0.0] * k
    for pos_i, i in enumerate(order):
        v_i = variances[i]
        gamma_i = math.sqrt(v_i) / c
        s_i = scaled[i]
        omega_sum = 0.0
        delta_sum = 0.0
        for pos_q in range(pos_i + 1):
            diff = s_i - suffix_log_sums[pos_q]
            p_iq = 1.0 if diff >= 0.0 else math.exp(diff)
            omega_sum += (1.0 if pos_q == pos_i else 0.0) - p_iq
            delta_sum += p_iq * (1.0 - p_iq)
        omegas[i] = (v_i / c) * omega_sum
        deltas[i] = gamma_i * (v_i / (c * c)) * delta_sum
    return omegas, deltas


def _consistent_orders(ranks: Sequence[int]) -> list[tuple[int, ...]]:
    """Enumerate all strict player-index orderings consistent with 1-based ``ranks`` (ties allowed)."""
    groups: dict[int, list[int]] = {}
    for idx, rk in enumerate(ranks):
        groups.setdefault(int(rk), []).append(idx)
    sorted_groups = [groups[r] for r in sorted(groups.keys())]
    total_orders = 1
    for g in sorted_groups:
        if len(g) > MAX_EXACT_TIE_GROUP_SIZE:
            raise ValueError(
                f"tie group size {len(g)} exceeds exact enumeration limit {MAX_EXACT_TIE_GROUP_SIZE}"
            )
        total_orders *= math.factorial(len(g))
        if total_orders > MAX_EXACT_TIE_ORDERS:
            raise ValueError(
                f"tie permutation count exceeds exact enumeration limit {MAX_EXACT_TIE_ORDERS}"
            )
    # For Mahjong (3 or 4 players), product of group permutations has size at most 24.
    group_perms = [list(permutations(g)) for g in sorted_groups]
    orders: list[tuple[int, ...]] = []
    for combo in product(*group_perms):
        flat: list[int] = []
        for seg in combo:
            flat.extend(seg)
        orders.append(tuple(flat))
    return orders


def rate_ffa(
    ratings: Sequence[OpenSkillRating],
    ranks_1based: Sequence[int],
    *,
    pinned: Sequence[bool] | None = None,
    beta: float = BETA_DEFAULT,
    tau: float = TAU_DEFAULT,
    kappa: float = KAPPA_DEFAULT,
    prevent_sigma_increase: bool = True,
) -> list[OpenSkillRating]:
    """Update Free-For-All OpenSkill (Plackett-Luce) ratings after one finished match.

    Parameters
    ----------
    ratings:
        Pre-match ``OpenSkillRating(mu, sigma)`` for each seat ``0..N-1``.
    ranks_1based:
        1-based placement for each seat (lower is better; equal values represent ties,
        e.g. ``[1, 2, 2, 4]`` or ``[1, 1, 1, 1]``).
    pinned:
        Optional per-seat boolean flags; pinned anchor bots still participate in the
        opponent strength context ``c`` and likelihood denominators, but their stored
        ``(mu, sigma)`` remain unchanged.
    """
    k = len(ratings)
    if k == 0:
        return []
    if len(ranks_1based) != k:
        raise ValueError(f"ranks length {len(ranks_1based)} != ratings length {k}")
    pin_flags = list(pinned) if pinned is not None else [False] * k
    if len(pin_flags) != k:
        raise ValueError(f"pinned length {len(pin_flags)} != ratings length {k}")

    if not math.isfinite(beta) or beta < 0.0:
        raise ValueError(f"beta must be finite and >= 0, got {beta!r}")
    if not math.isfinite(tau) or tau < 0.0:
        raise ValueError(f"tau must be finite and >= 0, got {tau!r}")
    if not math.isfinite(kappa) or kappa <= 0.0:
        raise ValueError(f"kappa must be finite and > 0, got {kappa!r}")

    mus: list[float] = []
    sigmas: list[float] = []
    for i, r in enumerate(ratings):
        mu = float(r.mu)
        sigma = float(r.sigma)
        if not math.isfinite(mu):
            raise ValueError(f"rating[{i}].mu must be finite, got {r.mu!r}")
        if not math.isfinite(sigma) or sigma <= 0.0:
            raise ValueError(f"rating[{i}].sigma must be finite and > 0, got {r.sigma!r}")
        mus.append(mu)
        sigmas.append(sigma)
    # Add skill dynamics tau^2 to non-pinned players' variance prior to update
    tau_sq = tau * tau
    variances = [
        (sigmas[i] ** 2) if pin_flags[i] else (sigmas[i] ** 2 + tau_sq)
        for i in range(k)
    ]
    beta_sq = beta * beta
    c = math.sqrt(sum(v + beta_sq for v in variances))
    if not math.isfinite(c) or c <= 0.0:
        raise ValueError(f"scale parameter c must be finite and > 0, got {c!r}")

    orders = _consistent_orders(ranks_1based)
    inv_n = 1.0 / len(orders)
    avg_omega = [0.0] * k
    avg_delta = [0.0] * k
    for order in orders:
        om, dl = _plackett_luce_strict(mus, variances, order, c=c)
        for i in range(k):
            avg_omega[i] += om[i] * inv_n
            avg_delta[i] += dl[i] * inv_n

    updated: list[OpenSkillRating] = []
    for i, r in enumerate(ratings):
        if pin_flags[i]:
            updated.append(OpenSkillRating(mu=float(r.mu), sigma=float(r.sigma)))
            continue
        new_mu = mus[i] + avg_omega[i]
        new_var = variances[i] * max(1.0 - avg_delta[i], kappa)
        new_sigma = math.sqrt(max(new_var, kappa))
        if prevent_sigma_increase and new_sigma > r.sigma:
            new_sigma = float(r.sigma)
        updated.append(OpenSkillRating(mu=new_mu, sigma=new_sigma))
    return updated
