"""Late-game goal-decay ("remaining goals") model.

Remaining regulation goals from minute m are modeled as Poisson with intensity
    (lam + mu) * remaining_share(m) * margin_mult[state]
where lam/mu are the pre-match Dixon-Coles expected goals, remaining_share is an
empirical hazard curve (fraction of regulation goals scored at effective minute
>= m, stoppage included at its recorded minute), and margin_mult is a 3-bucket
multiplier for the current score margin (0 = level, 1, 2 = two or more).

The current margin's multiplier is applied to the whole remaining window — a
knowing simplification (the state collapses after the next goal anyway)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from touchline.data.statsbomb import MatchGoals
from touchline.model.dixon_coles import scoreline_matrix
from touchline.model.pricing import MarketProbs, price_matrix

# Recorded regulation minutes run past 90 (second-half stoppage); 105 covers the
# longest stoppage observed in the data with headroom.
MAX_MINUTE = 105


@dataclass
class HazardCurve:
    # cum_share[m] = fraction of regulation goals at effective minute < m,
    # m in 0..MAX_MINUTE+1 (so cum_share[0]=0.0 and cum_share[MAX_MINUTE+1]=1.0).
    cum_share: np.ndarray


def fit_hazard_curve(matches: list[MatchGoals]) -> HazardCurve:
    counts = np.zeros(MAX_MINUTE + 1)
    for mg in matches:
        for g in mg.goals:
            counts[min(g.minute, MAX_MINUTE)] += 1
    total = counts.sum()
    if total == 0:
        raise ValueError("cannot fit a hazard curve on zero goals")
    cum = np.concatenate([[0.0], np.cumsum(counts) / total])
    return HazardCurve(cum_share=cum)


def remaining_share(curve: HazardCurve, minute: int) -> float:
    """Fraction of a match's goal intensity at effective minute >= `minute`
    (a goal AT the checkpoint minute counts as remaining)."""
    m = int(np.clip(minute, 0, len(curve.cum_share) - 1))
    return float(1.0 - curve.cum_share[m])
