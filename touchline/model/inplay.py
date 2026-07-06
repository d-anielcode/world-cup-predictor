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


def state_segments(mg: MatchGoals) -> list[tuple[int, int, int]]:
    """(start_minute, end_minute, margin_bucket) segments covering
    [0, MAX_MINUTE+1). The margin bucket is min(2, |home-away|) during the
    segment; a goal ends its segment and starts the next one."""
    segs: list[tuple[int, int, int]] = []
    h = a = 0
    start = 0
    for g in mg.goals:
        bucket = min(2, abs(h - a))
        if g.minute > start:
            segs.append((start, g.minute, bucket))
            start = g.minute
        if g.team == mg.home_team:
            h += 1
        else:
            a += 1
    segs.append((start, MAX_MINUTE + 1, min(2, abs(h - a))))
    return segs


def _goal_state_buckets(mg: MatchGoals) -> list[int]:
    """Margin bucket in effect just BEFORE each goal (the state that produced it)."""
    buckets: list[int] = []
    h = a = 0
    for g in mg.goals:
        buckets.append(min(2, abs(h - a)))
        if g.team == mg.home_team:
            h += 1
        else:
            a += 1
    return buckets


@dataclass
class DecayModel:
    curve: HazardCurve
    margin_mult: dict[int, float]   # bucket (0 level / 1 / 2 = two+) -> multiplier
    mean_total: float               # train-set mean regulation goals per match


def _exposure_share(curve: HazardCurve, t0: int, t1: int) -> float:
    """Hazard mass a state segment [t0, t1) is exposed to. The +1 shift
    attributes a goal-minute's mass to the segment that ENDS at that minute —
    i.e. to the state in effect when the goal was scored, not the state the
    goal created."""
    last = len(curve.cum_share) - 1
    hi = int(np.clip(t1 + 1, 0, last))
    lo = int(np.clip(t0 + 1, 0, last))
    return float(curve.cum_share[hi] - curve.cum_share[lo])


def fit_decay(matches: list[MatchGoals]) -> DecayModel:
    curve = fit_hazard_curve(matches)
    mean_total = sum(len(m.goals) for m in matches) / len(matches)
    observed = {0: 0.0, 1: 0.0, 2: 0.0}
    exposure = {0: 0.0, 1: 0.0, 2: 0.0}   # in hazard-share units (~1 per match)
    for mg in matches:
        for (t0, t1, b) in state_segments(mg):
            exposure[b] += _exposure_share(curve, t0, t1)
        for b in _goal_state_buckets(mg):
            observed[b] += 1
    mult: dict[int, float] = {}
    for b in (0, 1, 2):
        expected = mean_total * exposure[b]
        mult[b] = observed[b] / expected if expected > 0 else 1.0
    return DecayModel(curve=curve, margin_mult=mult, mean_total=mean_total)


def remaining_lambdas(model: DecayModel, lam: float, mu: float, minute: int,
                      home_score: int, away_score: int) -> tuple[float, float]:
    share = remaining_share(model.curve, minute)
    g = model.margin_mult[min(2, abs(home_score - away_score))]
    return lam * share * g, mu * share * g


def remaining_goals_probs(model: DecayModel, lam: float, mu: float, minute: int,
                          home_score: int, away_score: int) -> tuple[float, float, float]:
    """(P(0 more), P(exactly 1 more), P(2+ more)) regulation goals."""
    lr, mr = remaining_lambdas(model, lam, mu, minute, home_score, away_score)
    lam_tot = lr + mr
    p0 = math.exp(-lam_tot)
    p1 = lam_tot * p0
    return p0, p1, max(0.0, 1.0 - p0 - p1)


def inplay_price(model: DecayModel, lam: float, mu: float, minute: int,
                 home_score: int, away_score: int,
                 total_lines: list[float] | None = None,
                 handicap_lines: list[float] | None = None,
                 score_lines: list[tuple[int, int]] | None = None,
                 max_goals: int = 10) -> MarketProbs:
    """Reprice full-match markets mid-game: remaining-goals matrix (independent
    Poisson; the DC tau is a full-match low-score correction, so rho=0 here)
    embedded at the current-score offset, then priced with the standard
    price_matrix (total/handicap lines stay in FULL-match units)."""
    lr, mr = remaining_lambdas(model, lam, mu, minute, home_score, away_score)
    rem = scoreline_matrix(lr, mr, rho=0.0, max_goals=max_goals)
    n = max(home_score, away_score) + max_goals + 1
    final = np.zeros((n, n))
    final[home_score:home_score + max_goals + 1,
          away_score:away_score + max_goals + 1] = rem
    return price_matrix(final, total_lines, handicap_lines, score_lines)
