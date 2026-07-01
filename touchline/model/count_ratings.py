from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.optimize import minimize

# Identifiability: softly pin mean attack/defense to 0 (the intercept carries the level).
_CENTER_PENALTY = 100.0


@dataclass
class CountRatings:
    attack: dict[str, float]
    defense: dict[str, float]
    home_adv: float
    intercept: float

    def expected_counts(self, home: str, away: str, apply_home_adv: bool) -> tuple[float, float]:
        """(lambda_home, lambda_away) expected counts; symmetric home_adv; unknown
        teams default to 0.0 attack/defense (league-average). Mirrors Ratings.expected_goals."""
        ah, dh = self.attack.get(home, 0.0), self.defense.get(home, 0.0)
        aa, da = self.attack.get(away, 0.0), self.defense.get(away, 0.0)
        half = self.home_adv / 2 if apply_home_adv else 0.0
        return math.exp(self.intercept + ah - da + half), math.exp(self.intercept + aa - dh - half)


def _stat_counts(records, stat: str):
    if stat == "corners":
        return [(r.home_corners, r.away_corners) for r in records]
    if stat == "sot":
        return [(r.home_sot, r.away_sot) for r in records]
    if stat == "shots":
        return [(r.home_shots, r.away_shots) for r in records]
    raise ValueError(f"unknown stat: {stat!r}")


def _decay_weight(match_day: date, as_of: date, half_life_days: float) -> float:
    age = max((as_of - match_day).days, 0)
    return math.exp(-math.log(2) / half_life_days * age)


def fit_count_ratings(records, stat: str, half_life_days: float, prior_weight: float,
                      as_of: date, prior_min_games: float = 3.0) -> CountRatings:
    """Time-weighted Poisson attack/defense MLE on a count stat (corners or SoT).

    Same shape as the goal model's fit_ratings but WITHOUT the Dixon-Coles low-score tau
    correction (goals-specific) and WITHOUT the Elo prior (none exists for these stats):
    attack/defense are ridged toward 0 (the center), scaled per effective match with a
    `prior_min_games` floor so thin teams shrink to average. Uses a numerical gradient —
    the WC dataset is small (~128 matches), so analytic gradients aren't needed."""
    teams = sorted({r.home_team for r in records} | {r.away_team for r in records})
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    pairs = _stat_counts(records, stat)
    hi = np.array([idx[r.home_team] for r in records], dtype=int)
    ai = np.array([idx[r.away_team] for r in records], dtype=int)
    hc = np.array([p[0] for p in pairs], dtype=float)
    ac = np.array([p[1] for p in pairs], dtype=float)
    w = np.array([_decay_weight(r.match_date, as_of, half_life_days) for r in records])
    wsum = float(w.sum()) if len(records) else 1.0
    team_w = np.zeros(n)
    np.add.at(team_w, hi, w)
    np.add.at(team_w, ai, w)
    team_w_ridge = np.maximum(team_w, prior_min_games)
    mean_count = float((hc.mean() + ac.mean()) / 2) if len(records) else 4.0
    intercept0 = math.log(max(mean_count, 0.1))

    def unpack(p):
        return p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1]

    def nll(p):
        attack, defense, home_adv, intercept = unpack(p)
        half = home_adv / 2
        log_lam = intercept + attack[hi] - defense[ai] + half
        log_mu = intercept + attack[ai] - defense[hi] - half
        lam, mu = np.exp(log_lam), np.exp(log_mu)
        ll = hc * log_lam - lam + ac * log_mu - mu          # Poisson (drop constant log k!)
        weighted = np.sum(w * ll)
        ridge = prior_weight * np.sum(team_w_ridge * (attack ** 2 + defense ** 2))
        center = _CENTER_PENALTY * wsum * (attack.mean() ** 2 + defense.mean() ** 2)
        return -weighted + ridge + center

    x0 = np.concatenate([np.zeros(n), np.zeros(n), [0.0], [intercept0]])
    res = minimize(nll, x0, method="L-BFGS-B")
    if not res.success:
        warnings.warn(f"fit_count_ratings: optimizer did not converge: {res.message}")
    attack, defense, home_adv, intercept = unpack(res.x)
    return CountRatings(
        attack={t: float(attack[idx[t]]) for t in teams},
        defense={t: float(defense[idx[t]]) for t in teams},
        home_adv=float(home_adv), intercept=float(intercept))
