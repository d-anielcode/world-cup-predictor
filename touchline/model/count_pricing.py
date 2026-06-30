from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import poisson

from touchline.model.count_ratings import CountRatings

DEFAULT_TOTAL_LINES = [8.5, 9.5, 10.5, 11.5]
DEFAULT_TEAM_LINES = [3.5, 4.5, 5.5]


@dataclass
class CountProbs:
    lam_home: float
    lam_away: float
    total_over: dict[float, float]   # line -> P(home_count + away_count > line)
    home_over: dict[float, float]    # line -> P(home_count > line)
    away_over: dict[float, float]    # line -> P(away_count > line)


def _p_over(lam: float, line: float) -> float:
    """P(X > line) for X ~ Poisson(lam). For a half-line like 8.5 this is P(X >= 9)
    = 1 - cdf(floor(line))."""
    return float(1.0 - poisson.cdf(math.floor(line), lam))


def price_counts(ratings: CountRatings, home: str, away: str, apply_home_adv: bool,
                 total_lines: list[float] | None = None,
                 team_lines: list[float] | None = None) -> CountProbs:
    """Price total and per-team over-under for a count stat via independent Poissons.
    The sum of two independent Poissons is Poisson(lam_home + lam_away)."""
    total_lines = DEFAULT_TOTAL_LINES if total_lines is None else total_lines
    team_lines = DEFAULT_TEAM_LINES if team_lines is None else team_lines
    lam, mu = ratings.expected_counts(home, away, apply_home_adv=apply_home_adv)
    total = lam + mu
    return CountProbs(
        lam_home=lam, lam_away=mu,
        total_over={ln: _p_over(total, ln) for ln in total_lines},
        home_over={ln: _p_over(lam, ln) for ln in team_lines},
        away_over={ln: _p_over(mu, ln) for ln in team_lines})
