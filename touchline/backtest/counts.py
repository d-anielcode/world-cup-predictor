from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from touchline.model.count_ratings import fit_count_ratings
from touchline.model.count_pricing import price_counts
from touchline.backtest.scoring import binary_brier, base_rate_brier, calibration_gap


@dataclass
class CountBacktestResult:
    stat: str
    n: int
    total_brier: float
    total_base_brier: float
    total_calibration_gap: float


def _realized_total(r, stat: str) -> int:
    if stat == "corners":
        return r.home_corners + r.away_corners
    if stat == "shots":
        return r.home_shots + r.away_shots
    return r.home_sot + r.away_sot  # "sot"


def backtest_counts(records, stat: str, eval_start: date, half_life_days: float,
                    prior_weight: float, total_lines: list[float] | None = None
                    ) -> CountBacktestResult:
    """Walk-forward: for each match on/after eval_start, fit count ratings on prior
    matches only and score the total over/under prediction against the realized count.
    Ratings are re-fit per distinct as-of date (cached) to bound cost."""
    total_lines = [9.5] if total_lines is None else total_lines
    recs = sorted(records, key=lambda r: r.match_date)
    fits: dict[date, object] = {}
    preds: list[float] = []
    acts: list[float] = []
    for r in recs:
        if r.match_date < eval_start:
            continue
        if r.match_date not in fits:
            prior = [p for p in recs if p.match_date < r.match_date]
            if not prior:
                continue
            fits[r.match_date] = fit_count_ratings(prior, stat, half_life_days=half_life_days,
                                                   prior_weight=prior_weight, as_of=r.match_date)
        ratings = fits.get(r.match_date)
        if ratings is None:
            continue
        cp = price_counts(ratings, r.home_team, r.away_team, apply_home_adv=True,
                          total_lines=total_lines, team_lines=[])
        realized = _realized_total(r, stat)
        for ln in total_lines:
            preds.append(cp.total_over[ln])
            acts.append(1.0 if realized > ln else 0.0)
    return CountBacktestResult(
        stat=stat, n=len(preds),
        total_brier=binary_brier(preds, acts),
        total_base_brier=base_rate_brier(acts),
        total_calibration_gap=calibration_gap(preds, acts))
