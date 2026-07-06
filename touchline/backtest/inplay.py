"""Walk-forward backtest for the in-play goal-decay model.

Split is by TOURNAMENT (decay curves are tournament-regime objects): each eval
tournament uses a decay model fit on all strictly earlier tournaments. Pre-match
lambdas come from a caller-supplied lookup so the core stays DB-free."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Callable

from touchline.data.statsbomb import MatchGoals
from touchline.data.teams import canonical_team
from touchline.data.elo import EloTable
from touchline.model.fit import fit_ratings
from touchline.model.inplay import fit_decay, remaining_goals_probs
from touchline.models import Match
from touchline.backtest.scoring import brier_score

CHECKPOINT_MINUTES = (60, 70, 80)

LambdaLookup = Callable[[MatchGoals], "tuple[float, float] | None"]


def score_at(mg: MatchGoals, minute: int) -> tuple[int, int]:
    """(home, away) score just before `minute` (a goal AT the minute is remaining)."""
    h = a = 0
    for g in mg.goals:
        if g.minute < minute:
            if g.team == mg.home_team:
                h += 1
            else:
                a += 1
    return h, a


def goals_after(mg: MatchGoals, minute: int) -> int:
    return sum(1 for g in mg.goals if g.minute >= minute)


@dataclass
class CheckpointScore:
    minute: int
    n: int
    brier: float        # multiclass Brier over {0, 1, 2+} remaining goals
    base_brier: float   # constant train-distribution predictor at this checkpoint
    p0_mean: float      # mean predicted P(no more goals) — calibration numerator
    p0_rate: float      # realized rate of "no more goals"


@dataclass
class InplayBacktestResult:
    eval_tournaments: list[str]
    skipped: int        # eval matches dropped (unknown team / no prior ratings)
    checkpoints: list[CheckpointScore] = field(default_factory=list)


def _train_base(train: list[MatchGoals], minute: int) -> tuple[float, float, float]:
    counts = [0, 0, 0]
    for mg in train:
        counts[min(2, goals_after(mg, minute))] += 1
    total = sum(counts)
    if not total:
        return (1 / 3, 1 / 3, 1 / 3)
    return (counts[0] / total, counts[1] / total, counts[2] / total)


def backtest_inplay(matches: list[MatchGoals], lambda_lookup: LambdaLookup,
                    checkpoints: tuple[int, ...] = CHECKPOINT_MINUTES,
                    ) -> InplayBacktestResult:
    by_comp: dict[str, list[MatchGoals]] = {}
    for mg in matches:
        by_comp.setdefault(mg.competition, []).append(mg)
    ordered = sorted(by_comp, key=lambda c: min(m.match_date for m in by_comp[c]))
    if len(ordered) < 2:
        raise ValueError("walk-forward needs at least 2 tournaments (1 train, 1 eval)")

    skipped = 0
    # per checkpoint: (model probs, base probs, outcomes)
    rows: dict[int, tuple[list, list, list]] = {m: ([], [], []) for m in checkpoints}
    for i, comp in enumerate(ordered):
        if i == 0:
            continue
        train = [m for c in ordered[:i] for m in by_comp[c]]
        decay = fit_decay(train)
        bases = {m: _train_base(train, m) for m in checkpoints}
        for mg in by_comp[comp]:
            lams = lambda_lookup(mg)
            if lams is None:
                skipped += 1
                continue
            lam, mu = lams
            for m in checkpoints:
                h, a = score_at(mg, m)
                probs = remaining_goals_probs(decay, lam, mu, m, h, a)
                rows[m][0].append(probs)
                rows[m][1].append(bases[m])
                rows[m][2].append(min(2, goals_after(mg, m)))

    scores = []
    for m in checkpoints:
        preds, base, outs = rows[m]
        n = len(outs)
        p0_mean = sum(p[0] for p in preds) / n if n else 0.0
        p0_rate = sum(1 for o in outs if o == 0) / n if n else 0.0
        scores.append(CheckpointScore(
            minute=m, n=n,
            brier=brier_score(preds, outs),
            base_brier=brier_score(base, outs),
            p0_mean=p0_mean, p0_rate=p0_rate,
        ))
    return InplayBacktestResult(eval_tournaments=ordered[1:], skipped=skipped,
                                checkpoints=scores)


def make_db_lambda_lookup(db_matches: list[Match], elo: EloTable,
                          half_life_days: float, prior_weight: float) -> LambdaLookup:
    """Pre-match lambdas from a per-date walk-forward fit on the match DB
    (strictly-prior matches only; same convention as backtest/harness.py).
    Returns None for teams absent from the fitted ratings — a silent
    league-average default would poison the eval."""
    played = sorted(
        [m for m in db_matches if m.played and m.home_goals is not None
         and m.away_goals is not None],
        key=lambda m: m.match_date,
    )
    fits: dict[date, object] = {}

    def lookup(mg: MatchGoals) -> tuple[float, float] | None:
        d = mg.match_date
        if d not in fits:
            prior = [p for p in played if p.match_date < d]
            fits[d] = (fit_ratings(prior, elo, half_life_days=half_life_days,
                                   prior_weight=prior_weight, as_of=d)
                       if prior else None)
        ratings = fits[d]
        if ratings is None:
            return None
        home, away = canonical_team(mg.home_team), canonical_team(mg.away_team)
        if home not in ratings.attack or away not in ratings.attack:
            return None
        return ratings.expected_goals(home, away, apply_home_adv=True)

    return lookup
