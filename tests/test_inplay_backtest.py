from datetime import date

import pytest

from touchline.data.statsbomb import Goal, MatchGoals
from touchline.backtest.inplay import score_at, goals_after, backtest_inplay


def _mg(goals, comp, d, home="A", away="B"):
    return MatchGoals(match_date=d, home_team=home, away_team=away, goals=goals,
                      competition=comp, went_to_extra_time=False)


def test_score_at_and_goals_after():
    m = _mg([Goal(30, 1, "A"), Goal(70, 2, "B"), Goal(88, 2, "A")],
            "T", date(2022, 11, 21))
    assert score_at(m, 60) == (1, 0)
    assert goals_after(m, 60) == 2
    assert score_at(m, 70) == (1, 0)      # goal AT 70 counts as remaining
    assert goals_after(m, 70) == 2
    assert goals_after(m, 89) == 0


def test_backtest_walks_forward_by_tournament():
    train = [_mg([Goal(20, 1, "A"), Goal(75, 2, "B")], "T1", date(2018, 6, 1))
             for _ in range(4)]
    eval_ = [_mg([Goal(80, 2, "A")], "T2", date(2022, 11, 21)),
             _mg([], "T2", date(2022, 11, 22))]
    res = backtest_inplay(train + eval_, lambda mg: (1.3, 1.2), checkpoints=(70,))
    assert res.eval_tournaments == ["T2"]
    (cp,) = res.checkpoints
    assert cp.minute == 70
    assert cp.n == 2
    assert 0.0 <= cp.brier <= 2.0
    assert 0.0 <= cp.base_brier <= 2.0
    assert 0.0 <= cp.p0_mean <= 1.0
    assert cp.p0_rate == pytest.approx(0.5)   # one of the two had 0 goals after 70


def test_backtest_skips_matches_lambda_lookup_declines():
    train = [_mg([Goal(20, 1, "A")], "T1", date(2018, 6, 1))]
    eval_ = [_mg([], "T2", date(2022, 11, 21)), _mg([], "T2", date(2022, 11, 22))]

    def lookup(mg):
        return None if mg.match_date == date(2022, 11, 22) else (1.3, 1.2)

    res = backtest_inplay(train + eval_, lookup, checkpoints=(70,))
    assert res.skipped == 1
    assert res.checkpoints[0].n == 1


def test_backtest_needs_two_tournaments():
    only = [_mg([Goal(20, 1, "A")], "T1", date(2018, 6, 1))]
    with pytest.raises(ValueError):
        backtest_inplay(only, lambda mg: (1.3, 1.2), checkpoints=(70,))
