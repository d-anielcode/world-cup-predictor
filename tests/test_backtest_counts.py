from datetime import date

from touchline.data.statsbomb import MatchCounts
from touchline.backtest.counts import backtest_counts, CountBacktestResult


def _records():
    # Two clusters so the over/under outcome actually splits ~50/50 (otherwise the base
    # rate is trivially perfect and no model can match it): "High" teams average ~6
    # corners each -> total ~12 (over 9.5); "Low" teams ~2 each -> total ~4 (under 9.5).
    # A model that learns team corner rates should beat the base rate at line 9.5.
    recs = []
    for i in range(20):
        d = date(2022, 1, 1 + (i % 27))
        recs.append(MatchCounts(d, "HighA", "HighB", 6, 6, 0, 0, 0, 0, "syn"))
        recs.append(MatchCounts(d, "HighB", "HighA", 6, 6, 0, 0, 0, 0, "syn"))
        recs.append(MatchCounts(d, "LowA", "LowB", 2, 2, 0, 0, 0, 0, "syn"))
        recs.append(MatchCounts(d, "LowB", "LowA", 2, 2, 0, 0, 0, 0, "syn"))
    return recs


def test_backtest_runs_and_scores():
    res = backtest_counts(_records(), stat="corners", eval_start=date(2022, 1, 8),
                          half_life_days=3650.0, prior_weight=0.01, total_lines=[9.5])
    assert isinstance(res, CountBacktestResult)
    assert res.stat == "corners"
    assert res.n > 0
    assert 0.0 <= res.total_brier <= 1.0
    # Model should be no worse than predicting the base rate.
    assert res.total_brier <= res.total_base_brier + 1e-9
