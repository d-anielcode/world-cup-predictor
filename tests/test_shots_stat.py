from datetime import date

from touchline.data.statsbomb import MatchCounts
from touchline.model.count_ratings import fit_count_ratings
from touchline.backtest.counts import backtest_counts, CountBacktestResult


def test_matchcounts_shots_default_zero():
    mc = MatchCounts(date(2024, 8, 10), "A", "B", 5, 4, 3, 2, 1, 0, "E0")
    assert mc.home_shots == 0 and mc.away_shots == 0  # defaulted, back-compat


def test_matchcounts_shots_set():
    mc = MatchCounts(date(2024, 8, 10), "A", "B", 5, 4, 3, 2, 1, 0, "E0",
                     home_shots=15, away_shots=9)
    assert mc.home_shots == 15 and mc.away_shots == 9


def _synthetic():
    recs = []
    for i in range(20):
        d = date(2024, 8, 1 + (i % 27))
        recs.append(MatchCounts(d, "HighA", "HighB", 0, 0, 0, 0, 0, 0, "syn",
                                home_shots=16, away_shots=16))
        recs.append(MatchCounts(d, "LowA", "LowB", 0, 0, 0, 0, 0, 0, "syn",
                                home_shots=6, away_shots=6))
    return recs


def test_fit_and_backtest_shots_stat():
    r = fit_count_ratings(_synthetic(), stat="shots", half_life_days=365.0,
                          prior_weight=0.05, as_of=date(2024, 9, 1))
    lam_high, _ = r.expected_counts("HighA", "HighB", apply_home_adv=False)
    lam_low, _ = r.expected_counts("LowA", "LowB", apply_home_adv=False)
    assert lam_high > lam_low
    res = backtest_counts(_synthetic(), stat="shots", eval_start=date(2024, 8, 8),
                          half_life_days=365.0, prior_weight=0.05, total_lines=[24.5])
    assert isinstance(res, CountBacktestResult) and res.stat == "shots" and res.n > 0
