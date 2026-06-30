import math

from touchline.model.count_ratings import CountRatings
from touchline.model.count_pricing import price_counts, CountProbs


def _ratings():
    # Both teams ~4.5 expected (neutral): attack/defense 0, intercept=log(4.5).
    return CountRatings(attack={"A": 0.0, "B": 0.0}, defense={"A": 0.0, "B": 0.0},
                        home_adv=0.0, intercept=math.log(4.5))


def test_lambdas_and_total():
    cp = price_counts(_ratings(), "A", "B", apply_home_adv=False,
                      total_lines=[8.5, 9.5], team_lines=[3.5, 4.5])
    assert isinstance(cp, CountProbs)
    assert abs(cp.lam_home - 4.5) < 1e-9 and abs(cp.lam_away - 4.5) < 1e-9
    # P(total > 8.5) with total ~ Poisson(9): just above one half.
    assert 0.50 < cp.total_over[8.5] < 0.60


def test_over_is_monotone_decreasing_in_line():
    cp = price_counts(_ratings(), "A", "B", apply_home_adv=False,
                      total_lines=[8.5, 9.5, 10.5], team_lines=[3.5, 4.5, 5.5])
    assert cp.total_over[8.5] > cp.total_over[9.5] > cp.total_over[10.5]
    assert cp.home_over[3.5] > cp.home_over[4.5] > cp.home_over[5.5]
    for v in list(cp.total_over.values()) + list(cp.home_over.values()):
        assert 0.0 <= v <= 1.0
