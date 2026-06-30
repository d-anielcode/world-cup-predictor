import math
from datetime import date

from touchline.data.statsbomb import MatchCounts
from touchline.model.count_ratings import fit_count_ratings, CountRatings


def test_expected_counts_matches_formula():
    r = CountRatings(attack={"A": 0.3, "B": -0.1}, defense={"A": 0.2, "B": -0.05},
                     home_adv=0.1, intercept=math.log(5.0))
    lam, mu = r.expected_counts("A", "B", apply_home_adv=True)
    assert lam == math.exp(math.log(5.0) + 0.3 - (-0.05) + 0.05)
    assert mu == math.exp(math.log(5.0) + (-0.1) - 0.2 - 0.05)


def test_unknown_team_is_league_average():
    r = CountRatings(attack={"A": 0.5}, defense={"A": 0.0}, home_adv=0.0, intercept=0.0)
    lam, mu = r.expected_counts("A", "Unknown", apply_home_adv=False)
    assert mu == math.exp(0.0)  # unknown attack/defense -> 0.0


def _synthetic(n_per_pair=30):
    # "Strong" takes many corners, "Weak" few, regardless of side.
    recs = []
    d = date(2022, 1, 1)
    for i in range(n_per_pair):
        recs.append(MatchCounts(d, "Strong", "Weak", 9, 2, 0, 0, 0, 0, "syn"))
        recs.append(MatchCounts(d, "Weak", "Strong", 2, 9, 0, 0, 0, 0, "syn"))
    return recs


def test_fit_recovers_attack_ordering():
    r = fit_count_ratings(_synthetic(), stat="corners", half_life_days=3650.0,
                          prior_weight=0.01, as_of=date(2022, 6, 1))
    assert r.attack["Strong"] > r.attack["Weak"]
    lam_strong, _ = r.expected_counts("Strong", "Weak", apply_home_adv=False)
    lam_weak, _ = r.expected_counts("Weak", "Strong", apply_home_adv=False)
    assert lam_strong > lam_weak
    assert 6.0 < lam_strong < 12.0  # near the generating mean of ~9
