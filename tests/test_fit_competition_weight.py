from datetime import date

from touchline.data.elo import EloTable
from touchline.model.fit import fit_ratings
from touchline.models import Match


def _m(h, a, hg, ag, comp, d):
    return Match(match_date=d, home_team=h, away_team=a, home_goals=hg, away_goals=ag,
                 competition=comp, stage=None, venue=None, played=True, source="t")


def _mixed_history():
    """Competitive games say A >> B; friendlies say the opposite."""
    recs = []
    for i in range(10):
        d = date(2025, 6, 1 + i)
        recs.append(_m("A", "B", 3, 0, "World Cup 2026", d))
        recs.append(_m("B", "A", 0, 3, "World Cup 2026", d))
        recs.append(_m("A", "B", 0, 3, "Friendly", d))
        recs.append(_m("B", "A", 3, 0, "Friendly", d))
    return recs


def test_friendly_weight_down_weights_friendlies():
    kw = dict(elo=EloTable(), half_life_days=3650.0, prior_weight=0.01,
              as_of=date(2025, 7, 1))
    full = fit_ratings(_mixed_history(), friendly_weight=1.0, **kw)
    down = fit_ratings(_mixed_history(), friendly_weight=0.2, **kw)
    # With friendlies at full weight the signals cancel (A ~= B); down-weighted,
    # the competitive signal dominates and A rates clearly stronger.
    gap_full = full.attack["A"] - full.attack["B"]
    gap_down = down.attack["A"] - down.attack["B"]
    assert gap_down > gap_full
    assert abs(gap_full) < 0.05      # cancels at equal weight
    assert gap_down > 0.10           # competitive signal wins when down-weighted


def test_default_behavior_unchanged():
    # friendly_weight defaults to 1.0 == pre-change behavior (adoption is gated on
    # the historical validation, not assumed).
    kw = dict(elo=EloTable(), half_life_days=3650.0, prior_weight=0.01,
              as_of=date(2025, 7, 1))
    default = fit_ratings(_mixed_history(), **kw)
    explicit = fit_ratings(_mixed_history(), friendly_weight=1.0, **kw)
    assert default.attack == explicit.attack
