from datetime import date

import pytest

from touchline.data.statsbomb import Goal, MatchGoals
from touchline.model.inplay import fit_hazard_curve, remaining_share, MAX_MINUTE


def _mg(goals, home="A", away="B"):
    return MatchGoals(match_date=date(2022, 11, 21), home_team=home, away_team=away,
                      goals=goals, competition="T", went_to_extra_time=False)


def test_hazard_curve_remaining_share_is_fraction_of_goals_after_minute():
    # goals at 10', 50', 80', 90' -> after minute 60 lie 2 of 4 goals
    m = _mg([Goal(10, 1, "A"), Goal(50, 2, "B"), Goal(80, 2, "A"), Goal(90, 2, "A")])
    curve = fit_hazard_curve([m])
    assert remaining_share(curve, 0) == pytest.approx(1.0)
    assert remaining_share(curve, 60) == pytest.approx(0.5)
    assert remaining_share(curve, 81) == pytest.approx(0.25)   # only the 90' goal left
    assert remaining_share(curve, MAX_MINUTE + 1) == pytest.approx(0.0)


def test_hazard_curve_boundary_goal_at_checkpoint_counts_as_remaining():
    # a goal AT minute 60 is scored at eff-minute >= 60 -> remaining at checkpoint 60
    m = _mg([Goal(60, 2, "A")])
    curve = fit_hazard_curve([m])
    assert remaining_share(curve, 60) == pytest.approx(1.0)
    assert remaining_share(curve, 61) == pytest.approx(0.0)


def test_hazard_curve_requires_goals():
    with pytest.raises(ValueError):
        fit_hazard_curve([_mg([])])
