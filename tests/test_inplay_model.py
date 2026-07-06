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


from touchline.model.inplay import state_segments, fit_decay


def test_state_segments_track_margin_buckets():
    m = _mg([Goal(30, 1, "A"), Goal(60, 2, "A"), Goal(75, 2, "B")])
    segs = state_segments(m)
    assert segs == [
        (0, 30, 0),                 # 0-0 level
        (30, 60, 1),                # 1-0
        (60, 75, 2),                # 2-0
        (75, MAX_MINUTE + 1, 1),    # 2-1
    ]


def test_state_segments_goalless_match_is_one_level_segment():
    assert state_segments(_mg([])) == [(0, MAX_MINUTE + 1, 0)]


def test_fit_decay_uniform_level_scoring_gives_neutral_multipliers():
    # Two matches, each with one goal at 89' scored from a LEVEL game. With the
    # +1-shifted exposure, all hazard mass (minute 89) lands in the level
    # segment that ends at 89 -> exposure[0] = 1.0/match, observed[0] = 1/match,
    # mean_total = 1.0 -> mult[0] = 1.0 exactly. Buckets with zero exposure
    # default to neutral 1.0.
    ms = [_mg([Goal(89, 2, "A")]), _mg([Goal(89, 2, "B")])]
    model = fit_decay(ms)
    assert model.mean_total == pytest.approx(1.0)
    assert model.margin_mult[0] == pytest.approx(1.0)
    assert model.margin_mult[1] == pytest.approx(1.0)  # no exposure -> neutral
    assert model.margin_mult[2] == pytest.approx(1.0)


def test_fit_decay_goal_is_attributed_to_the_state_before_it():
    # Match 1: goal at 50' from level (state 0), goal at 70' while ahead (state 1).
    # Match 2: goalless (pure level exposure). Hazard mass: half at 50, half at 70.
    # Exposures (+1 shift): state0 = 0.5 (m1 pre-50) + 1.0 (m2) = 1.5; state1 = 0.5.
    # Observed: state0 = 1, state1 = 1. mean_total = 1.0.
    model = fit_decay([_mg([Goal(50, 2, "A"), Goal(70, 2, "A")]), _mg([])])
    assert model.margin_mult[0] == pytest.approx(1 / 1.5)
    assert model.margin_mult[1] == pytest.approx(2.0)
    assert model.margin_mult[2] == pytest.approx(1.0)  # no exposure -> neutral
