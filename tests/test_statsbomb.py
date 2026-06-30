from datetime import date
from touchline.data.statsbomb import aggregate_match, MatchCounts, ON_TARGET


def _events():
    # Two corners + one on-target (Saved) for Netherlands; one corner + one on-target
    # (Goal) for Morocco; plus an off-target shot that must NOT count.
    return [
        {"type": {"name": "Pass"}, "team": {"name": "Netherlands"}, "pass": {"type": {"name": "Corner"}}},
        {"type": {"name": "Pass"}, "team": {"name": "Netherlands"}, "pass": {"type": {"name": "Corner"}}},
        {"type": {"name": "Pass"}, "team": {"name": "Netherlands"}, "pass": {"type": {"name": "Throw-in"}}},
        {"type": {"name": "Shot"}, "team": {"name": "Netherlands"}, "shot": {"outcome": {"name": "Saved"}}},
        {"type": {"name": "Shot"}, "team": {"name": "Morocco"}, "shot": {"outcome": {"name": "Off T"}}},
        {"type": {"name": "Shot"}, "team": {"name": "Morocco"}, "shot": {"outcome": {"name": "Goal"}}},
        {"type": {"name": "Pass"}, "team": {"name": "Morocco"}, "pass": {"type": {"name": "Corner"}}},
        {"type": {"name": "Pressure"}, "team": {"name": "Referee XI"}},  # unrelated team ignored
    ]


def test_on_target_set():
    assert ON_TARGET == {"Goal", "Saved", "Saved to Post"}


def test_aggregate_counts_corners_and_sot_per_team():
    agg = aggregate_match(_events(), "Netherlands", "Morocco")
    assert agg["Netherlands"] == {"corners": 2, "sot": 1}
    assert agg["Morocco"] == {"corners": 1, "sot": 1}  # Off T excluded


def test_matchcounts_is_constructible():
    mc = MatchCounts(match_date=date(2022, 12, 10), home_team="Netherlands",
                     away_team="Morocco", home_corners=2, away_corners=1,
                     home_sot=1, away_sot=1, home_goals=0, away_goals=0,
                     competition="World Cup 2022")
    assert mc.home_corners == 2 and mc.away_sot == 1
