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


from touchline.data import statsbomb


def test_parse_match_meta():
    m = {"match_id": 3869685, "match_date": "2022-12-09",
         "home_team": {"home_team_name": "Netherlands"},
         "away_team": {"away_team_name": "Argentina"},
         "home_score": 2, "away_score": 2}
    mid, d, home, away, hg, ag = statsbomb.parse_match_meta(m)
    assert mid == 3869685
    assert d == date(2022, 12, 9)
    assert (home, away, hg, ag) == ("Netherlands", "Argentina", 2, 2)


def test_load_wc_counts_uses_injected_fetchers(monkeypatch):
    matches = [{"match_id": 1, "match_date": "2022-12-09",
                "home_team": {"home_team_name": "Netherlands"},
                "away_team": {"away_team_name": "Morocco"},
                "home_score": 0, "away_score": 1}]
    events = [
        {"type": {"name": "Pass"}, "team": {"name": "Netherlands"}, "pass": {"type": {"name": "Corner"}}},
        {"type": {"name": "Shot"}, "team": {"name": "Morocco"}, "shot": {"outcome": {"name": "Goal"}}},
    ]
    monkeypatch.setattr(statsbomb, "fetch_matches", lambda season_id, cache_dir, client=None: matches)
    monkeypatch.setattr(statsbomb, "fetch_events", lambda match_id, cache_dir, client=None: events)

    recs = statsbomb.load_wc_counts(cache_dir="ignored", seasons=(106,))
    assert len(recs) == 1
    r = recs[0]
    assert (r.home_team, r.away_team) == ("Netherlands", "Morocco")
    assert r.home_corners == 1 and r.away_sot == 1
    assert r.home_goals == 0 and r.away_goals == 1
    assert r.competition == "World Cup 2022"
