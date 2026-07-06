from touchline.data import statsbomb


def test_intl_tournaments_pinned():
    # (competition_id, season_id, label) — men's international tournaments with
    # public event data. Labels are unique (used as walk-forward group keys).
    assert len(statsbomb.INTL_TOURNAMENTS) >= 3
    labels = [t[2] for t in statsbomb.INTL_TOURNAMENTS]
    assert len(set(labels)) == len(labels)
    assert (43, 3, "World Cup 2018") in statsbomb.INTL_TOURNAMENTS
    assert (43, 106, "World Cup 2022") in statsbomb.INTL_TOURNAMENTS


def test_fetch_matches_takes_competition_id(monkeypatch, tmp_path):
    seen = {}

    def fake_cached(url, cache_file, ttl, client):
        seen["url"] = url
        seen["cache"] = cache_file.name
        return []

    monkeypatch.setattr(statsbomb, "_cached_json", fake_cached)
    statsbomb.fetch_matches(282, tmp_path, competition_id=55)
    assert seen["url"].endswith("/matches/55/282.json")
    assert seen["cache"] == "sb_matches_55_282.json"


def test_fetch_matches_defaults_to_world_cup(monkeypatch, tmp_path):
    seen = {}

    def fake_cached(url, cache_file, ttl, client):
        seen["url"] = url
        return []

    monkeypatch.setattr(statsbomb, "_cached_json", fake_cached)
    statsbomb.fetch_matches(106, tmp_path)
    assert seen["url"].endswith("/matches/43/106.json")


from datetime import date

from touchline.data.statsbomb import extract_goals, Goal, MatchGoals


def _goal_events():
    return [
        # 12' open-play goal, France
        {"type": {"name": "Shot"}, "team": {"name": "France"}, "period": 1,
         "minute": 12, "shot": {"outcome": {"name": "Goal"}}},
        # first-half stoppage (45+2 recorded as minute 47, period 1) -> eff minute 45
        {"type": {"name": "Shot"}, "team": {"name": "Croatia"}, "period": 1,
         "minute": 47, "shot": {"outcome": {"name": "Goal"}}},
        # saved shot must not count
        {"type": {"name": "Shot"}, "team": {"name": "France"}, "period": 2,
         "minute": 60, "shot": {"outcome": {"name": "Saved"}}},
        # own goal credited to France (benefiting team)
        {"type": {"name": "Own Goal For"}, "team": {"name": "France"}, "period": 2,
         "minute": 68},
        # extra-time goal must be excluded from regulation
        {"type": {"name": "Shot"}, "team": {"name": "France"}, "period": 3,
         "minute": 97, "shot": {"outcome": {"name": "Goal"}}},
        # goal by an unnamed third team (data noise) ignored
        {"type": {"name": "Shot"}, "team": {"name": "Referee XI"}, "period": 2,
         "minute": 70, "shot": {"outcome": {"name": "Goal"}}},
    ]


def test_extract_goals_regulation_only_with_own_goals_and_stoppage_capping():
    goals = extract_goals(_goal_events(), "France", "Croatia")
    assert [(g.team, g.minute, g.period) for g in goals] == [
        ("France", 12, 1),
        ("Croatia", 45, 1),   # 45+2 capped to effective minute 45
        ("France", 68, 2),    # own goal credited to France
    ]


def test_matchgoals_constructible():
    mg = MatchGoals(match_date=date(2018, 7, 15), home_team="France",
                    away_team="Croatia", goals=[Goal(minute=12, period=1, team="France")],
                    competition="World Cup 2018", went_to_extra_time=False)
    assert mg.goals[0].minute == 12
