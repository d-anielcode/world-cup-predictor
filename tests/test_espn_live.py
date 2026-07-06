from touchline.data import espn_live
from touchline.data.espn_live import LiveMatch, parse_scoreboard


def _payload():
    return {"events": [
        {  # live, 67th minute, 1-0, Mexico home
            "competitions": [{
                "competitors": [
                    {"homeAway": "home", "score": "1",
                     "team": {"displayName": "Mexico"}},
                    {"homeAway": "away", "score": "0",
                     "team": {"displayName": "England"}},
                ],
                "status": {"period": 2, "displayClock": "67'",
                           "type": {"state": "in", "name": "STATUS_IN_PROGRESS"}},
            }],
        },
        {  # first-half stoppage: 45'+2' period 1 -> minute capped at 45
            "competitions": [{
                "competitors": [
                    {"homeAway": "home", "score": "0",
                     "team": {"displayName": "United States"}},
                    {"homeAway": "away", "score": "0",
                     "team": {"displayName": "Belgium"}},
                ],
                "status": {"period": 1, "displayClock": "45'+2'",
                           "type": {"state": "in", "name": "STATUS_IN_PROGRESS"}},
            }],
        },
        {  # halftime -> minute 45
            "competitions": [{
                "competitors": [
                    {"homeAway": "home", "score": "2",
                     "team": {"displayName": "France"}},
                    {"homeAway": "away", "score": "1",
                     "team": {"displayName": "Japan"}},
                ],
                "status": {"period": 1, "displayClock": "0'",
                           "type": {"state": "in", "name": "STATUS_HALFTIME"}},
            }],
        },
        {  # extra time (period 3): regulation over -> flagged, skipped upstream
            "competitions": [{
                "competitors": [
                    {"homeAway": "home", "score": "1",
                     "team": {"displayName": "Spain"}},
                    {"homeAway": "away", "score": "1",
                     "team": {"displayName": "Argentina"}},
                ],
                "status": {"period": 3, "displayClock": "97'",
                           "type": {"state": "in", "name": "STATUS_IN_PROGRESS"}},
            }],
        },
        {  # not started -> excluded
            "competitions": [{
                "competitors": [
                    {"homeAway": "home", "score": "0",
                     "team": {"displayName": "Brazil"}},
                    {"homeAway": "away", "score": "0",
                     "team": {"displayName": "Ghana"}},
                ],
                "status": {"period": 0, "displayClock": "0'",
                           "type": {"state": "pre", "name": "STATUS_SCHEDULED"}},
            }],
        },
    ]}


def test_parse_scoreboard_live_matches_canonical_and_clocked():
    lms = parse_scoreboard(_payload())
    assert len(lms) == 4  # the "pre" event is excluded
    mex = lms[0]
    assert (mex.home, mex.away) == ("Mexico", "England")
    assert (mex.home_score, mex.away_score) == (1, 0)
    assert mex.minute == 67 and mex.period == 2 and mex.in_extra_time is False


def test_parse_scoreboard_caps_first_half_stoppage_and_canonicalizes():
    usa = parse_scoreboard(_payload())[1]
    assert usa.home == "USA"          # canonical_team("United States")
    assert usa.minute == 45           # 45'+2' in period 1 -> eff minute 45


def test_parse_scoreboard_halftime_is_minute_45():
    fra = parse_scoreboard(_payload())[2]
    assert fra.minute == 45


def test_parse_scoreboard_flags_extra_time():
    esp = parse_scoreboard(_payload())[3]
    assert esp.in_extra_time is True


def test_fetch_scoreboard_hits_league_url(monkeypatch):
    seen = {}

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"events": []}

    class FakeClient:
        def get(self, url):
            seen["url"] = url
            return FakeResp()

    payload = espn_live.fetch_scoreboard(client=FakeClient(), league="fifa.world")
    assert payload == {"events": []}
    assert "soccer/fifa.world/scoreboard" in seen["url"]
