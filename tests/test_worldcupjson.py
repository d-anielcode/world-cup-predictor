import json
from datetime import date, datetime, timezone
from pathlib import Path

from touchline.data.worldcupjson import parse_matches

FIXTURE = Path(__file__).parent / "fixtures" / "worldcupjson_sample.json"


def _load():
    return json.loads(FIXTURE.read_text(encoding="utf-8"))


def test_parses_played_match():
    done = parse_matches(_load())[0]
    assert done.match_date == date(2026, 6, 12)
    assert done.home_team == "USA"      # normalized from "United States"
    assert done.away_team == "Wales"
    assert done.home_goals == 2         # from score.ft
    assert done.away_goals == 1
    assert done.played is True
    assert done.venue == "MetLife Stadium"      # from "ground"
    assert done.stage == "Group A"              # from "group"
    assert done.source == "worldcupjson"
    assert done.competition == "World Cup 2026"  # derived from match year


def test_kickoff_resolved_from_time_and_utc_offset():
    done = parse_matches(_load())[0]
    # "19:00 UTC-4" on 2026-06-12 -> 23:00 UTC
    assert done.kickoff == datetime(2026, 6, 12, 23, 0, tzinfo=timezone.utc)


def test_competition_derived_from_match_year_not_assumed():
    # Guard: if a mirror serves a prior tournament's data, it must not be
    # mislabeled as the current World Cup.
    payload = _load()
    payload["matches"][0]["date"] = "2022-11-21"
    m = parse_matches(payload)[0]
    assert m.competition == "World Cup 2022"


def test_future_match_is_unplayed_with_none_goals():
    fut = parse_matches(_load())[1]
    assert fut.played is False
    assert fut.home_goals is None
    assert fut.away_goals is None
    assert fut.kickoff is not None       # upcoming fixtures still carry a kickoff


def test_knockout_stage_falls_back_to_round_label():
    # Knockout matches carry no "group"; the round name is used as the stage.
    ko = parse_matches(_load())[2]
    assert ko.stage == "Round of 16"


def test_accepts_bare_matches_list():
    # Robustness: a bare list (not wrapped in {"matches": [...]}) parses too.
    payload = _load()["matches"]
    assert len(parse_matches(payload)) == 3


def test_fetch_uses_cache_when_fresh(tmp_path):
    from touchline.data.worldcupjson import fetch_matches
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    (cache_dir / "worldcupjson_matches.json").write_text(
        FIXTURE.read_text(encoding="utf-8"), encoding="utf-8"
    )
    # No client passed; with a high ttl it must not hit the network.
    matches = fetch_matches(cache_dir, ttl_seconds=10_000)
    assert len(matches) == 3


def test_dead_feed_does_not_crash(tmp_path):
    # The live feed can 404/move (worldcupjson.net did in 2026); a dead optional
    # feed must return [] rather than raise.
    import httpx
    from touchline.data.worldcupjson import fetch_matches

    def _raise(*a, **k):
        raise httpx.ConnectError("boom")

    client = httpx.Client()
    client.get = _raise  # type: ignore[assignment]
    assert fetch_matches(tmp_path / "cache", client=client) == []


def test_dead_feed_warns_visibly(tmp_path, capsys):
    # A dead feed must not fail silently: a visible warning goes to stderr so the
    # pipeline doesn't quietly run without live fixtures.
    import httpx
    from touchline.data.worldcupjson import fetch_matches

    def _raise(*a, **k):
        raise httpx.ConnectError("boom")

    client = httpx.Client()
    client.get = _raise  # type: ignore[assignment]
    fetch_matches(tmp_path / "cache", client=client)
    err = capsys.readouterr().err.lower()
    assert "feed" in err and "live" in err
