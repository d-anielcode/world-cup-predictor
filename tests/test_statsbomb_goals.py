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
