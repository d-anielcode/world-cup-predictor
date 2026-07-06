from touchline.data import statsbomb


def test_intl_tournaments_pinned():
    # (competition_id, season_id, label) — men's international tournaments with
    # public event data. Labels are unique (used as walk-forward group keys).
    assert len(statsbomb.INTL_TOURNAMENTS) >= 3
    labels = [t[2] for t in statsbomb.INTL_TOURNAMENTS]
    assert len(set(labels)) == len(labels)
    assert (43, 3, "World Cup 2018") in statsbomb.INTL_TOURNAMENTS
    assert (43, 106, "World Cup 2022") in statsbomb.INTL_TOURNAMENTS
