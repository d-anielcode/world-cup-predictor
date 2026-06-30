from touchline.data.kalshi_quotes import parse_advance_market, settled_advancers


def _mkt(title, sub, bid="0.85", ask="0.91", result=None):
    raw = {"title": title, "yes_sub_title": sub,
           "yes_bid_dollars": bid, "yes_ask_dollars": ask, "ticker": "T"}
    if result is not None:
        raw["result"] = result
    return raw


def test_parse_home_side():
    q = parse_advance_market(_mkt("France vs Sweden: To Advance", "France advances"))
    assert q is not None
    assert (q.home, q.away) == ("France", "Sweden")
    assert q.market_type == "advance"
    assert q.side == "home"
    assert q.line is None
    assert q.price == 0.88  # midpoint of 0.85/0.91


def test_parse_away_side():
    q = parse_advance_market(_mkt("France vs Sweden: To Advance", "Sweden advances"))
    assert q.side == "away"


def test_non_advance_title_is_none():
    assert parse_advance_market(_mkt("France vs Sweden Winner", "France")) is None


def test_blank_subtitle_is_none():
    assert parse_advance_market(_mkt("France vs Sweden: To Advance", "")) is None


def test_subtitle_team_not_in_match_is_none():
    assert parse_advance_market(
        _mkt("France vs Sweden: To Advance", "Belgium advances")) is None


def test_settled_advancers_reads_yes_side(monkeypatch):
    markets = [
        _mkt("France vs Sweden: To Advance", "France advances", result="yes"),
        _mkt("France vs Sweden: To Advance", "Sweden advances", result="no"),
        _mkt("Spain vs Austria: To Advance", "Austria advances", result="yes"),
        _mkt("Spain vs Austria: To Advance", "Spain advances", result="no"),
    ]

    class FakeClient:
        def get_markets(self, series, status=None):
            assert status == "settled"
            return markets
        def close(self):
            pass

    out = settled_advancers(FakeClient())
    assert out == {("France", "Sweden"): "France", ("Spain", "Austria"): "Austria"}
