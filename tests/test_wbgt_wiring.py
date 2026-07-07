from datetime import date, datetime

from touchline.data.weather import wbgt_for_fixture
from touchline.commands.knockouts import tie_advance
from touchline.model.ratings import Ratings
from touchline.models import Match

KICKOFF = datetime(2026, 7, 6, 21, 0)


class _NoCallClient:
    def get(self, *a, **k):
        raise AssertionError("network must not be touched")
    def close(self):
        pass


class _FakeResp:
    def __init__(self, payload): self._p = payload
    def raise_for_status(self): pass
    def json(self): return self._p


class _HotClient:
    """Open-Meteo stand-in: 35C at 60% RH at kickoff hour -> WBGT ~ 31C (hot)."""
    def get(self, *a, **k):
        return _FakeResp({"hourly": {
            "time": ["2026-07-06T21:00"],
            "temperature_2m": [35.0],
            "relative_humidity_2m": [60.0]}})
    def close(self): pass


def test_roofed_ac_venue_returns_none_without_fetch(tmp_path):
    # AT&T Stadium (Dallas) is climate-controlled: heat never applies, no network.
    assert wbgt_for_fixture("Dallas (Arlington)", KICKOFF, tmp_path, client=_NoCallClient()) is None


def test_unknown_venue_and_missing_kickoff_return_none(tmp_path):
    assert wbgt_for_fixture("Narnia Dome", KICKOFF, tmp_path, client=_NoCallClient()) is None
    assert wbgt_for_fixture("Seattle", None, tmp_path, client=_NoCallClient()) is None


def test_outdoor_venue_fetches_wbgt(tmp_path):
    w = wbgt_for_fixture("Seattle", KICKOFF, tmp_path, client=_HotClient())
    assert w is not None and w > 26.0  # above the heat threshold


def test_weather_failure_is_swallowed(tmp_path):
    class _Boom:
        def get(self, *a, **k): raise __import__("httpx").ConnectError("down")
        def close(self): pass
    assert wbgt_for_fixture("Seattle", KICKOFF, tmp_path, client=_Boom()) is None


def _ratings():
    return Ratings(attack={"A": 0.3, "B": 0.0}, defense={"A": 0.1, "B": 0.0},
                   home_adv=0.2, rho=-0.05, intercept=0.2)


def _history():
    return [Match(match_date=date(2026, 7, 6), home_team="A", away_team="B",
                  home_goals=None, away_goals=None, competition="World Cup 2026",
                  stage="Round of 16", venue="Miami (Miami Gardens)", played=False,
                  source="t", kickoff=KICKOFF)]


def test_tie_advance_heat_pulls_toward_coin_flip():
    r = _ratings()
    cool, _ = tie_advance(r, "A", "B", _history(), wbgt_fn=lambda v, k: None)
    hot, _ = tie_advance(r, "A", "B", _history(), wbgt_fn=lambda v, k: 32.0)
    # Heat scales BOTH sides' goals down -> fewer decisive results -> the favorite's
    # to-advance edge shrinks toward the 50/50 shootout.
    fav_cool = max(cool.values())
    fav_hot = max(hot.values())
    assert fav_hot < fav_cool


def test_aware_kickoff_matches_naive_payload_times(tmp_path):
    # DB kickoffs are timezone-aware UTC; Open-Meteo hourly times are naive GMT
    # strings. The nearest-hour match must normalize instead of raising TypeError.
    from datetime import timezone as _tz
    aware = datetime(2026, 7, 6, 21, 0, tzinfo=_tz.utc)
    w = wbgt_for_fixture("Seattle", aware, tmp_path, client=_HotClient())
    assert w is not None and w > 26.0


def test_any_unexpected_error_is_swallowed(tmp_path):
    # The never-raises contract must hold even for exception types we didn't foresee.
    class _Weird:
        def get(self, *a, **k): raise TypeError("surprise")
        def close(self): pass
    assert wbgt_for_fixture("Seattle", KICKOFF, tmp_path, client=_Weird()) is None
