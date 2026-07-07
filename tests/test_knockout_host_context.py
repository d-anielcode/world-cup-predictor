from datetime import date

from touchline.data.venues import get_venue
from touchline.commands.knockouts import tie_advance
from touchline.model.ratings import Ratings
from touchline.models import Match


def test_get_venue_matches_city_style_feed_names():
    # The live feed labels venues by city; the table is keyed by stadium name.
    assert get_venue("Mexico City").name == "Estadio Azteca"
    assert get_venue("Seattle").name == "Lumen Field"
    assert get_venue("Dallas (Arlington)").name == "AT&T Stadium"
    assert get_venue("Boston (Foxborough)").name == "Gillette Stadium"
    assert get_venue("New York/New Jersey (East Rutherford)").name == "MetLife Stadium"


def test_get_venue_unknown_still_raises():
    import pytest
    with pytest.raises(KeyError):
        get_venue("Narnia Dome")


def _ratings():
    # England slightly stronger than Mexico on neutral ratings.
    return Ratings(attack={"Mexico": 0.05, "England": 0.25},
                   defense={"Mexico": 0.05, "England": 0.15},
                   home_adv=0.25, rho=-0.05, intercept=0.2)


def _history_with_fixture():
    return [
        # DECOY: an old played meeting of the same pair at a foreign venue. Must NOT
        # be picked over the upcoming fixture (this was a real bug: USA v Belgium
        # matched their 2014 tie in Salvador instead of the 2026 fixture).
        Match(match_date=date(2024, 3, 26), home_team="England", away_team="Mexico",
              home_goals=1, away_goals=0, competition="Friendly", stage=None,
              venue="Wembley Stadium, London", played=True, source="t"),
        # a played match so history isn't empty
        Match(match_date=date(2026, 6, 24), home_team="Mexico", away_team="South Korea",
              home_goals=2, away_goals=1, competition="World Cup 2026", stage="Group A",
              venue="Mexico City", played=True, source="t"),
        # the upcoming R16 tie at Estadio Azteca (city-style venue string, as the feed stores it)
        Match(match_date=date(2026, 7, 5), home_team="Mexico", away_team="England",
              home_goals=None, away_goals=None, competition="World Cup 2026",
              stage="Round of 16", venue="Mexico City", played=False, source="t"),
    ]


def test_tie_advance_applies_host_venue_context():
    r = _ratings()
    neutral, _ = tie_advance(r, "Mexico", "England", history=[])       # no fixture -> neutral
    hosted, note = tie_advance(r, "Mexico", "England", history=_history_with_fixture())
    # Host boost + England unacclimatized at 2,240m must raise Mexico's advance prob.
    assert hosted["Mexico"] > neutral["Mexico"]
    assert hosted["England"] < neutral["England"]
    assert abs(hosted["Mexico"] + hosted["England"] - 1.0) < 1e-9
    assert note == "Mexico City"  # the UPCOMING fixture's venue, not the 2024 Wembley decoy


def test_tie_advance_orientation_safe():
    # Asking with the pair flipped must give the same per-team numbers.
    r = _ratings()
    a, _ = tie_advance(r, "Mexico", "England", history=_history_with_fixture())
    b, _ = tie_advance(r, "England", "Mexico", history=_history_with_fixture())
    assert abs(a["Mexico"] - b["Mexico"]) < 1e-12
    assert abs(a["England"] - b["England"]) < 1e-12


def test_tie_advance_prefers_world_cup_fixture_over_other_upcoming():
    # The intl feed can carry a FUTURE non-WC meeting of the same pair (e.g. a
    # Nations League date); the WC fixture must win even if the other is earlier.
    r = _ratings()
    history = [
        Match(match_date=date(2026, 7, 2), home_team="Mexico", away_team="England",
              home_goals=None, away_goals=None, competition="UEFA Nations League",
              stage=None, venue="Wembley Stadium, London", played=False, source="t"),
        Match(match_date=date(2026, 7, 5), home_team="Mexico", away_team="England",
              home_goals=None, away_goals=None, competition="World Cup 2026",
              stage="Round of 16", venue="Mexico City", played=False, source="t"),
    ]
    _, note = tie_advance(r, "Mexico", "England", history)
    assert note == "Mexico City"


def test_tie_advance_neutral_when_only_non_wc_meeting_exists():
    # Bracket not materialized: the only upcoming meeting is a Nations League date.
    # A WC tool must fall back to NEUTRAL, not borrow the non-WC venue.
    r = _ratings()
    history = [
        Match(match_date=date(2026, 7, 2), home_team="Mexico", away_team="England",
              home_goals=None, away_goals=None, competition="UEFA Nations League",
              stage=None, venue="Wembley Stadium, London", played=False, source="t"),
    ]
    probs, note = tie_advance(r, "Mexico", "England", history)
    assert note == ""  # neutral fallback
