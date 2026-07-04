import warnings
from datetime import date

import pytest

from touchline.pipeline import run_price
from touchline.edge.quotes import MarketQuoteRow
from touchline.models import Match
from touchline.model.ratings import Ratings


def _history():
    return [Match(match_date=date(2026, 6, 1), home_team="Brazil", away_team="France",
                  home_goals=1, away_goals=0, competition="World Cup 2026",
                  stage=None, venue="X", played=True, source="t")]


def _ratings():
    return Ratings(attack={"Brazil": 0.2, "France": 0.1},
                   defense={"Brazil": 0.1, "France": 0.1},
                   home_adv=0.2, rho=-0.05, intercept=0.1)


def test_quote_with_unknown_team_warns():
    # "Congo DR" appears in no history match -> canonicalization gap; must warn.
    quotes = [MarketQuoteRow("Congo DR", "Brazil", "1x2", "home", None, 0.4, "T1")]
    with pytest.warns(UserWarning, match="Congo DR"):
        run_price(_ratings(), {}, quotes, fixtures=[], history=_history(),
                  team_games={}, as_of="2026-07-01")


def test_known_teams_do_not_warn():
    quotes = [MarketQuoteRow("Brazil", "France", "1x2", "home", None, 0.5, "T2")]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        run_price(_ratings(), {}, quotes, fixtures=[], history=_history(),
                  team_games={}, as_of="2026-07-01")
