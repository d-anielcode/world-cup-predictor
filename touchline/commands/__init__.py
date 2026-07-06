"""Subcommand registry. Adding a command = adding a module here + one list entry —
no edits to cli.py, no collisions between features."""
from touchline.commands import (
    ingest, fetch_elo, fit_ratings, price, kalshi_discover, daily,
    capture_prices, backtest_market, backtest_club, backtest, knockouts,
    backtest_inplay, inplay,
)

ALL_COMMANDS = [
    ingest, fetch_elo, fit_ratings, price, kalshi_discover, daily,
    capture_prices, backtest_market, backtest_club, backtest, knockouts,
    backtest_inplay, inplay,
]


def register_all(sub) -> None:
    for mod in ALL_COMMANDS:
        mod.register(sub)
