import argparse

from touchline.commands import ALL_COMMANDS, register_all

EXPECTED = {
    "ingest", "fetch-elo", "fit-ratings", "price", "kalshi-discover", "daily",
    "capture-prices", "backtest-market", "backtest-club", "backtest", "knockouts",
    "backtest-inplay", "inplay",
}


def test_registry_covers_all_commands():
    parser = argparse.ArgumentParser(prog="touchline")
    sub = parser.add_subparsers(dest="command", required=True)
    register_all(sub)
    assert set(sub.choices.keys()) == EXPECTED


def test_every_command_module_has_register_and_run():
    for mod in ALL_COMMANDS:
        assert callable(getattr(mod, "register"))
        assert callable(getattr(mod, "run"))


def test_registered_parsers_bind_run_as_func():
    parser = argparse.ArgumentParser(prog="touchline")
    sub = parser.add_subparsers(dest="command", required=True)
    register_all(sub)
    args = parser.parse_args(["fit-ratings"])
    assert callable(args.func)
