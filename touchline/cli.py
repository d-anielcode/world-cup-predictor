from __future__ import annotations

import argparse

# Re-exported for back-compat: tests and external callers import these from
# touchline.cli; the implementations live in touchline.pipeline.
from touchline.pipeline import run_ingest, _gather_historical, run_price, run_daily
from touchline.commands import register_all


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="touchline")
    sub = parser.add_subparsers(dest="command", required=True)
    register_all(sub)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
