from __future__ import annotations

from touchline import config

from touchline.data import worldcupjson, intl_results
from touchline.storage.db import Database

from touchline.pipeline import run_ingest, _gather_historical


def register(sub) -> None:
    p = sub.add_parser("ingest", help="Refresh all data sources into SQLite")
    p.set_defaults(func=run)


def run(args) -> int:
    db = Database(config.DB_PATH)
    db.init_schema()
    historical = _gather_historical()
    intl = intl_results.gather(config.CACHE_DIR, since_year=2014)
    live = worldcupjson.fetch_matches(config.CACHE_DIR)
    total = run_ingest(db, historical=historical + intl, live=live)
    print(f"Ingested {total} matches "
          f"({len(historical)} WC, {len(intl)} intl, {len(live)} live).")
    return 0
