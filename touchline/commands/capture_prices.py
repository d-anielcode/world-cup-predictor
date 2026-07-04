from __future__ import annotations

from touchline import config

from touchline.data.kalshi_read import KalshiReadClient
from touchline.data import kalshi_history
from touchline.storage.db import Database


def register(sub) -> None:
    p = sub.add_parser("capture-prices",
                        help="Backfill settled Kalshi 1X2 pre-kickoff prices into the history store")
    p.set_defaults(func=run)


def run(args) -> int:
    db = Database(config.DB_PATH)
    db.init_schema()
    kickoff_lookup = {
        (m.match_date, frozenset((m.home_team, m.away_team))): m.kickoff
        for m in db.all_matches() if m.kickoff
    }
    client = KalshiReadClient()
    try:
        records = kalshi_history.capture_settled_history(client, kickoff_lookup)
    finally:
        client.close()
    store = config.DATA_DIR / "market_history.jsonl"
    total = kalshi_history.write_jsonl(records, store)
    print(f"Captured {len(records)} settled contracts; "
          f"store now holds {total} -> {store}")
    return 0
