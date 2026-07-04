from __future__ import annotations

import json as _json

from touchline import config
from touchline.data.kalshi_read import KalshiReadClient


def register(sub) -> None:
    p = sub.add_parser("kalshi-discover",
                        help="Dump live Kalshi World Cup markets to confirm the schema")
    p.add_argument("--series", default="KXWCGAME",
                   help="Comma-separated Kalshi series tickers to dump "
                        "(default KXWCGAME, the per-match winner series that `daily` prices)")
    p.set_defaults(func=run)


def run(args) -> int:
    client = KalshiReadClient()
    try:
        all_markets = []
        for series in args.series.split(","):
            series = series.strip()
            markets = client.get_markets(series)
            print(f"Series {series}: {len(markets)} markets")
            all_markets.extend(markets)
    finally:
        client.close()
    out = config.DATA_DIR / "kalshi_discover.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(_json.dumps(all_markets, indent=2), encoding="utf-8")
    print(f"\nWrote {len(all_markets)} markets to {out}")
    priced = [m for m in all_markets if m.get("yes_bid_dollars")]
    for m in priced[:12]:
        print(f"  {m.get('yes_sub_title'):16s} yes_bid={m.get('yes_bid_dollars')} "
              f"yes_ask={m.get('yes_ask_dollars')}  ticker={m.get('ticker')}")
    return 0
