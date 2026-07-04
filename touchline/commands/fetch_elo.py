from __future__ import annotations

import httpx

from touchline import config

from touchline.data import elo_scrape


def register(sub) -> None:
    p = sub.add_parser("fetch-elo",
                        help="Scrape current eloratings.net ratings into cache/elo.csv")
    p.set_defaults(func=run)


def run(args) -> int:
    path = config.CACHE_DIR / "elo.csv"
    try:
        table = elo_scrape.fetch_elo()
    except (httpx.HTTPError, ValueError) as e:
        # Resilient like the other feeds: never overwrite a good elo.csv with a
        # failed scrape. The fit falls back to the existing file (or 1500 prior).
        print(f"fetch-elo failed ({e!r}); keeping existing {path}")
        return 1
    n = elo_scrape.write_elo_csv(table, path)
    print(f"Wrote {n} team Elo ratings to {path} "
          f"(top: {', '.join(t for t, _ in sorted(table.items(), key=lambda kv: -kv[1])[:5])}).")
    return 0
