from __future__ import annotations

from collections import Counter
from datetime import date

from touchline import config
from touchline.edge.quotes import load_quotes
from touchline.overlay.squad import load_overlay
from touchline.storage.db import Database

from touchline.pipeline import run_price


def register(sub) -> None:
    p = sub.add_parser("price", help="Compute edges vs a quotes CSV and write a report")
    p.add_argument("--quotes", required=True, help="Path to a market quotes CSV")
    p.add_argument("--top", type=int, default=None)
    p.set_defaults(func=run)


def run(args) -> int:
    db = Database(config.DB_PATH)
    db.init_schema()
    ratings = db.load_ratings()
    overlay_path = config.CACHE_DIR / "squad_adjustments.json"
    overlay = load_overlay(overlay_path)
    quotes = load_quotes(args.quotes)
    history = db.all_matches()
    team_games = Counter(t for m in history if m.played
                         for t in (m.home_team, m.away_team))
    fixtures = [(m.home_team, m.away_team, m.match_date, m.venue)
                for m in history if not m.played and m.venue]
    picks, md, js = run_price(
        ratings, overlay, quotes, fixtures, history, dict(team_games),
        as_of=date.today().isoformat(), top_n=args.top,
    )
    out_dir = config.DATA_DIR
    (out_dir / "report.md").write_text(md, encoding="utf-8")
    (out_dir / "report.json").write_text(js, encoding="utf-8")
    print(f"Wrote {len(picks)} ranked picks to {out_dir / 'report.md'}.")
    return 0
