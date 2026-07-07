from __future__ import annotations

from collections import Counter
from datetime import date, datetime, timezone

from touchline import config

from touchline.data import worldcupjson, intl_results
from touchline.data import elo_scrape
from touchline.data import kalshi_quotes
from touchline.data.elo import EloTable, load_elo
from touchline.model.fit import fit_ratings
from touchline.overlay.squad import load_overlay
from touchline.storage.db import Database

from touchline.pipeline import run_ingest, _gather_historical, run_daily


def register(sub) -> None:
    p = sub.add_parser("daily", help="Full pipeline: ingest, fit, fetch Kalshi, write report")
    p.add_argument("--skip-refresh", action="store_true",
                   help="Use the existing DB/ratings instead of re-ingesting and re-fitting")
    p.set_defaults(func=run)


def run(args) -> int:
    db = Database(config.DB_PATH)
    db.init_schema()
    if not args.skip_refresh:
        historical = _gather_historical()
        intl = intl_results.gather(config.CACHE_DIR, since_year=2014)
        live = worldcupjson.fetch_matches(config.CACHE_DIR)
        run_ingest(db, historical=historical + intl, live=live)
        elo_path = config.CACHE_DIR / "elo.csv"
        # Refresh the Elo prior alongside the results feeds — a stale prior once sat
        # 17 days behind mid-tournament. Failure keeps the existing file (warned).
        elo_scrape.refresh_elo_csv(elo_path)
        elo = load_elo(elo_path) if elo_path.is_file() else EloTable()
        db.save_ratings(fit_ratings(db.all_matches(), elo, half_life_days=900,
                                    prior_weight=0.05, as_of=date.today()))
    ratings = db.load_ratings()
    overlay = load_overlay(config.CACHE_DIR / "squad_adjustments.json")
    history = db.all_matches()
    team_games = Counter(t for m in history if m.played for t in (m.home_team, m.away_team))
    # Upcoming fixtures with a known venue, excluding games that have already
    # kicked off: Kalshi quotes live in-play odds once a match starts, and the
    # pre-match model isn't calibrated for in-play state. Kickoff times come from
    # openfootball (UTC); a fixture with no known kickoff falls back to included.
    now = datetime.now(timezone.utc)
    fixtures = [(m.home_team, m.away_team, m.match_date, m.venue)
                for m in history if not m.played and m.venue
                and (m.kickoff is None or m.kickoff > now)]
    quotes = kalshi_quotes.fetch_quotes()
    md_path, _ = run_daily(ratings, overlay, quotes, fixtures, history,
                           dict(team_games), as_of=date.today().isoformat(),
                           out_dir=config.DATA_DIR / "reports")
    print(f"Priced {len(quotes)} Kalshi markets across "
          f"{len({(q.home, q.away) for q in quotes})} matches -> {md_path}")
    return 0
