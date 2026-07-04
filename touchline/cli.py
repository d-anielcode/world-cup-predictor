from __future__ import annotations

import argparse
import json as _json
from collections import Counter
from datetime import date, datetime, timezone

from touchline import config
import httpx

from touchline.data import worldcupjson, intl_results
from touchline.data import elo_scrape
from touchline.data.kalshi_read import KalshiReadClient
from touchline.data import kalshi_quotes
from touchline.data import kalshi_history
from touchline.data import footballdata
from touchline.data.venues import is_host_country
from touchline.data.elo import EloTable, load_elo
from touchline.edge.model_lookup import model_prob
from touchline.edge.quotes import load_quotes
from touchline.model.fit import fit_ratings
from touchline.model.price_fixture import price_fixture
from touchline.model.factors import FactorContext
from touchline.model.knockout import advance_probs
from touchline.backtest.market import score_vs_market, score_binary_vs_market
from touchline.overlay.squad import load_overlay
from touchline.backtest.harness import backtest as run_backtest
from touchline.backtest.calibrate import calibrate
from touchline.storage.db import Database

# Re-exported for back-compat: tests and external callers import these from
# touchline.cli; the implementations live in touchline.pipeline.
from touchline.pipeline import run_ingest, _gather_historical, run_price, run_daily


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="touchline")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="Refresh all data sources into SQLite")
    sub.add_parser("fetch-elo",
                   help="Scrape current eloratings.net ratings into cache/elo.csv")
    fit_p = sub.add_parser("fit-ratings", help="Fit Dixon-Coles ratings from stored matches")
    # Defaults calibrated via `backtest --calibrate` on 2018+ WC matches
    # (best log-loss at half_life=900, prior_weight=0.05; longer memory wins for
    # stable national teams). Re-run calibration as the dataset grows.
    fit_p.add_argument("--half-life-days", type=float, default=900.0)
    fit_p.add_argument("--prior-weight", type=float, default=0.05)
    price_p = sub.add_parser("price", help="Compute edges vs a quotes CSV and write a report")
    price_p.add_argument("--quotes", required=True, help="Path to a market quotes CSV")
    price_p.add_argument("--top", type=int, default=None)
    disc_p = sub.add_parser("kalshi-discover",
                            help="Dump live Kalshi World Cup markets to confirm the schema")
    disc_p.add_argument("--series", default="KXWCGAME",
                        help="Comma-separated Kalshi series tickers to dump "
                             "(default KXWCGAME, the per-match winner series that `daily` prices)")
    daily_p = sub.add_parser("daily", help="Full pipeline: ingest, fit, fetch Kalshi, write report")
    daily_p.add_argument("--skip-refresh", action="store_true",
                         help="Use the existing DB/ratings instead of re-ingesting and re-fitting")
    sub.add_parser("capture-prices",
                   help="Backfill settled Kalshi 1X2 pre-kickoff prices into the history store")
    sub.add_parser("backtest-market",
                   help="Score the model against the captured market prices (vs realized outcomes)")
    club_p = sub.add_parser("backtest-club",
                            help="Backtest the model vs bookmaker closing odds on a club league")
    club_p.add_argument("--league", default="E0", help="football-data code (E0=EPL, SP1=LaLiga, ...)")
    club_p.add_argument("--seasons", default="2425,2526",
                        help="comma-separated football-data season codes; the last is evaluated")
    club_p.add_argument("--half-life-days", type=float, default=365.0)
    club_p.add_argument("--prior-weight", type=float, default=0.05)
    bt_p = sub.add_parser("backtest", help="Score the model on completed matches")
    bt_p.add_argument("--eval-start", default="2018-01-01",
                      help="Only score matches on/after this ISO date")
    bt_p.add_argument("--half-life-days", type=float, default=900.0)
    bt_p.add_argument("--prior-weight", type=float, default=0.05)
    bt_p.add_argument("--calibrate", action="store_true",
                      help="Grid-search half-life x prior-weight")
    ko_p = sub.add_parser("knockouts",
                          help="Knockout to-advance board: model (50/50 draw split) vs the "
                               "KXWCADVANCE market; --grade scores settled ties on advancement")
    ko_p.add_argument("--grade", action="store_true",
                      help="Grade settled knockout ties on who advanced (instead of the live board)")
    ko_p.add_argument("--min-advance", type=float, default=0.60,
                      help="Flag a side as a PICK at/above this to-advance probability")
    args = parser.parse_args(argv)

    if args.command == "ingest":
        db = Database(config.DB_PATH)
        db.init_schema()
        historical = _gather_historical()
        intl = intl_results.gather(config.CACHE_DIR, since_year=2014)
        live = worldcupjson.fetch_matches(config.CACHE_DIR)
        total = run_ingest(db, historical=historical + intl, live=live)
        print(f"Ingested {total} matches "
              f"({len(historical)} WC, {len(intl)} intl, {len(live)} live).")
        return 0

    if args.command == "fetch-elo":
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

    if args.command == "fit-ratings":
        db = Database(config.DB_PATH)
        db.init_schema()
        matches = db.all_matches()
        if not matches:
            print("No matches in the database. Run `touchline ingest` first.")
            return 1
        elo_path = config.CACHE_DIR / "elo.csv"
        elo = load_elo(elo_path) if elo_path.is_file() else EloTable()
        ratings = fit_ratings(
            matches, elo,
            half_life_days=args.half_life_days,
            prior_weight=args.prior_weight,
            as_of=date.today(),
        )
        db.save_ratings(ratings)
        print(f"Fit ratings for {len(ratings.attack)} teams "
              f"(home_adv={ratings.home_adv:.3f}, rho={ratings.rho:.3f}).")
        return 0

    if args.command == "price":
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

    if args.command == "kalshi-discover":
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

    if args.command == "capture-prices":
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

    if args.command == "backtest-market":
        store = config.DATA_DIR / "market_history.jsonl"
        records = kalshi_history.read_jsonl(store)
        if not records:
            print("No captured prices. Run `touchline capture-prices` first.")
            return 1
        by_game: dict[tuple, list] = {}
        for r in records:
            by_game.setdefault((r["date"], r["home"], r["away"]), []).append(r)
        db = Database(config.DB_PATH)
        db.init_schema()
        elo_path = config.CACHE_DIR / "elo.csv"
        elo = load_elo(elo_path) if elo_path.is_file() else EloTable()
        played = sorted([m for m in db.all_matches()
                         if m.played and m.home_goals is not None],
                        key=lambda m: m.match_date)
        fits: dict = {}
        games_1x2 = []
        binary: dict[str, list] = {"handicap": [], "total": [], "btts": []}
        for (d, home, away), recs in by_game.items():
            gd = date.fromisoformat(d)
            if gd not in fits:
                prior = [p for p in played if p.match_date < gd]
                if not prior:
                    continue
                fits[gd] = fit_ratings(prior, elo, half_life_days=900.0,
                                       prior_weight=0.05, as_of=gd)
            r = fits[gd]
            host = is_host_country(home)
            tlines = sorted({rc["line"] for rc in recs
                             if rc["market_type"] == "total" and rc["line"] is not None})
            hlines = sorted({rc["line"] for rc in recs
                             if rc["market_type"] == "handicap" and rc["line"] is not None})
            probs = price_fixture(r, home, away, apply_home_adv=host,
                                  ctx=FactorContext(home_is_host=host),
                                  total_lines=tlines or None, handicap_lines=hlines or None)
            sides = {rc["side"]: rc for rc in recs if rc["market_type"] == "1x2"}
            if {"home", "draw", "away"} <= set(sides):
                winner = next((s for s in ("home", "draw", "away")
                               if sides[s].get("result") == "yes"), None)
                if winner is not None:
                    games_1x2.append({
                        "outcome": {"home": 0, "draw": 1, "away": 2}[winner],
                        "model": (probs.home, probs.draw, probs.away),
                        "market": (sides["home"]["market_price"],
                                   sides["draw"]["market_price"],
                                   sides["away"]["market_price"]),
                    })
            for rc in recs:
                mt = rc["market_type"]
                if mt not in binary or rc.get("result") not in ("yes", "no"):
                    continue
                try:
                    mp = model_prob(probs, mt, rc["side"], rc["line"])
                except (KeyError, ValueError):
                    continue
                binary[mt].append({"model": mp, "market": rc["market_price"],
                                   "outcome": 1 if rc["result"] == "yes" else 0})
        if not games_1x2 and not any(binary.values()):
            print("No scoreable contracts (need results and prior matches).")
            return 1
        res = score_vs_market(games_1x2)
        verdict = "model beats" if res.model_brier < res.market_brier else "market beats"
        print(f"Model vs Market — 1X2 on {res.n} settled games:")
        print(f"  Brier model {res.model_brier:.4f} vs market {res.market_brier:.4f} "
              f"({verdict});  log_loss {res.model_log_loss:.4f} vs {res.market_log_loss:.4f}; "
              f"top-pick {res.model_top_acc:.0%} vs {res.market_top_acc:.0%}")
        if res.n_bets:
            print(f"    value bets: {res.n_bets}, P&L ${res.model_pnl:+.2f}/$1 "
                  f"({res.model_pnl / res.n_bets * 100:+.1f}% ROI)")
        print("\nBy market type (binary; Brier model vs market, lower=better):")
        for mt in ("handicap", "total", "btts"):
            recs = binary[mt]
            if not recs:
                continue
            b = score_binary_vs_market(mt, recs)
            v = "model beats" if b.model_brier < b.market_brier else "market beats"
            roi = (b.model_pnl / b.n_bets * 100) if b.n_bets else 0.0
            print(f"  {mt:9s} n={b.n:3d}: model {b.model_brier:.4f} vs market "
                  f"{b.market_brier:.4f} ({v});  {b.n_bets} bets {roi:+.1f}% ROI")
        return 0

    if args.command == "backtest-club":
        seasons = [s.strip() for s in args.seasons.split(",")]
        per_season = {s: footballdata.fetch_season(args.league, s, config.CACHE_DIR)
                      for s in seasons}
        train_all = [m for s in seasons for m, _ in per_season[s]]
        eval_set = sorted(per_season[seasons[-1]], key=lambda fo: fo[0].match_date)
        fits: dict = {}
        games = []
        for m, (oh, od, oa) in eval_set:
            if m.match_date not in fits:
                prior = [p for p in train_all if p.match_date < m.match_date]
                if not prior:
                    continue
                fits[m.match_date] = fit_ratings(
                    prior, EloTable(), half_life_days=args.half_life_days,
                    prior_weight=args.prior_weight, as_of=m.match_date)
            r = fits[m.match_date]
            probs = price_fixture(r, m.home_team, m.away_team,
                                  apply_home_adv=True, ctx=FactorContext())
            o = (0 if m.home_goals > m.away_goals
                 else 1 if m.home_goals == m.away_goals else 2)
            games.append({"outcome": o,
                          "model": (probs.home, probs.draw, probs.away),
                          "market": (1 / oh, 1 / od, 1 / oa)})  # vig-laden implied probs
        if not games:
            print("No eval games (need prior matches before the eval season).")
            return 1
        res = score_vs_market(games)
        verdict = "model beats" if res.model_brier < res.market_brier else "market beats"
        print(f"Club model vs bookmaker close — {args.league}, eval season "
              f"{seasons[-1]} on {res.n} games:")
        print(f"  Brier        model {res.model_brier:.4f} vs market "
              f"{res.market_brier:.4f}   ({verdict})")
        print(f"  log_loss     model {res.model_log_loss:.4f} vs market "
              f"{res.market_log_loss:.4f}")
        print(f"  top-pick acc model {res.model_top_acc:.0%} vs market "
              f"{res.market_top_acc:.0%}")
        if res.n_bets:
            print(f"  value bets   {res.n_bets}, P&L {res.model_pnl:+.2f}/$1 "
                  f"({res.model_pnl / res.n_bets * 100:+.1f}% ROI)")
        return 0

    if args.command == "backtest":
        db = Database(config.DB_PATH)
        db.init_schema()
        matches = db.all_matches()
        elo_path = config.CACHE_DIR / "elo.csv"
        elo = load_elo(elo_path) if elo_path.is_file() else EloTable()
        eval_start = date.fromisoformat(args.eval_start)
        if args.calibrate:
            res = calibrate(matches, eval_start=eval_start, elo=elo,
                            half_lifes=[180.0, 360.0, 540.0, 900.0],
                            prior_weights=[0.01, 0.05, 0.2, 0.5])
            print("Calibration grid (half_life, prior_weight, log_loss):")
            for hl, pw, ll in sorted(res.grid, key=lambda r: r[2]):
                print(f"  hl={hl:>6} pw={pw:<5} log_loss={ll:.4f}")
            print(f"Best: half_life={res.best_half_life}, "
                  f"prior_weight={res.best_prior_weight}, log_loss={res.best_log_loss:.4f}")
        else:
            res = run_backtest(matches, eval_start=eval_start,
                               half_life_days=args.half_life_days,
                               prior_weight=args.prior_weight, elo=elo)
            print(f"Backtest on {res.n_matches} matches "
                  f"(>= {args.eval_start}): Brier={res.brier:.4f}, "
                  f"log_loss={res.log_loss:.4f} "
                  f"(uniform baseline: Brier=0.6667, log_loss=1.0986).")
            print("  Market calibration (model_avg vs actual; Brier vs base):")
            for name, ms in res.markets.items():
                verdict = "beats" if ms.brier < ms.base_brier else "below"
                print(f"    {name:10s} acc={ms.accuracy:.0%} "
                      f"calib_gap={ms.calibration_gap:+.3f} "
                      f"Brier={ms.brier:.4f} (base {ms.base_brier:.4f}) {verdict}")
        return 0

    if args.command == "daily":
        db = Database(config.DB_PATH)
        db.init_schema()
        if not args.skip_refresh:
            historical = _gather_historical()
            intl = intl_results.gather(config.CACHE_DIR, since_year=2014)
            live = worldcupjson.fetch_matches(config.CACHE_DIR)
            run_ingest(db, historical=historical + intl, live=live)
            elo_path = config.CACHE_DIR / "elo.csv"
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

    if args.command == "knockouts":
        db = Database(config.DB_PATH)
        db.init_schema()
        ratings = db.load_ratings()
        # Knockouts are at neutral venues; the listed "home" side is nominal, so price
        # with apply_home_adv=False to match the historical KO calibration.
        if args.grade:
            actual = kalshi_quotes.settled_advancers()
            if not actual:
                print("No settled KXWCADVANCE markets yet.")
                return 0
            hits = n = 0
            print("KNOCKOUT GRADING — model to-advance favorite vs who advanced")
            for (home, away), adv in sorted(actual.items()):
                a = advance_probs(price_fixture(ratings, home, away,
                                                apply_home_adv=False, ctx=FactorContext()))
                fav, favp = (home, a.home) if a.home >= a.away else (away, a.away)
                ok = fav == adv
                n += 1; hits += ok
                print(f"  {home} v {away}: advanced {adv} | model favored {fav} {favp:.0%} "
                      f"-> {'HIT' if ok else 'MISS'}")
            print(f"\nModel to-advance favorite: {hits}/{n} = {hits / n:.0%}")
            return 0
        market: dict[tuple[str, str], dict[str, float]] = {}
        for q in kalshi_quotes.fetch_advance_quotes():
            market.setdefault((q.home, q.away), {})[q.side] = q.price
        if not market:
            print("No live KXWCADVANCE markets with prices (knockout markets may be illiquid).")
            return 0
        print(f"KNOCKOUT TO-ADVANCE — model (50/50 draw split) vs KXWCADVANCE  [{len(market)} ties]")
        print("| Tie | Advances | Model | Market | Verdict |")
        print("|---|---|---|---|---|")
        for (home, away) in sorted(market):
            a = advance_probs(price_fixture(ratings, home, away,
                                            apply_home_adv=False, ctx=FactorContext()))
            fav, favp = (home, a.home) if a.home >= a.away else (away, a.away)
            mp = market[(home, away)].get("home" if fav == home else "away", 0.0)
            verdict = "PICK" if favp >= args.min_advance else "no bet"
            print(f"| {home} v {away} | {fav} | {favp:.0%} | {mp:.0%} | {verdict} |")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
