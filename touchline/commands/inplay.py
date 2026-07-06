"""Live in-play measurement loop. Flags are DECISION SUPPORT, not bet tickets:
log first, grade later, believe only a graded record (pre-match lesson: the
market beat the model on every market type at the close)."""
from __future__ import annotations

import json
import time
from dataclasses import asdict
from datetime import date
from pathlib import Path

from touchline import config
from touchline.data import kalshi_quotes
from touchline.data.espn_live import fetch_scoreboard, parse_scoreboard
from touchline.data.kalshi_read import KalshiReadClient
from touchline.data.statsbomb import load_goal_times
from touchline.edge.context import build_context
from touchline.edge.inplay_flags import (
    NoTradeWindow, evaluate_live, orient_to_quotes, prematch_lambdas,
)
from touchline.model.inplay import fit_decay
from touchline.storage.db import Database


def register(sub) -> None:
    p = sub.add_parser("inplay",
                       help="Live in-play model-vs-Kalshi measurement loop")
    p.add_argument("--interval", type=float, default=30.0,
                   help="Poll interval seconds")
    p.add_argument("--threshold", type=float, default=0.10,
                   help="Min |model - mid| to flag")
    p.add_argument("--window", type=float, default=120.0,
                   help="No-trade window seconds after any state change")
    p.add_argument("--once", action="store_true", help="Single poll, then exit")
    p.add_argument("--grade", action="store_true",
                   help="Grade logged flags vs settled markets and exit")
    p.set_defaults(func=run)


def poll_once(decay, live_matches, quotes, lambdas, threshold, log_path,
              clear: dict) -> list:
    """Evaluate one poll's live matches. `lambdas` maps (home, away) (quote
    orientation) -> (lam, mu); `clear` maps the same key -> False when the
    no-trade window suppresses flags. Snapshots are appended to `log_path`;
    only unsuppressed flags are returned as actionable."""
    actionable = []
    log_path = Path(log_path)
    for lm in live_matches:
        if lm.in_extra_time:
            continue   # regulation markets are decided; nothing to price
        key = (lm.home, lm.away)
        if key not in lambdas:
            continue
        lam, mu = lambdas[key]
        snapshot, flags = evaluate_live(decay, lam, mu, lm, quotes, threshold)
        if not snapshot["markets"]:
            continue   # no Kalshi quotes joined -> nothing measurable
        ok = clear.get(key, False)
        record = {"ts": time.time(), "date": date.today().isoformat(),
                  "snapshot": snapshot,
                  "flags": [{**asdict(f), "suppressed": not ok} for f in flags]}
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        if ok:
            actionable.extend(flags)
    return actionable


def grade_flags(log_lines: list[dict], results: dict[str, str]) -> list[dict]:
    """First unsuppressed flag per (ticker, direction), P&L per $1 payout at the
    executable price: buy_yes costs ask; buy_no costs 1 - bid."""
    first: dict[tuple[str, str], dict] = {}
    for line in log_lines:
        for f in line.get("flags") or []:
            if f.get("suppressed"):
                continue
            k = (f["ticker"], f["direction"])
            if k not in first:
                first[k] = f
    graded = []
    for (ticker, direction), f in first.items():
        result = results.get(ticker)
        if result not in ("yes", "no"):
            continue   # unsettled or unknown
        if direction == "buy_yes":
            cost, won = f["ask"], result == "yes"
        else:
            cost, won = 1.0 - f["bid"], result == "no"
        if not 0.0 < cost < 1.0:
            continue   # unexecutable at log time (no book on that side)
        graded.append({"ticker": ticker, "direction": direction,
                       "market_type": f["market_type"], "side": f["side"],
                       "cost": round(cost, 4),
                       "pnl": round((1.0 if won else 0.0) - cost, 4)})
    return graded


def _settled_results(tickers: set[str]) -> dict[str, str]:
    """ticker -> 'yes'/'no' from settled Kalshi markets, queried per series root."""
    roots = {t.split("-", 1)[0] for t in tickers if t}
    out: dict[str, str] = {}
    client = KalshiReadClient()
    try:
        for root in sorted(roots):
            for raw in client.get_markets(root, status="settled"):
                if raw.get("ticker") in tickers and raw.get("result") in ("yes", "no"):
                    out[raw["ticker"]] = raw["result"]
    finally:
        client.close()
    return out


def _run_grade() -> int:
    log_path = Path(config.INPLAY_LOG)
    if not log_path.is_file():
        print("No in-play log yet.")
        return 0
    lines = [json.loads(x) for x in
             log_path.read_text(encoding="utf-8").splitlines() if x.strip()]
    tickers = {f["ticker"] for ln in lines for f in ln.get("flags") or []
               if not f.get("suppressed")}
    if not tickers:
        print("No unsuppressed flags logged yet.")
        return 0
    graded = grade_flags(lines, _settled_results(tickers))
    if not graded:
        print(f"{len(tickers)} flagged tickers, none settled yet.")
        return 0
    total = sum(g["pnl"] for g in graded)
    wins = sum(1 for g in graded if g["pnl"] > 0)
    print(f"Graded {len(graded)} first-flags: total P&L per $1 stakes "
          f"{total:+.2f}, hit rate {wins}/{len(graded)}.")
    by_type: dict[str, list] = {}
    for g in graded:
        by_type.setdefault(g["market_type"], []).append(g["pnl"])
    for mt, pnls in sorted(by_type.items()):
        print(f"  {mt:14s} n={len(pnls):3d} pnl={sum(pnls):+.2f}")
    return 0


def run(args) -> int:
    if args.grade:
        return _run_grade()

    db = Database(config.DB_PATH)
    db.init_schema()
    ratings = db.load_ratings()
    history = db.all_matches()
    print("Fitting decay model on the StatsBomb pool...")
    decay = fit_decay(load_goal_times(config.CACHE_DIR).matches)
    window = NoTradeWindow(seconds=args.window)
    lambda_cache: dict[tuple[str, str], tuple[float, float]] = {}
    venue_by_pair = {frozenset((m.home_team, m.away_team)): (m.match_date, m.venue)
                     for m in history if not m.played and m.venue}

    def lambdas_for(pair: tuple[str, str]) -> tuple[float, float]:
        if pair not in lambda_cache:
            when, venue = venue_by_pair.get(frozenset(pair),
                                            (date.today(), ""))
            ctx = build_context(pair[0], pair[1], when, venue or "", history)
            lambda_cache[pair] = prematch_lambdas(ratings, pair[0], pair[1], ctx)
        return lambda_cache[pair]

    while True:
        try:
            live = parse_scoreboard(fetch_scoreboard())
            if not live:
                print(f"[{time.strftime('%H:%M:%S')}] no live matches.")
            else:
                quotes = kalshi_quotes.fetch_quotes()
                pairs = {(q.home, q.away) for q in quotes}
                oriented = [orient_to_quotes(lm, pairs) for lm in live]
                now = time.time()
                clear, lambdas = {}, {}
                for lm in oriented:
                    key = (lm.home, lm.away)
                    clear[key] = window.update(
                        "|".join(key),
                        (lm.home_score, lm.away_score, lm.period), now=now)
                    lambdas[key] = lambdas_for(key)
                flags = poll_once(decay, oriented, quotes, lambdas,
                                  threshold=args.threshold,
                                  log_path=config.INPLAY_LOG, clear=clear)
                stamp = time.strftime("%H:%M:%S")
                for lm in oriented:
                    print(f"[{stamp}] {lm.home} {lm.home_score}-"
                          f"{lm.away_score} {lm.away} {lm.minute}'"
                          f"{' (ET)' if lm.in_extra_time else ''}")
                for f in flags:
                    print(f"  FLAG {f.direction.upper()} {f.ticker} "
                          f"{f.market_type}/{f.side} model={f.model_prob:.2f} "
                          f"mid={f.mid:.2f} (bid {f.bid:.2f} / ask {f.ask:.2f}) "
                          f"edge={f.edge:+.2f} @ {f.minute}'")
                if not flags:
                    print(f"[{stamp}] no flags.")
        except Exception as exc:   # a polling loop must survive feed hiccups
            print(f"[poll error] {exc}")
        if args.once:
            return 0
        time.sleep(args.interval)
