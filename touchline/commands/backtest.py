from __future__ import annotations

from datetime import date

from touchline import config
from touchline.data.elo import EloTable, load_elo
from touchline.backtest.harness import backtest as run_backtest
from touchline.backtest.calibrate import calibrate
from touchline.storage.db import Database


def register(sub) -> None:
    p = sub.add_parser("backtest", help="Score the model on completed matches")
    p.add_argument("--eval-start", default="2018-01-01",
                   help="Only score matches on/after this ISO date")
    p.add_argument("--half-life-days", type=float, default=900.0)
    p.add_argument("--prior-weight", type=float, default=0.05)
    p.add_argument("--calibrate", action="store_true",
                   help="Grid-search half-life x prior-weight")
    p.set_defaults(func=run)


def run(args) -> int:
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
