from __future__ import annotations

from touchline import config
from touchline.data.elo import EloTable, load_elo
from touchline.data.statsbomb import fetch_competitions, load_goal_times
from touchline.backtest.inplay import backtest_inplay, make_db_lambda_lookup
from touchline.storage.db import Database


def register(sub) -> None:
    p = sub.add_parser(
        "backtest-inplay",
        help="Walk-forward backtest of the in-play goal-decay model (StatsBomb)",
    )
    p.add_argument("--checkpoints", default="60,70,80",
                   help="Comma-separated checkpoint minutes")
    p.add_argument("--half-life-days", type=float, default=900.0)
    p.add_argument("--prior-weight", type=float, default=0.05)
    p.add_argument("--list-competitions", action="store_true",
                   help="List StatsBomb open-data competitions and exit")
    p.set_defaults(func=run)


def run(args) -> int:
    if args.list_competitions:
        for c in fetch_competitions(config.CACHE_DIR):
            print(f"{c['competition_id']:>4} {c['season_id']:>4} "
                  f"{c['competition_name']} {c['season_name']} "
                  f"({c['competition_gender']}"
                  f"{', intl' if c.get('competition_international') else ''})")
        return 0

    load = load_goal_times(config.CACHE_DIR)
    print(f"Loaded {len(load.matches)} matches, "
          f"{sum(len(m.goals) for m in load.matches)} regulation goals "
          f"({load.score_mismatches} score mismatches).")

    db = Database(config.DB_PATH)
    db.init_schema()
    elo_path = config.CACHE_DIR / "elo.csv"
    elo = load_elo(elo_path) if elo_path.is_file() else EloTable()
    lookup = make_db_lambda_lookup(db.all_matches(), elo,
                                   half_life_days=args.half_life_days,
                                   prior_weight=args.prior_weight)
    checkpoints = tuple(int(x) for x in args.checkpoints.split(","))
    res = backtest_inplay(load.matches, lookup, checkpoints=checkpoints)

    print(f"Eval tournaments: {', '.join(res.eval_tournaments)} "
          f"(skipped {res.skipped} matches without ratings).")
    print("Remaining-goals {0,1,2+} multiclass Brier vs train base rate:")
    for cp in res.checkpoints:
        verdict = "BEATS base" if cp.brier < cp.base_brier else "below base"
        print(f"  {cp.minute}': n={cp.n} Brier={cp.brier:.4f} "
              f"(base {cp.base_brier:.4f}) {verdict} | "
              f"P(no more goals) predicted {cp.p0_mean:.1%} vs actual {cp.p0_rate:.1%}")
    return 0
