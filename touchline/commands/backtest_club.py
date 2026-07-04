from __future__ import annotations

from touchline import config

from touchline.data import footballdata
from touchline.data.elo import EloTable
from touchline.model.fit import fit_ratings
from touchline.model.price_fixture import price_fixture
from touchline.model.factors import FactorContext
from touchline.backtest.market import score_vs_market


def register(sub) -> None:
    p = sub.add_parser("backtest-club",
                        help="Backtest the model vs bookmaker closing odds on a club league")
    p.add_argument("--league", default="E0", help="football-data code (E0=EPL, SP1=LaLiga, ...)")
    p.add_argument("--seasons", default="2425,2526",
                   help="comma-separated football-data season codes; the last is evaluated")
    p.add_argument("--half-life-days", type=float, default=365.0)
    p.add_argument("--prior-weight", type=float, default=0.05)
    p.set_defaults(func=run)


def run(args) -> int:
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
