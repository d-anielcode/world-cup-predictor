from __future__ import annotations

from datetime import date

from touchline import config
from touchline.data.elo import EloTable, load_elo
from touchline.model.fit import fit_ratings
from touchline.storage.db import Database


def register(sub) -> None:
    p = sub.add_parser("fit-ratings", help="Fit Dixon-Coles ratings from stored matches")
    # Defaults calibrated via `backtest --calibrate` on 2018+ WC matches
    # (best log-loss at half_life=900, prior_weight=0.05; longer memory wins for
    # stable national teams). Re-run calibration as the dataset grows.
    p.add_argument("--half-life-days", type=float, default=900.0)
    p.add_argument("--prior-weight", type=float, default=0.05)
    p.set_defaults(func=run)


def run(args) -> int:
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
