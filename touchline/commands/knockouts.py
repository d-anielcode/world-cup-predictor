from __future__ import annotations

from touchline import config

from touchline.data import kalshi_quotes
from touchline.model.price_fixture import price_fixture
from touchline.model.factors import FactorContext
from touchline.model.knockout import advance_probs
from touchline.storage.db import Database


def register(sub) -> None:
    p = sub.add_parser("knockouts",
                        help="Knockout to-advance board: model (50/50 draw split) vs the "
                             "KXWCADVANCE market; --grade scores settled ties on advancement")
    p.add_argument("--grade", action="store_true",
                   help="Grade settled knockout ties on who advanced (instead of the live board)")
    p.add_argument("--min-advance", type=float, default=0.60,
                   help="Flag a side as a PICK at/above this to-advance probability")
    p.set_defaults(func=run)


def run(args) -> int:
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
