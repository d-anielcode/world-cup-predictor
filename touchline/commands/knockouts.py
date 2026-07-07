from __future__ import annotations

from touchline import config

from touchline.data import kalshi_quotes
from touchline.data.weather import wbgt_for_fixture
from touchline.edge.context import build_context
from touchline.model.price_fixture import price_fixture
from touchline.model.factors import FactorContext
from touchline.model.knockout import advance_probs
from touchline.models import Match
from touchline.storage.db import Database


def _default_wbgt(venue_name: str, kickoff) -> float | None:
    return wbgt_for_fixture(venue_name, kickoff, config.CACHE_DIR)


def register(sub) -> None:
    p = sub.add_parser("knockouts",
                        help="Knockout to-advance board: model (50/50 draw split) vs the "
                             "KXWCADVANCE market; --grade scores settled ties on advancement")
    p.add_argument("--grade", action="store_true",
                   help="Grade settled knockout ties on who advanced (instead of the live board)")
    p.add_argument("--min-advance", type=float, default=0.60,
                   help="Flag a side as a PICK at/above this to-advance probability")
    p.set_defaults(func=run)


def tie_advance(ratings, home: str, away: str, history: list[Match],
                wbgt_fn=_default_wbgt) -> tuple[dict[str, float], str]:
    """To-advance probabilities for a knockout tie, venue-aware when possible.

    Knockout venues are NOT neutral for host nations: Mexico at Estadio Azteca gets
    the host boost plus opponents' altitude penalty — factors the group-stage
    pipeline already applies via build_context. If the DB has a fixture (or played
    match) for this team pair with a venue, price with that venue's context in the
    FIXTURE's orientation (orientation-safe: results are returned keyed by team
    name); otherwise fall back to neutral. Returns ({team: P(advance)}, venue_note)
    where venue_note is "" for the neutral fallback."""
    # Only World Cup meetings can carry this tie's venue: the intl feed also lists
    # future non-WC dates for the same pair (a Nations League meeting in Brussels
    # must not shadow — or stand in for — a WC quarterfinal). When the bracket
    # hasn't materialized the fixture yet, neutral is the honest fallback.
    candidates = [m for m in history
                  if m.venue and {m.home_team, m.away_team} == {home, away}
                  and (m.competition or "").startswith("World Cup")]
    # The tie being priced is the UPCOMING fixture if one exists, else the most
    # recent played meeting (for grading a just-settled tie; old-WC meetings like
    # USA v Belgium Salvador 2014 lose to the current tournament's tie on recency).
    unplayed = [m for m in candidates if not m.played]
    if unplayed:
        fixture = min(unplayed, key=lambda m: m.match_date)
    elif candidates:
        fixture = max(candidates, key=lambda m: m.match_date)
    else:
        fixture = None
    if fixture is not None:
        wbgt = wbgt_fn(fixture.venue, fixture.kickoff)
        ctx = build_context(fixture.home_team, fixture.away_team,
                            fixture.match_date, fixture.venue, history, wbgt_c=wbgt)
        p = price_fixture(ratings, fixture.home_team, fixture.away_team,
                          apply_home_adv=ctx.home_is_host, ctx=ctx)
        a = advance_probs(p)
        note = fixture.venue
        return {fixture.home_team: a.home, fixture.away_team: a.away}, note
    p = price_fixture(ratings, home, away, apply_home_adv=False, ctx=FactorContext())
    a = advance_probs(p)
    return {home: a.home, away: a.away}, ""


def run(args) -> int:
    db = Database(config.DB_PATH)
    db.init_schema()
    ratings = db.load_ratings()
    history = db.all_matches()
    if args.grade:
        actual = kalshi_quotes.settled_advancers()
        if not actual:
            print("No settled KXWCADVANCE markets yet.")
            return 0
        hits = n = 0
        print("KNOCKOUT GRADING — model to-advance favorite vs who advanced")
        for (home, away), adv in sorted(actual.items()):
            probs, _ = tie_advance(ratings, home, away, history)
            fav = max(probs, key=probs.get)
            ok = fav == adv
            n += 1; hits += ok
            print(f"  {home} v {away}: advanced {adv} | model favored {fav} {probs[fav]:.0%} "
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
    print("| Tie | Advances | Model | Market | Venue | Verdict |")
    print("|---|---|---|---|---|---|")
    for (home, away) in sorted(market):
        probs, venue_note = tie_advance(ratings, home, away, history)
        fav = max(probs, key=probs.get)
        favp = probs[fav]
        mp = market[(home, away)].get("home" if fav == home else "away", 0.0)
        verdict = "PICK" if favp >= args.min_advance else "no bet"
        print(f"| {home} v {away} | {fav} | {favp:.0%} | {mp:.0%} | {venue_note or 'neutral'} | {verdict} |")
    return 0
