"""Pure in-play evaluation: model fair value vs live Kalshi quotes.

Measurement-first: `evaluate_live` returns BOTH a full snapshot dict (logged
every poll regardless of flags) and the flags that clear the threshold and
price gates. No order path exists or should ever be added here."""
from __future__ import annotations

from dataclasses import dataclass, replace

from touchline.data.espn_live import LiveMatch
from touchline.edge.model_lookup import model_prob
from touchline.edge.quotes import MarketQuoteRow, fixture_lines, fixture_score_lines
from touchline.model.factors import FactorContext, adjust_expected_goals
from touchline.model.inplay import DecayModel, inplay_price, remaining_goals_probs
from touchline.model.ratings import Ratings

# Below/above these, contracts are dust and EV ratios explode (the 0%-price
# lesson from PR #21).
MIN_PRICE = 0.02


def prematch_lambdas(ratings: Ratings, home: str, away: str,
                     ctx: FactorContext) -> tuple[float, float]:
    """Kickoff expected goals with the same conventions as run_price:
    home_adv only when the nominal home team is the venue's host."""
    lam, mu = ratings.expected_goals(home, away, apply_home_adv=ctx.home_is_host)
    return adjust_expected_goals(lam, mu, ctx)


def orient_to_quotes(lm: LiveMatch, quote_pairs: set[tuple[str, str]]) -> LiveMatch:
    """Return the LiveMatch in Kalshi's home/away orientation. ESPN and Kalshi
    can disagree on listing order; quotes are keyed by Kalshi's, so flip the
    live state when Kalshi lists the reverse pair."""
    if (lm.home, lm.away) in quote_pairs:
        return lm
    if (lm.away, lm.home) in quote_pairs:
        return replace(lm, home=lm.away, away=lm.home,
                       home_score=lm.away_score, away_score=lm.home_score)
    return lm


@dataclass
class InplayFlag:
    ticker: str
    market_type: str
    side: str
    line: float | None
    direction: str      # "buy_yes" | "buy_no"
    model_prob: float
    mid: float
    bid: float
    ask: float
    edge: float         # model - mid (buy_yes) or mid - model (buy_no)
    minute: int


def evaluate_live(decay: DecayModel, lam: float, mu: float, lm: LiveMatch,
                  quotes: list[MarketQuoteRow], threshold: float,
                  min_price: float = MIN_PRICE,
                  ) -> tuple[dict, list[InplayFlag]]:
    """Reprice this match's quotes at the live state. Returns (snapshot, flags).

    The snapshot logs every market's model prob vs quote regardless of flags.
    correct_score quotes are one-sided (ask only): buy_no is never flagged."""
    fx_quotes = [q for q in quotes if q.home == lm.home and q.away == lm.away
                 and q.market_type != "advance"]
    totals, handicaps = fixture_lines(fx_quotes, lm.home, lm.away)
    scores = fixture_score_lines(fx_quotes, lm.home, lm.away)
    probs = inplay_price(decay, lam, mu, lm.minute, lm.home_score, lm.away_score,
                         total_lines=totals or None,
                         handicap_lines=handicaps or None,
                         score_lines=scores or None)
    p0, p1, p2 = remaining_goals_probs(decay, lam, mu, lm.minute,
                                       lm.home_score, lm.away_score)
    markets = []
    flags: list[InplayFlag] = []
    for q in fx_quotes:
        try:
            mp = model_prob(probs, q.market_type, q.side, q.line)
        except (KeyError, ValueError):
            continue
        markets.append({"ticker": q.ticker, "market_type": q.market_type,
                        "side": q.side, "line": q.line, "model": round(mp, 4),
                        "mid": q.price, "bid": q.bid, "ask": q.ask})
        tradeable = min_price <= q.price <= 1.0 - min_price
        if not tradeable:
            continue
        if mp - q.price >= threshold:
            flags.append(InplayFlag(q.ticker, q.market_type, q.side, q.line,
                                    "buy_yes", mp, q.price, q.bid, q.ask,
                                    mp - q.price, lm.minute))
        elif q.price - mp >= threshold and q.market_type != "correct_score":
            flags.append(InplayFlag(q.ticker, q.market_type, q.side, q.line,
                                    "buy_no", mp, q.price, q.bid, q.ask,
                                    q.price - mp, lm.minute))
    snapshot = {
        "home": lm.home, "away": lm.away, "minute": lm.minute,
        "score": [lm.home_score, lm.away_score],
        "lam": round(lam, 4), "mu": round(mu, 4),
        "p_more_goals": {"0": round(p0, 4), "1": round(p1, 4), "2+": round(p2, 4)},
        "markets": markets,
    }
    return snapshot, flags


class NoTradeWindow:
    """Suppress flags around state changes (goals, period transitions) and on
    first sighting — in those windows we are the slowest participant in the
    market. VAR reviews are not detectable from the scoreboard; the score-change
    suppression catches the aftermath, not the review itself (documented
    limitation)."""

    def __init__(self, seconds: float = 120.0):
        self.seconds = seconds
        self._state: dict[str, tuple] = {}
        self._until: dict[str, float] = {}

    def update(self, key: str, state: tuple, now: float) -> bool:
        """Record the latest (home_score, away_score, period). Returns True if
        the match is currently clear to flag."""
        if self._state.get(key) != state:
            self._state[key] = state
            self._until[key] = now + self.seconds
        return not self.suppressed(key, now=now)

    def suppressed(self, key: str, now: float) -> bool:
        return now < self._until.get(key, 0.0)
