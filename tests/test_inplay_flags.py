import numpy as np

from touchline.data.espn_live import LiveMatch
from touchline.edge.quotes import MarketQuoteRow
from touchline.model.inplay import DecayModel, HazardCurve, MAX_MINUTE
from touchline.edge.inplay_flags import (
    NoTradeWindow, evaluate_live, orient_to_quotes,
)


def _model():
    cum = np.linspace(0.0, 1.0, MAX_MINUTE + 2)
    return DecayModel(curve=HazardCurve(cum_share=cum),
                      margin_mult={0: 1.0, 1: 1.0, 2: 1.0}, mean_total=2.6)


def _live(**kw):
    d = dict(home="Mexico", away="England", home_score=1, away_score=0,
             minute=70, period=2, in_extra_time=False)
    d.update(kw)
    return LiveMatch(**d)


def test_orient_to_quotes_flips_when_kalshi_reversed():
    lm = _live()
    # Kalshi lists the fixture as England vs Mexico
    oriented = orient_to_quotes(lm, {("England", "Mexico")})
    assert (oriented.home, oriented.away) == ("England", "Mexico")
    assert (oriented.home_score, oriented.away_score) == (0, 1)
    # already aligned -> unchanged
    same = orient_to_quotes(lm, {("Mexico", "England")})
    assert (same.home, same.away) == ("Mexico", "England")


def test_evaluate_live_flags_large_divergence_both_directions():
    lm = _live()
    quotes = [
        # model P(Mexico win) at 1-0/70' is high; a 0.40 mid is a big BUY-yes edge
        MarketQuoteRow("Mexico", "England", "1x2", "home", None, 0.40,
                       ticker="T-HOME", bid=0.38, ask=0.42),
        # model P(draw) is small; 0.45 mid is a big BUY-no edge
        MarketQuoteRow("Mexico", "England", "1x2", "draw", None, 0.45,
                       ticker="T-DRAW", bid=0.43, ask=0.47),
    ]
    snapshot, flags = evaluate_live(_model(), 1.3, 1.1, lm, quotes,
                                    threshold=0.10, min_price=0.02)
    assert {f.direction for f in flags} == {"buy_yes", "buy_no"}
    by_ticker = {f.ticker: f for f in flags}
    assert by_ticker["T-HOME"].direction == "buy_yes"
    assert by_ticker["T-DRAW"].direction == "buy_no"
    assert snapshot["minute"] == 70
    assert snapshot["score"] == [1, 0]
    assert len(snapshot["markets"]) == 2


def test_evaluate_live_respects_threshold_and_price_gates():
    lm = _live()
    quotes = [
        # tiny divergence -> no flag
        MarketQuoteRow("Mexico", "England", "btts", "yes", None, 0.50,
                       ticker="T-BTTS", bid=0.48, ask=0.52),
        # dust-priced contract -> gated even if divergent
        MarketQuoteRow("Mexico", "England", "1x2", "away", None, 0.01,
                       ticker="T-AWAY", bid=0.0, ask=0.02),
    ]
    _, flags = evaluate_live(_model(), 1.3, 1.1, lm, quotes,
                             threshold=0.45, min_price=0.02)
    assert flags == []


def test_evaluate_live_skips_correct_score_buy_no():
    lm = _live()
    # ask-priced one-sided market: only buy_yes is executable
    quotes = [MarketQuoteRow("Mexico", "England", "correct_score", "5-5", None,
                             0.90, ticker="T-CS", bid=0.0, ask=0.90)]
    _, flags = evaluate_live(_model(), 1.3, 1.1, lm, quotes,
                             threshold=0.10, min_price=0.02)
    assert flags == []   # huge buy_no edge exists but is not executable


def test_no_trade_window_suppresses_after_score_change():
    w = NoTradeWindow(seconds=120)
    assert w.update("k", (0, 0, 1), now=1000.0) is False   # first sighting suppresses
    assert w.suppressed("k", now=1060.0) is True
    assert w.suppressed("k", now=1121.0) is False
    w.update("k", (1, 0, 1), now=1200.0)                    # goal -> suppress again
    assert w.suppressed("k", now=1250.0) is True
    assert w.suppressed("k", now=1321.0) is False
    w.update("k", (1, 0, 2), now=1400.0)                    # period change -> suppress
    assert w.suppressed("k", now=1450.0) is True
