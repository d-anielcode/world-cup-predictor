# In-Play Live Loop (Phase B) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A measurement-first live loop: poll live World Cup scores, reprice in-play markets with the Phase A goal-decay model, compare to Kalshi books, flag divergences with a no-trade window, log every comparison to JSONL, and grade the flagged record against settlements.

**Architecture:** ESPN's unofficial scoreboard (free, no key) supplies live minute/score. Pre-match λ/μ come from the persisted ratings + factor context (same conventions as `daily`), decayed by the Phase A `DecayModel` (fit once at startup on the full StatsBomb pool). `inplay_price` → existing `model_prob` prices every quote Kalshi offers on the match. Flags fire only outside a no-trade window around score changes. Everything is logged; `--grade` computes realized P&L of first-flags at the executable price (ask for YES, 1−bid for NO).

**Tech Stack:** Python 3.11, httpx, existing touchline modules. No new dependencies.

**Posture (from Phase A verdict + house rules):** this is a second-opinion edge-flagger, NOT an auto-bettor. No order path exists. The flagged record must be graded before any real money follows it; the pre-match lesson (market beat model everywhere, PRs #18/#19) applies until disproven.

**Branch:** `inplay-live` off `master`. Never stage `docs/predictions/2026-06-19.json`.

---

## File Structure

- **Create:** `touchline/data/espn_live.py` — `LiveMatch`, `fetch_scoreboard`, `parse_scoreboard`
- **Modify:** `touchline/config.py` — `ESPN_LEAGUE`, `INPLAY_LOG` settings
- **Modify:** `touchline/edge/quotes.py` — `MarketQuoteRow` gains `bid`/`ask` (defaults 0.0, non-breaking)
- **Modify:** `touchline/data/kalshi_quotes.py` — populate bid/ask in every parser
- **Create:** `touchline/edge/inplay_flags.py` — `prematch_lambdas`, `orient_to_quotes`, `evaluate_live`, `InplayFlag`, `NoTradeWindow`
- **Create:** `touchline/commands/inplay.py` — polling loop, `--once`, `--grade`, JSONL log
- **Modify:** `touchline/commands/__init__.py`, `tests/test_cli_registry.py`
- **Tests created:** `tests/test_espn_live.py`, `tests/test_inplay_flags.py`, `tests/test_inplay_cli.py`; **modified:** `tests/test_kalshi_quotes.py` (bid/ask assertions appended)

---

### Task 1: ESPN live scoreboard fetch + parse

**Files:**
- Create: `touchline/data/espn_live.py`
- Modify: `touchline/config.py`
- Test: `tests/test_espn_live.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_espn_live.py
from touchline.data import espn_live
from touchline.data.espn_live import LiveMatch, parse_scoreboard


def _payload():
    return {"events": [
        {  # live, 67th minute, 1-0, Mexico home
            "competitions": [{
                "competitors": [
                    {"homeAway": "home", "score": "1",
                     "team": {"displayName": "Mexico"}},
                    {"homeAway": "away", "score": "0",
                     "team": {"displayName": "England"}},
                ],
                "status": {"period": 2, "displayClock": "67'",
                           "type": {"state": "in", "name": "STATUS_IN_PROGRESS"}},
            }],
        },
        {  # first-half stoppage: 45'+2' period 1 -> minute capped at 45
            "competitions": [{
                "competitors": [
                    {"homeAway": "home", "score": "0",
                     "team": {"displayName": "United States"}},
                    {"homeAway": "away", "score": "0",
                     "team": {"displayName": "Belgium"}},
                ],
                "status": {"period": 1, "displayClock": "45'+2'",
                           "type": {"state": "in", "name": "STATUS_IN_PROGRESS"}},
            }],
        },
        {  # halftime -> minute 45
            "competitions": [{
                "competitors": [
                    {"homeAway": "home", "score": "2",
                     "team": {"displayName": "France"}},
                    {"homeAway": "away", "score": "1",
                     "team": {"displayName": "Japan"}},
                ],
                "status": {"period": 1, "displayClock": "0'",
                           "type": {"state": "in", "name": "STATUS_HALFTIME"}},
            }],
        },
        {  # extra time (period 3): regulation over -> flagged, skipped upstream
            "competitions": [{
                "competitors": [
                    {"homeAway": "home", "score": "1",
                     "team": {"displayName": "Spain"}},
                    {"homeAway": "away", "score": "1",
                     "team": {"displayName": "Argentina"}},
                ],
                "status": {"period": 3, "displayClock": "97'",
                           "type": {"state": "in", "name": "STATUS_IN_PROGRESS"}},
            }],
        },
        {  # not started -> excluded
            "competitions": [{
                "competitors": [
                    {"homeAway": "home", "score": "0",
                     "team": {"displayName": "Brazil"}},
                    {"homeAway": "away", "score": "0",
                     "team": {"displayName": "Ghana"}},
                ],
                "status": {"period": 0, "displayClock": "0'",
                           "type": {"state": "pre", "name": "STATUS_SCHEDULED"}},
            }],
        },
    ]}


def test_parse_scoreboard_live_matches_canonical_and_clocked():
    lms = parse_scoreboard(_payload())
    assert len(lms) == 4  # the "pre" event is excluded
    mex = lms[0]
    assert (mex.home, mex.away) == ("Mexico", "England")
    assert (mex.home_score, mex.away_score) == (1, 0)
    assert mex.minute == 67 and mex.period == 2 and mex.in_extra_time is False


def test_parse_scoreboard_caps_first_half_stoppage_and_canonicalizes():
    usa = parse_scoreboard(_payload())[1]
    assert usa.home == "USA"          # canonical_team("United States")
    assert usa.minute == 45           # 45'+2' in period 1 -> eff minute 45


def test_parse_scoreboard_halftime_is_minute_45():
    fra = parse_scoreboard(_payload())[2]
    assert fra.minute == 45


def test_parse_scoreboard_flags_extra_time():
    esp = parse_scoreboard(_payload())[3]
    assert esp.in_extra_time is True


def test_fetch_scoreboard_hits_league_url(monkeypatch):
    seen = {}

    class FakeResp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"events": []}

    class FakeClient:
        def get(self, url):
            seen["url"] = url
            return FakeResp()

    payload = espn_live.fetch_scoreboard(client=FakeClient(), league="fifa.world")
    assert payload == {"events": []}
    assert "soccer/fifa.world/scoreboard" in seen["url"]
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_espn_live.py -q -p no:warnings`
Expected: collection error — `ModuleNotFoundError: No module named 'touchline.data.espn_live'`

- [ ] **Step 3: Add config settings**

Append to `touchline/config.py`:

```python
# ESPN unofficial live scoreboard (free, no key). League slug for the 2026 WC.
ESPN_LEAGUE = os.environ.get("TOUCHLINE_ESPN_LEAGUE", "fifa.world")
# In-play measurement log (JSONL, one line per match per poll).
INPLAY_LOG = DATA_DIR / "inplay_log.jsonl"
```

- [ ] **Step 4: Implement `espn_live.py`**

```python
# touchline/data/espn_live.py
"""ESPN unofficial live scoreboard -> LiveMatch snapshots.

Free, keyless JSON at site.api.espn.com. NOT cached: this is live state. Minutes
follow the Phase A effective-minute convention (period-1 stoppage capped at 45;
period-2 clock is the cumulative 45..90+ match clock)."""
from __future__ import annotations

import re
from dataclasses import dataclass

import httpx

from touchline import config
from touchline.data.teams import canonical_team

_CLOCK = re.compile(r"(\d+)")


@dataclass
class LiveMatch:
    home: str            # canonical team names, ESPN home/away orientation
    away: str
    home_score: int
    away_score: int
    minute: int          # effective match-clock minute (Phase A convention)
    period: int
    in_extra_time: bool  # period >= 3: regulation markets are decided


def fetch_scoreboard(client=None, league: str | None = None) -> dict:
    league = league or config.ESPN_LEAGUE
    url = (f"https://site.api.espn.com/apis/site/v2/sports/soccer/"
           f"{league}/scoreboard")
    owns = client is None
    client = client or httpx.Client(timeout=15.0)
    try:
        resp = client.get(url)
        resp.raise_for_status()
        return resp.json()
    finally:
        if owns and hasattr(client, "close"):
            client.close()


def _minute(status: dict) -> int:
    name = ((status.get("type") or {}).get("name") or "").upper()
    if "HALFTIME" in name:
        return 45
    m = _CLOCK.search(status.get("displayClock") or "")
    minute = int(m.group(1)) if m else 0
    period = int(status.get("period") or 0)
    return min(minute, 45) if period == 1 else minute


def parse_scoreboard(payload: dict) -> list[LiveMatch]:
    """In-progress matches only (state == 'in'). Events that don't parse are
    skipped rather than crashing a polling loop."""
    out: list[LiveMatch] = []
    for event in payload.get("events") or []:
        try:
            comp = (event.get("competitions") or [{}])[0]
            status = comp.get("status") or event.get("status") or {}
            if ((status.get("type") or {}).get("state") or "") != "in":
                continue
            home = away = None
            hs = as_ = 0
            for c in comp.get("competitors") or []:
                name = canonical_team(((c.get("team") or {}).get("displayName") or ""))
                score = int(c.get("score") or 0)
                if c.get("homeAway") == "home":
                    home, hs = name, score
                else:
                    away, as_ = name, score
            if not home or not away:
                continue
            period = int(status.get("period") or 0)
            out.append(LiveMatch(
                home=home, away=away, home_score=hs, away_score=as_,
                minute=_minute(status), period=period,
                in_extra_time=period >= 3,
            ))
        except (TypeError, ValueError, KeyError):
            continue
    return out
```

- [ ] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_espn_live.py -q -p no:warnings`
Expected: PASS (5 tests)

- [ ] **Step 6: Live smoke test (verifies the league slug against the real endpoint)**

```bash
python -c "from touchline.data.espn_live import fetch_scoreboard, parse_scoreboard; p = fetch_scoreboard(); print(len(p.get('events') or []), 'events today'); [print(l) for l in parse_scoreboard(p)]"
```

Expected: event count ≥ 0 without HTTP error. If it 404s, list soccer leagues via `https://site.api.espn.com/apis/site/v2/sports/soccer/scoreboard` inspection and correct `ESPN_LEAGUE`.

- [ ] **Step 7: Commit**

```bash
git add touchline/data/espn_live.py touchline/config.py tests/test_espn_live.py
git commit -m "feat(espn): live scoreboard fetch + LiveMatch parsing"
```

---

### Task 2: bid/ask on MarketQuoteRow (honest grading prices)

Mid prices flatter a grader; the executable prices are ask (buy YES) and 1−bid (buy NO). Add optional fields, populate everywhere.

**Files:**
- Modify: `touchline/edge/quotes.py`, `touchline/data/kalshi_quotes.py`
- Test: `tests/test_kalshi_quotes.py` (append)

- [ ] **Step 1: Write the failing test**

Append to `tests/test_kalshi_quotes.py` (imports at top of file already include the parsers; add what's missing):

```python
def test_parsers_carry_bid_and_ask():
    from touchline.data.kalshi_quotes import parse_game_market
    raw = {"title": "Brazil vs Haiti Winner?", "yes_sub_title": "Brazil",
           "yes_bid_dollars": "0.80", "yes_ask_dollars": "0.84",
           "ticker": "KXWCGAME-X-BRA", "event_ticker": "KXWCGAME-X"}
    q = parse_game_market(raw)
    assert q.bid == 0.80
    assert q.ask == 0.84
    assert q.price == 0.82   # mid unchanged
```

- [ ] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_kalshi_quotes.py -q -p no:warnings`
Expected: FAIL — `AttributeError: 'MarketQuoteRow' object has no attribute 'bid'`

- [ ] **Step 3: Implement**

In `touchline/edge/quotes.py`, extend the dataclass (after `ticker`):

```python
@dataclass
class MarketQuoteRow:
    home: str
    away: str
    market_type: str          # "1x2" | "total" | "btts" | "handicap" | "correct_score"
    side: str                 # see conventions; for correct_score, "H-A" goals
    line: float | None
    price: float              # market-implied probability of `side`, in [0,1]
    ticker: str = ""
    bid: float = 0.0          # yes_bid (executable SELL/no side reference)
    ask: float = 0.0          # yes_ask (executable BUY price)
```

In `touchline/data/kalshi_quotes.py`, add a helper below `_ask` and thread it through every parser's return:

```python
def _bid(raw: dict) -> float:
    return round(float(raw.get("yes_bid_dollars") or 0), 4)
```

Then change each `return MarketQuoteRow(...)` in `parse_game_market`, `parse_total_market`, `parse_spread_market`, `parse_btts_market`, `parse_score_market`, `parse_advance_market` to append `bid=_bid(raw), ask=_ask(raw)`. Example (`parse_game_market`):

```python
    return MarketQuoteRow(home, away, "1x2", side, None, _mid(raw),
                          raw.get("ticker", ""), bid=_bid(raw), ask=_ask(raw))
```

- [ ] **Step 4: Run the file's tests + full suite**

Run: `python -m pytest tests/test_kalshi_quotes.py -q -p no:warnings` then `python -m pytest -q -p no:warnings`
Expected: all PASS (defaults keep every existing construction site valid).

- [ ] **Step 5: Commit**

```bash
git add touchline/edge/quotes.py touchline/data/kalshi_quotes.py tests/test_kalshi_quotes.py
git commit -m "feat(quotes): carry Kalshi bid/ask on MarketQuoteRow for honest grading"
```

---

### Task 3: In-play flag evaluation (pure logic)

**Files:**
- Create: `touchline/edge/inplay_flags.py`
- Test: `tests/test_inplay_flags.py`

- [ ] **Step 1: Write the failing tests**

```python
# tests/test_inplay_flags.py
from datetime import date

import numpy as np
import pytest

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
    quotes = [MarketQuoteRow("England", "Mexico", "1x2", "home", None, 0.30)]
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
    lam, mu = 1.3, 1.1
    # make btts model prob ~its mid: with away yet to score this won't be far off
    _, flags = evaluate_live(_model(), lam, mu, lm, quotes,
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
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_inplay_flags.py -q -p no:warnings`
Expected: collection error — `ModuleNotFoundError: No module named 'touchline.edge.inplay_flags'`

- [ ] **Step 3: Implement**

```python
# touchline/edge/inplay_flags.py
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
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_inplay_flags.py -q -p no:warnings`
Expected: PASS (5 tests)

- [ ] **Step 5: Commit**

```bash
git add touchline/edge/inplay_flags.py tests/test_inplay_flags.py
git commit -m "feat(inplay): live flag evaluation with no-trade window"
```

---

### Task 4: `inplay` command — polling loop, JSONL log, `--once`

**Files:**
- Create: `touchline/commands/inplay.py`
- Modify: `touchline/commands/__init__.py`, `tests/test_cli_registry.py`
- Test: `tests/test_inplay_cli.py`

- [ ] **Step 1: Write the failing tests**

Add `"inplay"` to `EXPECTED` in `tests/test_cli_registry.py`, and create:

```python
# tests/test_inplay_cli.py
import json
from datetime import date

import numpy as np

from touchline.data.espn_live import LiveMatch
from touchline.edge.quotes import MarketQuoteRow
from touchline.model.inplay import DecayModel, HazardCurve, MAX_MINUTE
from touchline.commands.inplay import poll_once, grade_flags


def _model():
    cum = np.linspace(0.0, 1.0, MAX_MINUTE + 2)
    return DecayModel(curve=HazardCurve(cum_share=cum),
                      margin_mult={0: 1.0, 1: 1.0, 2: 1.0}, mean_total=2.6)


def test_poll_once_logs_snapshots_and_returns_flags(tmp_path):
    log = tmp_path / "log.jsonl"
    lm = LiveMatch("Mexico", "England", 1, 0, 70, 2, False)
    quotes = [MarketQuoteRow("Mexico", "England", "1x2", "home", None, 0.40,
                             ticker="T-HOME", bid=0.38, ask=0.42)]
    lambdas = {("Mexico", "England"): (1.3, 1.1)}
    flags = poll_once(_model(), [lm], quotes, lambdas, threshold=0.10,
                      log_path=log, clear={("Mexico", "England"): True})
    assert len(flags) == 1 and flags[0].direction == "buy_yes"
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(lines) == 1
    assert lines[0]["snapshot"]["home"] == "Mexico"
    assert lines[0]["flags"][0]["ticker"] == "T-HOME"
    assert lines[0]["flags"][0]["suppressed"] is False


def test_poll_once_marks_suppressed_flags(tmp_path):
    log = tmp_path / "log.jsonl"
    lm = LiveMatch("Mexico", "England", 1, 0, 70, 2, False)
    quotes = [MarketQuoteRow("Mexico", "England", "1x2", "home", None, 0.40,
                             ticker="T-HOME", bid=0.38, ask=0.42)]
    lambdas = {("Mexico", "England"): (1.3, 1.1)}
    flags = poll_once(_model(), [lm], quotes, lambdas, threshold=0.10,
                      log_path=log, clear={("Mexico", "England"): False})
    assert flags == []   # suppressed flags are not returned as actionable
    line = json.loads(log.read_text().splitlines()[0])
    assert line["flags"][0]["suppressed"] is True


def test_poll_once_skips_extra_time_matches(tmp_path):
    log = tmp_path / "log.jsonl"
    lm = LiveMatch("Spain", "Argentina", 1, 1, 97, 3, True)
    flags = poll_once(_model(), [lm], [], {("Spain", "Argentina"): (1.2, 1.2)},
                      threshold=0.10, log_path=log,
                      clear={("Spain", "Argentina"): True})
    assert flags == []
    assert log.exists() is False   # nothing evaluable -> nothing logged


def test_grade_flags_prices_at_executable_side():
    log_lines = [
        {"ts": 1000, "snapshot": {"home": "A", "away": "B"}, "flags": [
            {"ticker": "T1", "market_type": "1x2", "side": "home",
             "direction": "buy_yes", "ask": 0.42, "bid": 0.38, "mid": 0.40,
             "model": 0.55, "suppressed": False},
        ]},
        {"ts": 1030, "snapshot": {"home": "A", "away": "B"}, "flags": [
            # later duplicate of the same ticker+direction: ignored (first flag wins)
            {"ticker": "T1", "market_type": "1x2", "side": "home",
             "direction": "buy_yes", "ask": 0.60, "bid": 0.55, "mid": 0.58,
             "model": 0.70, "suppressed": False},
            {"ticker": "T2", "market_type": "1x2", "side": "draw",
             "direction": "buy_no", "ask": 0.47, "bid": 0.43, "mid": 0.45,
             "model": 0.20, "suppressed": False},
            # suppressed flags never grade
            {"ticker": "T3", "market_type": "btts", "side": "yes",
             "direction": "buy_yes", "ask": 0.50, "bid": 0.45, "mid": 0.475,
             "model": 0.70, "suppressed": True},
        ]},
    ]
    results = {"T1": "yes", "T2": "no"}
    graded = grade_flags(log_lines, results)
    by_ticker = {g["ticker"]: g for g in graded}
    assert by_ticker["T1"]["pnl"] == round(1.0 - 0.42, 4)   # first ask, not 0.60
    assert by_ticker["T2"]["pnl"] == round(1.0 - (1.0 - 0.43), 4)
    assert "T3" not in by_ticker
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_inplay_cli.py tests/test_cli_registry.py -q -p no:warnings`
Expected: `ModuleNotFoundError: No module named 'touchline.commands.inplay'` + registry set mismatch.

- [ ] **Step 3: Implement the command**

```python
# touchline/commands/inplay.py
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
```

Register in `touchline/commands/__init__.py` (add `inplay` to the import and `ALL_COMMANDS`).

- [ ] **Step 4: Run tests to verify they pass, then the full suite**

Run: `python -m pytest tests/test_inplay_cli.py tests/test_cli_registry.py -q -p no:warnings` then `python -m pytest -q -p no:warnings`
Expected: all PASS.

- [ ] **Step 5: Commit**

```bash
git add touchline/commands/inplay.py touchline/commands/__init__.py tests/test_inplay_cli.py tests/test_cli_registry.py
git commit -m "feat(cli): inplay live measurement loop with no-trade window and grading"
```

---

### Task 5: Live verification + docs + finish

- [ ] **Step 1: Single-poll live run**

```bash
python -m touchline.cli inplay --once
```

Expected: fits decay, then either live match lines + flag/no-flag output (if WC games are in progress) or `no live matches.` — no traceback either way. If a match is live, verify `touchline_data/inplay_log.jsonl` gained one line per live match with populated `markets`.

- [ ] **Step 2: Grade smoke test**

```bash
python -m touchline.cli inplay --grade
```

Expected: `No in-play log yet.` / `none settled yet.` / a graded table — no traceback.

- [x] **Step 3: Append an operator note to this plan** (usage: run `inplay` during games, `inplay --grade` the morning after; flags are second opinions, size manually, never trade inside the window).

- [x] **Step 4: Full suite, commit docs, merge to master** (per repo precedent for validated work), keep branch, do not push.

---

## Verified live (2026-07-06)

- `inplay --once`: fit decay on the StatsBomb pool, polled ESPN (`fifa.world` slug confirmed), correctly reported `no live matches` (both R16 games were pre-kickoff at run time: Portugal–Spain 19:00Z, USA–Belgium 00:00Z).
- `inplay --grade`: correctly reported `No in-play log yet.`
- Full suite: 253 passed.

## Operator guide

- **During a game:** `python -m touchline.cli inplay` (defaults: 30s poll, 0.10 threshold, 120s no-trade window). Every poll logs a full snapshot to `touchline_data/inplay_log.jsonl` whether or not anything flags.
- **After games settle:** `python -m touchline.cli inplay --grade` — first-flag P&L per $1 at the executable price (ask for YES, 1−bid for NO), per market type.
- **Rules of engagement:** flags are second opinions — size manually by conviction, skip anything inside the no-trade window (the console only prints clear flags), and treat the graded record as the only evidence that matters. Until `--grade` shows positive P&L over a real sample, assume the market is right (it was, pre-match, on every market type).
- **Knockout note:** KXWCGAME/KXWCTOTAL/KXWCBTTS settle on regulation, which is exactly what the decay model prices — knockout games are fully usable through the 90'. The loop drops matches once they enter extra time.
