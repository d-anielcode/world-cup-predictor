from __future__ import annotations

import re

from touchline.data.kalshi_read import KalshiReadClient
from touchline.data.teams import canonical_team
from touchline.edge.quotes import MarketQuoteRow

# Live Kalshi World Cup per-match series. Markets for one match share an event
# ticker suffix (e.g. "26JUN19BRAHTI"), so the team names parsed from the GAME
# (match-winner) titles are joined to the total/spread/BTTS/correct-score markets by
# suffix. These series are intentionally hardcoded (not a caller argument): they are
# the confirmed WC match series the goal model can price, and supplying a non-WC
# series would silently break the suffix-join. Adding a market type is a deliberate
# code change here.
#
# NOT priced (out of scope for a team-level goal model): Kalshi's corners and
# player-prop (goal-scorer) markets — neither openfootball nor international_results
# carries corner or player-level data, so those would need a separate data source
# and model entirely. Correct-score IS priceable (it's a cell of the scoreline
# matrix) but high-variance, so it carries the lowest market trust (see edge.py).
GAME_SERIES = "KXWCGAME"
# Knockout-only to-advance market: "<home> vs <away>: To Advance", one contract per
# side (sub_title "<team> advances"). Two-way (no draw) and self-contained (both team
# names are in the title), unlike the suffix-joined per-match markets above. Note the
# per-match winner market (KXWCGAME) settles on "Reg Time" WITH a Tie for knockouts,
# so it does NOT capture advancement — KXWCADVANCE is the market for that.
ADVANCE_SERIES = "KXWCADVANCE"

_GAME_TITLE = re.compile(r"^(?P<home>.+?)\s+vs\.?\s+(?P<away>.+?)\s+Winner", re.IGNORECASE)
_OVER = re.compile(r"over\s+(?P<line>\d+(?:\.\d+)?)\s+goals", re.IGNORECASE)
_SPREAD = re.compile(r"^(?P<team>.+?)\s+wins by more than\s+(?P<n>\d+(?:\.\d+)?)", re.IGNORECASE)
_DRAW = {"tie", "draw"}
# Knockout winner markets settle on the 90-minute result and prefix the side with
# "Reg Time:" (e.g. "Reg Time: Tie"). The 1X2 model prices exactly the 90-min result,
# so we strip the prefix and treat these as ordinary 1X2 sides.
_REG_TIME = re.compile(r"^reg(?:ulation)?\s*time:\s*", re.IGNORECASE)
# Correct-score titles: "New Zealand wins 3-2" / "Draw 2-2".
_SCORE_WIN = re.compile(r"^(?P<team>.+?)\s+wins\s+(?P<a>\d+)-(?P<b>\d+)", re.IGNORECASE)
_SCORE_DRAW = re.compile(r"^draw\s+(?P<n>\d+)-\d+", re.IGNORECASE)
# To-advance titles: "Netherlands vs Morocco: To Advance"; sub "Netherlands advances".
_ADVANCE_TITLE = re.compile(r"^(?P<home>.+?)\s+vs\.?\s+(?P<away>.+?):\s*To Advance", re.IGNORECASE)
_ADVANCES = re.compile(r"\s+advances\b", re.IGNORECASE)


def _mid(raw: dict) -> float:
    """Midpoint of Kalshi yes bid/ask (fixed-point dollars) as a probability in [0,1]."""
    b = float(raw.get("yes_bid_dollars") or 0)
    a = float(raw.get("yes_ask_dollars") or 0)
    return round((b + a) / 2, 4) if (a or b) else 0.0


def _ask(raw: dict) -> float:
    """Kalshi yes ASK (the buy price). Used for one-sided markets (correct score has
    no bid), where a midpoint would be meaningless — you can only buy, at the ask."""
    return round(float(raw.get("yes_ask_dollars") or 0), 4)


def _bid(raw: dict) -> float:
    return round(float(raw.get("yes_bid_dollars") or 0), 4)


def _suffix(event_ticker: str) -> str:
    """The match key shared across a match's markets, e.g. '26JUN19BRAHTI'."""
    return event_ticker.split("-", 1)[1] if "-" in event_ticker else event_ticker


def parse_game_market(raw: dict) -> MarketQuoteRow | None:
    """KXWCGAME market -> 1X2 MarketQuoteRow (teams from the title)."""
    m = _GAME_TITLE.match(raw.get("title", "") or "")
    sub = (raw.get("yes_sub_title") or "").strip()
    if not m or not sub:
        return None
    sub = _REG_TIME.sub("", sub).strip()  # knockout "Reg Time: <side>" -> "<side>"
    home, away = canonical_team(m.group("home")), canonical_team(m.group("away"))
    if sub.lower() in _DRAW:
        side = "draw"
    elif canonical_team(sub) == home:
        side = "home"
    elif canonical_team(sub) == away:
        side = "away"
    else:
        return None
    return MarketQuoteRow(home, away, "1x2", side, None, _mid(raw),
                          raw.get("ticker", ""), bid=_bid(raw), ask=_ask(raw))


def parse_total_market(raw: dict, home: str, away: str) -> MarketQuoteRow | None:
    """KXWCTOTAL 'Will over X.5 goals be scored?' -> total/over MarketQuoteRow."""
    m = _OVER.search(raw.get("title", "") or "")
    if not m:
        return None
    return MarketQuoteRow(home, away, "total", "over", float(m.group("line")),
                          _mid(raw), raw.get("ticker", ""),
                          bid=_bid(raw), ask=_ask(raw))


def parse_spread_market(raw: dict, home: str, away: str) -> MarketQuoteRow | None:
    """KXWCSPREAD '<team> wins by more than N goals?' -> handicap MarketQuoteRow.

    Home team: P(margin > N) == home_handicap[-N] -> (side='home', line=-N).
    Away team: P(margin < -N) == 1 - home_handicap[N] -> (side='away', line=+N)."""
    m = _SPREAD.match(raw.get("title", "") or "")
    if not m:
        return None
    team = canonical_team(m.group("team"))
    n = float(m.group("n"))
    if team == home:
        side, line = "home", -n
    elif team == away:
        side, line = "away", n
    else:
        return None
    return MarketQuoteRow(home, away, "handicap", side, line, _mid(raw),
                          raw.get("ticker", ""), bid=_bid(raw), ask=_ask(raw))


def parse_btts_market(raw: dict, home: str, away: str) -> MarketQuoteRow | None:
    """KXWCBTTS 'Will both teams score?' -> btts/yes MarketQuoteRow."""
    if "both teams" not in (raw.get("title", "") or "").lower():
        return None
    return MarketQuoteRow(home, away, "btts", "yes", None, _mid(raw),
                          raw.get("ticker", ""), bid=_bid(raw), ask=_ask(raw))


def parse_score_market(raw: dict, home: str, away: str) -> MarketQuoteRow | None:
    """KXWCSCORE '<team> wins H-A' / 'Draw N-N' -> correct_score MarketQuoteRow.

    The scoreline is in yes_sub_title (e.g. "Egypt wins 4-3"); the title wraps it as
    "Will the final score be ...?". side is "home_goals-away_goals" in the fixture's
    orientation. ASK-priced: these markets are one-sided (no bid), so the actionable
    cost is the ask."""
    sub = (raw.get("yes_sub_title", "") or "").strip()
    dm = _SCORE_DRAW.match(sub)
    if dm:
        n = dm.group("n")
        return MarketQuoteRow(home, away, "correct_score", f"{n}-{n}", None,
                              _ask(raw), raw.get("ticker", ""),
                              bid=_bid(raw), ask=_ask(raw))
    wm = _SCORE_WIN.match(sub)
    if not wm:
        return None
    team = canonical_team(wm.group("team"))
    a, b = wm.group("a"), wm.group("b")  # winner scored a, loser b
    if team == home:
        hg, ag = a, b
    elif team == away:
        hg, ag = b, a
    else:
        return None
    return MarketQuoteRow(home, away, "correct_score", f"{hg}-{ag}", None,
                          _ask(raw), raw.get("ticker", ""),
                          bid=_bid(raw), ask=_ask(raw))


def parse_advance_market(raw: dict) -> MarketQuoteRow | None:
    """KXWCADVANCE '<home> vs <away>: To Advance' (sub '<team> advances') -> a
    to-advance MarketQuoteRow. Two-way knockout market (no draw): side is
    'home'/'away'. Self-contained — both teams are in the title, so unlike the other
    per-match markets it needs no suffix-join."""
    m = _ADVANCE_TITLE.match(raw.get("title", "") or "")
    sub = (raw.get("yes_sub_title") or "").strip()
    if not m or not sub:
        return None
    home, away = canonical_team(m.group("home")), canonical_team(m.group("away"))
    who = canonical_team(_ADVANCES.sub("", sub).strip())
    if who == home:
        side = "home"
    elif who == away:
        side = "away"
    else:
        return None
    return MarketQuoteRow(home, away, "advance", side, None, _mid(raw),
                          raw.get("ticker", ""), bid=_bid(raw), ask=_ask(raw))


def fetch_advance_quotes(client: KalshiReadClient | None = None) -> list[MarketQuoteRow]:
    """Fetch live KXWCADVANCE (knockout to-advance) markets -> MarketQuoteRows.

    Markets that don't parse or have no price are skipped (far-out knockout markets
    are often quoted but illiquid, i.e. priced 0)."""
    owns = client is None
    client = client or KalshiReadClient()
    rows: list[MarketQuoteRow] = []
    try:
        for raw in client.get_markets(ADVANCE_SERIES):
            q = parse_advance_market(raw)
            if q is not None and q.price > 0:
                rows.append(q)
    finally:
        if owns:
            client.close()
    return rows


def settled_advancers(
    client: KalshiReadClient | None = None,
) -> dict[tuple[str, str], str]:
    """Map (home, away) -> the team that actually advanced, from SETTLED KXWCADVANCE
    markets (the side whose contract resolved 'yes'). Grades knockout to-advance
    predictions on the realized outcome regardless of how the 90-min result fell."""
    owns = client is None
    client = client or KalshiReadClient()
    out: dict[tuple[str, str], str] = {}
    try:
        for raw in client.get_markets(ADVANCE_SERIES, status="settled"):
            if raw.get("result") != "yes":
                continue
            q = parse_advance_market(raw)
            if q is not None:
                out[(q.home, q.away)] = q.home if q.side == "home" else q.away
    finally:
        if owns:
            client.close()
    return out


def fetch_quotes(client: KalshiReadClient | None = None) -> list[MarketQuoteRow]:
    """Fetch live Kalshi WC markets across the match series and parse to MarketQuoteRows.

    Markets that don't parse, lack a known match, or have no price are skipped."""
    owns = client is None
    client = client or KalshiReadClient()
    rows: list[MarketQuoteRow] = []
    teams_by_suffix: dict[str, tuple[str, str]] = {}
    try:
        for raw in client.get_markets(GAME_SERIES):
            m = _GAME_TITLE.match(raw.get("title", "") or "")
            if m:
                teams_by_suffix[_suffix(raw.get("event_ticker", ""))] = (
                    canonical_team(m.group("home")), canonical_team(m.group("away")))
            q = parse_game_market(raw)
            if q is not None and q.price > 0:
                rows.append(q)
        parsers = {"KXWCTOTAL": parse_total_market, "KXWCSPREAD": parse_spread_market,
                   "KXWCBTTS": parse_btts_market, "KXWCSCORE": parse_score_market}
        for series, parser in parsers.items():
            for raw in client.get_markets(series):
                teams = teams_by_suffix.get(_suffix(raw.get("event_ticker", "")))
                if teams is None:
                    continue
                q = parser(raw, *teams)
                if q is not None and q.price > 0:
                    rows.append(q)
    finally:
        if owns:
            client.close()
    return rows
