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
