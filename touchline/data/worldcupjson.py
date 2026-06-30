from __future__ import annotations

import json
import re
import sys
import time
import warnings
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import httpx

from touchline.data.teams import canonical_team
from touchline.models import Match

# The original live feed (worldcupjson.net) went dead in 2026 — the domain now
# serves an online-casino squat page and /matches returns 404. We read the same
# fixtures and results from openfootball/worldcup.json instead: a maintained,
# public-domain, key-free JSON mirror that publishes the 2026 tournament (group
# stage + knockouts) generated from the openfootball Football.TXT datasets.
# Repo: https://github.com/openfootball/worldcup.json
#
# The Match.source label stays "worldcupjson" so dedup priority is unchanged: the
# openfootball .txt historical feed (source="openfootball") still outranks this
# live feed — see touchline.models._SOURCE_PRIORITY.
DEFAULT_YEAR = 2026
BASE_URL = "https://raw.githubusercontent.com/openfootball/worldcup.json/master"

# Leading local kickoff plus the UTC offset openfootball records, e.g. "19:00 UTC-4"
# or "20:00 UTC+2". Without an offset an absolute instant can't be resolved.
_TIME_RE = re.compile(r"^\s*(?P<h>\d{1,2}):(?P<min>\d{2})(?:\s+UTC(?P<off>[+-]?\d+))?")


def feed_url(year: int = DEFAULT_YEAR) -> str:
    """Raw GitHub URL of the openfootball worldcup.json file for a tournament year."""
    return f"{BASE_URL}/{year}/worldcup.json"


def _team_name(value) -> str:
    """openfootball teams are plain strings; tolerate the {"name": ...} form too."""
    if isinstance(value, dict):
        return value.get("name", "")
    return value


def _parse_kickoff(match_date: date, time_str: str | None) -> datetime | None:
    """Build a UTC kickoff from a leading 'HH:MM UTC±N'. None without a UTC offset."""
    if not time_str:
        return None
    m = _TIME_RE.match(time_str)
    if not m or m.group("off") is None:
        return None
    local = datetime(
        match_date.year, match_date.month, match_date.day,
        int(m.group("h")), int(m.group("min")),
        tzinfo=timezone(timedelta(hours=int(m.group("off")))),
    )
    return local.astimezone(timezone.utc)


def parse_matches(payload: dict | list, competition: str | None = None) -> list[Match]:
    """Parse an openfootball/worldcup.json payload into Match records.

    The payload is ``{"name": ..., "matches": [...]}`` (a bare ``matches`` list is
    also accepted). A match is *played* when it carries a full-time ``score``
    (``{"ft": [home, away], ...}``); upcoming fixtures omit ``score`` entirely.

    Team names are normalized to canonical spellings so they align with the
    openfootball .txt feed (e.g. "United States" -> "USA"). The stage is the
    group ("Group A") during the group stage, falling back to the round name
    ("Round of 16") for knockouts. The competition label is derived from each
    match's own year unless an explicit label is given — a guard against a mirror
    serving a prior tournament's data.
    """
    matches = payload.get("matches", []) if isinstance(payload, dict) else payload
    out: list[Match] = []
    for m in matches:
        home = _team_name(m.get("team1"))
        away = _team_name(m.get("team2"))
        if not home or not away:
            continue  # placeholder/undecided knockout slot
        match_date = date.fromisoformat(m["date"])
        ft = (m.get("score") or {}).get("ft")
        played = isinstance(ft, list) and len(ft) == 2
        out.append(
            Match(
                match_date=match_date,
                home_team=canonical_team(home),
                away_team=canonical_team(away),
                home_goals=ft[0] if played else None,
                away_goals=ft[1] if played else None,
                competition=competition or f"World Cup {match_date.year}",
                stage=m.get("group") or m.get("round"),
                venue=m.get("ground"),
                played=played,
                source="worldcupjson",
                kickoff=_parse_kickoff(match_date, m.get("time")),
            )
        )
    return out


def fetch_matches(
    cache_dir: Path,
    competition: str | None = None,
    ttl_seconds: int = 3600,
    client: httpx.Client | None = None,
    year: int = DEFAULT_YEAR,
) -> list[Match]:
    """Fetch the openfootball/worldcup.json live feed with a simple on-disk TTL cache.

    Never raises: a dead or unreachable feed falls back to a stale cache if one
    exists, else returns no live matches (the openfootball .txt feed remains the
    primary fixtures source). A *visible* warning is emitted on failure so a broken
    feed does not silently leave the pipeline running without live fixtures.
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / "worldcupjson_matches.json"

    fresh = cache_file.is_file() and (time.time() - cache_file.stat().st_mtime) < ttl_seconds
    if fresh:
        payload = json.loads(cache_file.read_text(encoding="utf-8"))
    else:
        owns = client is None
        client = client or httpx.Client(timeout=15.0)
        try:
            resp = client.get(feed_url(year))
            resp.raise_for_status()
            payload = resp.json()
            cache_file.write_text(json.dumps(payload), encoding="utf-8")
        except (httpx.HTTPError, ValueError) as e:
            _warn_dead_feed(year, e)
            if cache_file.is_file():
                payload = json.loads(cache_file.read_text(encoding="utf-8"))
            else:
                return []
        finally:
            if owns:
                client.close()
    return parse_matches(payload, competition=competition)


def _warn_dead_feed(year: int, err: Exception) -> None:
    """Emit a loud, visible warning when the live feed can't be fetched."""
    msg = (
        f"[touchline] WARNING: live World Cup feed unavailable "
        f"({feed_url(year)} failed: {err!r}) -- running WITHOUT live fixtures/results."
    )
    print(msg, file=sys.stderr)
    warnings.warn(msg)
