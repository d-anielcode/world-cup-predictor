from __future__ import annotations

import csv
import io
import time
from datetime import datetime
from pathlib import Path

import httpx

from touchline.data.statsbomb import MatchCounts
from touchline.models import Match

# football-data.co.uk publishes one CSV per league-season with results AND bookmaker
# closing odds — ideal for a model-vs-market backtest on CLUB leagues (our Dixon-Coles
# engine is team-agnostic; it just needs results). E0 = English Premier League.
BASE_URL = "https://www.football-data.co.uk/mmz4281"


def _f(value: str | None) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def parse_csv(text: str, competition: str) -> list[tuple[Match, tuple[float, float, float]]]:
    """Parse a football-data.co.uk league CSV into (Match, closing-odds) pairs.

    Uses the market-average closing odds (AvgCH/CD/CA), falling back to Bet365 closing
    (B365CH/CD/CA). Rows without a full set of closing odds or final goals are skipped
    (unplayed/postponed). Odds are decimal (home, draw, away)."""
    out: list[tuple[Match, tuple[float, float, float]]] = []
    for r in csv.DictReader(io.StringIO(text)):
        hg, ag = _f(r.get("FTHG")), _f(r.get("FTAG"))
        oh = _f(r.get("AvgCH")) or _f(r.get("B365CH"))
        od = _f(r.get("AvgCD")) or _f(r.get("B365CD"))
        oa = _f(r.get("AvgCA")) or _f(r.get("B365CA"))
        home, away = (r.get("HomeTeam") or "").strip(), (r.get("AwayTeam") or "").strip()
        if hg is None or ag is None or not home or not away:
            continue
        if not (oh and od and oa):
            continue
        try:
            d = datetime.strptime(r["Date"].strip(), "%d/%m/%Y").date()
        except (KeyError, ValueError):
            try:
                d = datetime.strptime(r["Date"].strip(), "%d/%m/%y").date()
            except (KeyError, ValueError):
                continue
        out.append((
            Match(match_date=d, home_team=home, away_team=away,
                  home_goals=int(hg), away_goals=int(ag), competition=competition,
                  stage=None, venue=None, played=True, source="footballdata"),
            (oh, od, oa),
        ))
    return out


def fetch_season(
    league: str, season: str, cache_dir: Path, ttl_seconds: int = 86400,
    client: httpx.Client | None = None,
) -> list[tuple[Match, tuple[float, float, float]]]:
    """Fetch one league-season CSV (e.g. league='E0', season='2526') with a TTL cache.

    `season` is football-data's 4-digit code: '2526' = 2025/26."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"fd_{league}_{season}.csv"
    import time
    fresh = cache_file.is_file() and (time.time() - cache_file.stat().st_mtime) < ttl_seconds
    if fresh:
        text = cache_file.read_text(encoding="utf-8-sig")
    else:
        owns = client is None
        client = client or httpx.Client(timeout=30.0, follow_redirects=True)
        try:
            resp = client.get(f"{BASE_URL}/{season}/{league}.csv")
            resp.raise_for_status()
            text = resp.text
            cache_file.write_text(text, encoding="utf-8")
        finally:
            if owns:
                client.close()
    return parse_csv(text, competition=league)


def _i(value: str | None) -> int | None:
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _parse_date(value: str | None):
    value = (value or "").strip()
    for fmt in ("%d/%m/%Y", "%d/%m/%y"):
        try:
            return datetime.strptime(value, fmt).date()
        except ValueError:
            continue
    return None


def parse_csv_counts(text: str, competition: str) -> list[MatchCounts]:
    """Parse a football-data.co.uk CSV into MatchCounts: corners (HC/AC), shots on
    target (HST/AST), shots (HS/AS), goals (FTHG/FTAG). Rows missing any of these
    counts, the teams, or a parseable date are skipped."""
    out: list[MatchCounts] = []
    for r in csv.DictReader(io.StringIO(text)):
        home, away = (r.get("HomeTeam") or "").strip(), (r.get("AwayTeam") or "").strip()
        hc, ac = _i(r.get("HC")), _i(r.get("AC"))
        hst, ast = _i(r.get("HST")), _i(r.get("AST"))
        hs, as_ = _i(r.get("HS")), _i(r.get("AS"))
        hg, ag = _i(r.get("FTHG")), _i(r.get("FTAG"))
        d = _parse_date(r.get("Date"))
        if not home or not away or d is None or None in (hc, ac, hst, ast, hs, as_, hg, ag):
            continue
        out.append(MatchCounts(
            match_date=d, home_team=home, away_team=away,
            home_corners=hc, away_corners=ac, home_sot=hst, away_sot=ast,
            home_goals=hg, away_goals=ag, competition=competition,
            home_shots=hs, away_shots=as_))
    return out


def load_club_counts(league: str, seasons: list[str], cache_dir,
                     client: httpx.Client | None = None,
                     ttl_seconds: int = 86400) -> list[MatchCounts]:
    """Load per-match corner/SoT/shot counts for a league across seasons (football-data
    codes, e.g. league='E0', seasons=['2425','2526']). Uses the same cached CSV files
    as fetch_season (fd_<league>_<season>.csv)."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    owns = client is None
    client = client or httpx.Client(timeout=30.0)
    out: list[MatchCounts] = []
    try:
        for season in seasons:
            cache_file = cache_dir / f"fd_{league}_{season}.csv"
            fresh = cache_file.is_file() and (time.time() - cache_file.stat().st_mtime) < ttl_seconds
            if fresh:
                text = cache_file.read_text(encoding="utf-8", errors="ignore")
            else:
                resp = client.get(f"{BASE_URL}/{season}/{league}.csv")
                resp.raise_for_status()
                text = resp.text
                cache_file.write_text(text, encoding="utf-8")
            out.extend(parse_csv_counts(text, f"{league} {season}"))
    finally:
        if owns:
            client.close()
    return out
