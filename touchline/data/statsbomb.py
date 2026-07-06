from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import httpx

# StatsBomb shot outcomes counted as "on target". "Blocked" (by a defender) and
# "Off T"/"Post"/"Wayward" are off target; "Saved Off Target" is deliberately excluded.
# Defined as a constant so the definition is auditable and tunable.
ON_TARGET = {"Goal", "Saved", "Saved to Post"}


@dataclass
class MatchCounts:
    match_date: date
    home_team: str
    away_team: str
    home_corners: int
    away_corners: int
    home_sot: int
    away_sot: int
    home_goals: int
    away_goals: int
    competition: str


def aggregate_match(events: list[dict], home_team: str, away_team: str) -> dict[str, dict[str, int]]:
    """Aggregate StatsBomb events into per-team corner and shots-on-target counts.

    Corners = Pass events with pass.type == "Corner" (the corner kick taken).
    Shots on target = Shot events whose shot.outcome is in ON_TARGET.
    Only the two named teams are tallied; other team names are ignored."""
    counts = {home_team: {"corners": 0, "sot": 0}, away_team: {"corners": 0, "sot": 0}}
    for e in events:
        team = (e.get("team") or {}).get("name")
        if team not in counts:
            continue
        etype = (e.get("type") or {}).get("name")
        if etype == "Pass":
            if ((e.get("pass") or {}).get("type") or {}).get("name") == "Corner":
                counts[team]["corners"] += 1
        elif etype == "Shot":
            if ((e.get("shot") or {}).get("outcome") or {}).get("name") in ON_TARGET:
                counts[team]["sot"] += 1
    return counts


BASE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
WC_COMPETITION_ID = 43
# StatsBomb season_id -> calendar year for the Men's World Cup (competition 43).
WC_SEASONS = {3: 2018, 106: 2022}


def parse_match_meta(m: dict) -> tuple[int, date, str, str, int, int]:
    """(match_id, date, home, away, home_goals, away_goals) from a StatsBomb match dict."""
    return (
        int(m["match_id"]),
        date.fromisoformat(m["match_date"]),
        m["home_team"]["home_team_name"],
        m["away_team"]["away_team_name"],
        int(m["home_score"]),
        int(m["away_score"]),
    )


def _cached_json(url: str, cache_file: Path, ttl_seconds: int, client: httpx.Client | None):
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    fresh = cache_file.is_file() and (time.time() - cache_file.stat().st_mtime) < ttl_seconds
    if fresh:
        return json.loads(cache_file.read_text(encoding="utf-8"))
    owns = client is None
    client = client or httpx.Client(timeout=30.0)
    try:
        resp = client.get(url)
        resp.raise_for_status()
        cache_file.write_text(resp.text, encoding="utf-8")
        return resp.json()
    finally:
        if owns:
            client.close()


def fetch_matches(season_id: int, cache_dir, client: httpx.Client | None = None,
                  competition_id: int = WC_COMPETITION_ID) -> list[dict]:
    cache_dir = Path(cache_dir)
    url = f"{BASE_URL}/matches/{competition_id}/{season_id}.json"
    return _cached_json(
        url, cache_dir / f"sb_matches_{competition_id}_{season_id}.json",
        7 * 86400, client,
    )


def fetch_events(match_id: int, cache_dir, client: httpx.Client | None = None) -> list[dict]:
    cache_dir = Path(cache_dir)
    url = f"{BASE_URL}/events/{match_id}.json"
    return _cached_json(url, cache_dir / f"sb_events_{match_id}.json", 30 * 86400, client)


def fetch_competitions(cache_dir, client: httpx.Client | None = None) -> list[dict]:
    cache_dir = Path(cache_dir)
    url = f"{BASE_URL}/competitions.json"
    return _cached_json(url, cache_dir / "sb_competitions.json", 7 * 86400, client)


REGULATION_PERIODS = (1, 2)


@dataclass
class Goal:
    """A regulation-time goal. `minute` is the effective match-clock minute:
    period-1 stoppage (recorded 45+ in period 1) is capped to 45 so minutes are
    unambiguous across halves; period-2 minutes are the raw 45..90+ clock."""
    minute: int
    period: int
    team: str


@dataclass
class MatchGoals:
    match_date: date
    home_team: str
    away_team: str
    goals: list[Goal]        # regulation goals in event-file (chronological) order
    competition: str
    went_to_extra_time: bool


def extract_goals(events: list[dict], home_team: str, away_team: str) -> list[Goal]:
    """Regulation goals only. Shot-Goal events credit the shooting team;
    'Own Goal For' events credit the benefiting team ('Own Goal Against' is the
    same goal seen from the conceding side and is ignored). Event-file order is
    chronological (StatsBomb index order), so no re-sort is needed."""
    goals: list[Goal] = []
    for e in events:
        period = e.get("period")
        if period not in REGULATION_PERIODS:
            continue
        team = (e.get("team") or {}).get("name")
        if team not in (home_team, away_team):
            continue
        etype = (e.get("type") or {}).get("name")
        if etype == "Shot":
            if ((e.get("shot") or {}).get("outcome") or {}).get("name") != "Goal":
                continue
        elif etype != "Own Goal For":
            continue
        raw = int(e.get("minute", 0))
        eff = min(raw, 45) if period == 1 else raw
        goals.append(Goal(minute=eff, period=int(period), team=team))
    return goals


# Men's international tournaments with public StatsBomb event data, verified via
# fetch_competitions on 2026-07-06. (competition_id, season_id, label). Labels are
# the walk-forward group keys; keep them unique. Pre-1990 World Cups and the U20
# WC exist in open data but are excluded: different goal-timing era, and the
# ratings match history only starts ~2005.
INTL_TOURNAMENTS: list[tuple[int, int, str]] = [
    (43, 3, "World Cup 2018"),
    (55, 43, "Euro 2020"),
    (43, 106, "World Cup 2022"),
    (1267, 107, "AFCON 2023"),
    (223, 282, "Copa America 2024"),
    (55, 282, "Euro 2024"),
]


@dataclass
class GoalTimesLoad:
    matches: list[MatchGoals]
    # Matches that did NOT go to extra time whose extracted regulation goals
    # disagree with matches.json final score — a data-quality tripwire.
    score_mismatches: int


def load_goal_times(cache_dir, tournaments: list[tuple[int, int, str]] | None = None,
                    client: httpx.Client | None = None) -> GoalTimesLoad:
    tournaments = tournaments if tournaments is not None else INTL_TOURNAMENTS
    out: list[MatchGoals] = []
    mismatches = 0
    for comp_id, season_id, label in tournaments:
        for m in fetch_matches(season_id, cache_dir, client, competition_id=comp_id):
            mid, d, home, away, hg, ag = parse_match_meta(m)
            events = fetch_events(mid, cache_dir, client)
            goals = extract_goals(events, home, away)
            went_et = any((e.get("period") or 0) >= 3 for e in events)
            if not went_et:
                reg_h = sum(1 for g in goals if g.team == home)
                reg_a = sum(1 for g in goals if g.team == away)
                if (reg_h, reg_a) != (hg, ag):
                    mismatches += 1
            out.append(MatchGoals(match_date=d, home_team=home, away_team=away,
                                  goals=goals, competition=label,
                                  went_to_extra_time=went_et))
    return GoalTimesLoad(matches=out, score_mismatches=mismatches)


def load_wc_counts(cache_dir, seasons: tuple[int, ...] = (3, 106),
                   client: httpx.Client | None = None) -> list[MatchCounts]:
    """Load per-match corner/SoT counts for the given World Cup seasons (StatsBomb ids)."""
    records: list[MatchCounts] = []
    for season_id in seasons:
        comp = f"World Cup {WC_SEASONS.get(season_id, season_id)}"
        for m in fetch_matches(season_id, cache_dir, client):
            mid, d, home, away, hg, ag = parse_match_meta(m)
            agg = aggregate_match(fetch_events(mid, cache_dir, client), home, away)
            records.append(MatchCounts(
                match_date=d, home_team=home, away_team=away,
                home_corners=agg[home]["corners"], away_corners=agg[away]["corners"],
                home_sot=agg[home]["sot"], away_sot=agg[away]["sot"],
                home_goals=hg, away_goals=ag, competition=comp))
    return records
