from __future__ import annotations

from dataclasses import dataclass
from datetime import date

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
