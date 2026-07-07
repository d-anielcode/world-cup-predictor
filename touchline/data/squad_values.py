from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path

from touchline.data.elo import EloTable, _norm
from touchline.data.teams import canonical_team


def load_squad_values(path: Path) -> dict[str, float]:
    """Load squad total market values (EUR millions) keyed by canonical team name."""
    out: dict[str, float] = {}
    with Path(path).open(encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            out[canonical_team(row["team"])] = float(row["value_meur"])
    return out


def blend_prior(elo: EloTable, values: dict[str, float], beta: float) -> EloTable:
    """Blend squad market value into the Elo prior: (1-beta)*Elo + beta*value-implied.

    Value-implied strength is the z-score of log(value) mapped onto the Elo scale
    using the mean/sd of the Elo ratings of the SAME teams (variance matching), so
    beta trades off two priors of equal spread rather than rescaling the prior's
    strength. log because squad values span two orders of magnitude (France ~1bn,
    Panama ~10m) while playing strength plainly doesn't. Teams without a value keep
    their Elo unchanged — missing data means no adjustment, never a made-up value.
    beta=0 returns an equivalent table (legacy behavior).

    VALIDATED 2026-07 — DO NOT wire into production: walk-forward over WC 2018 +
    2022 + 2026 (232 matches, period-correct values per tournament) showed beta=0
    is best pooled (Brier 0.5924 vs 0.5939 at beta=1) and beta>0 loses in 2022 AND
    2026 (the no-lookahead tournament). Squad value adds nothing beyond Elo at the
    prior level. Kept as a tested building block for any future richer approach."""
    if not values or beta == 0.0:
        return EloTable(dict(elo.by_norm))
    common = [t for t in values if _norm(t) in elo.by_norm]
    if len(common) < 3:
        return EloTable(dict(elo.by_norm))
    elos = [elo.get(t) for t in common]
    logs = [math.log(values[t]) for t in common]
    e_mu, e_sd = statistics.mean(elos), statistics.pstdev(elos)
    l_mu, l_sd = statistics.mean(logs), statistics.pstdev(logs)
    if e_sd == 0 or l_sd == 0:
        return EloTable(dict(elo.by_norm))
    blended = dict(elo.by_norm)
    for t in common:
        value_elo = e_mu + e_sd * (math.log(values[t]) - l_mu) / l_sd
        blended[_norm(t)] = (1.0 - beta) * elo.get(t) + beta * value_elo
    return EloTable(blended)
