# Corner & Shots-on-Target Modeling (Phase 1, StatsBomb WC) — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a corner/shots-on-target rate model to Touchline, built and backtested on free StatsBomb World Cup open data (2018 + 2022).

**Architecture:** Derive per-team corner/SoT counts from StatsBomb event JSON → fit a generic Poisson attack/defense model (the goal-model MLE, minus the Dixon-Coles τ and the Elo prior) separately for corners and SoT → price total/team over-under via Poisson → walk-forward backtest vs realized counts and a baseline. Kept entirely separate from the international `Match`/SQLite goal pipeline.

**Tech Stack:** Python 3.11, numpy, scipy (`optimize.minimize`, `stats.poisson`), httpx, pytest. Spec: `docs/superpowers/specs/2026-06-30-corners-sot-design.md`.

---

## File Structure

- Create `touchline/data/statsbomb.py` — StatsBomb open-data loader + event aggregation → `MatchCounts`.
- Create `touchline/model/count_ratings.py` — `CountRatings` + `fit_count_ratings` (generic Poisson attack/defense MLE).
- Create `touchline/model/count_pricing.py` — `CountProbs` + `price_counts` (Poisson total/team over-under).
- Create `touchline/backtest/counts.py` — `backtest_counts` (walk-forward vs realized counts + baseline).
- Modify `touchline/cli.py` — add the `backtest-counts` subcommand.
- Create tests: `tests/test_statsbomb.py`, `tests/test_count_ratings.py`, `tests/test_count_pricing.py`, `tests/test_backtest_counts.py`, `tests/test_cli_counts.py`.

All `pytest` commands assume the venv interpreter: `./.venv/Scripts/python.exe -m pytest`.

---

## Task 1: StatsBomb event aggregation → per-team counts

**Files:**
- Create: `touchline/data/statsbomb.py`
- Test: `tests/test_statsbomb.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_statsbomb.py
from datetime import date
from touchline.data.statsbomb import aggregate_match, MatchCounts, ON_TARGET


def _events():
    # Two corners + one on-target (Saved) for Netherlands; one corner + one on-target
    # (Goal) for Morocco; plus an off-target shot that must NOT count.
    return [
        {"type": {"name": "Pass"}, "team": {"name": "Netherlands"}, "pass": {"type": {"name": "Corner"}}},
        {"type": {"name": "Pass"}, "team": {"name": "Netherlands"}, "pass": {"type": {"name": "Corner"}}},
        {"type": {"name": "Pass"}, "team": {"name": "Netherlands"}, "pass": {"type": {"name": "Throw-in"}}},
        {"type": {"name": "Shot"}, "team": {"name": "Netherlands"}, "shot": {"outcome": {"name": "Saved"}}},
        {"type": {"name": "Shot"}, "team": {"name": "Morocco"}, "shot": {"outcome": {"name": "Off T"}}},
        {"type": {"name": "Shot"}, "team": {"name": "Morocco"}, "shot": {"outcome": {"name": "Goal"}}},
        {"type": {"name": "Pass"}, "team": {"name": "Morocco"}, "pass": {"type": {"name": "Corner"}}},
        {"type": {"name": "Pressure"}, "team": {"name": "Referee XI"}},  # unrelated team ignored
    ]


def test_on_target_set():
    assert ON_TARGET == {"Goal", "Saved", "Saved to Post"}


def test_aggregate_counts_corners_and_sot_per_team():
    agg = aggregate_match(_events(), "Netherlands", "Morocco")
    assert agg["Netherlands"] == {"corners": 2, "sot": 1}
    assert agg["Morocco"] == {"corners": 1, "sot": 1}  # Off T excluded


def test_matchcounts_is_constructible():
    mc = MatchCounts(match_date=date(2022, 12, 10), home_team="Netherlands",
                     away_team="Morocco", home_corners=2, away_corners=1,
                     home_sot=1, away_sot=1, home_goals=0, away_goals=0,
                     competition="World Cup 2022")
    assert mc.home_corners == 2 and mc.away_sot == 1
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_statsbomb.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'touchline.data.statsbomb'`.

- [ ] **Step 3: Write minimal implementation**

```python
# touchline/data/statsbomb.py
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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_statsbomb.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add touchline/data/statsbomb.py tests/test_statsbomb.py
git commit -m "feat(statsbomb): aggregate events into per-team corner/SoT counts"
```

---

## Task 2: StatsBomb metadata parse + cached loaders

**Files:**
- Modify: `touchline/data/statsbomb.py`
- Test: `tests/test_statsbomb.py`

- [ ] **Step 1: Write the failing test**

```python
# append to tests/test_statsbomb.py
from touchline.data import statsbomb


def test_parse_match_meta():
    m = {"match_id": 3869685, "match_date": "2022-12-09",
         "home_team": {"home_team_name": "Netherlands"},
         "away_team": {"away_team_name": "Argentina"},
         "home_score": 2, "away_score": 2}
    mid, d, home, away, hg, ag = statsbomb.parse_match_meta(m)
    assert mid == 3869685
    assert d == date(2022, 12, 9)
    assert (home, away, hg, ag) == ("Netherlands", "Argentina", 2, 2)


def test_load_wc_counts_uses_injected_fetchers(monkeypatch):
    matches = [{"match_id": 1, "match_date": "2022-12-09",
                "home_team": {"home_team_name": "Netherlands"},
                "away_team": {"away_team_name": "Morocco"},
                "home_score": 0, "away_score": 1}]
    events = [
        {"type": {"name": "Pass"}, "team": {"name": "Netherlands"}, "pass": {"type": {"name": "Corner"}}},
        {"type": {"name": "Shot"}, "team": {"name": "Morocco"}, "shot": {"outcome": {"name": "Goal"}}},
    ]
    monkeypatch.setattr(statsbomb, "fetch_matches", lambda season_id, cache_dir, client=None: matches)
    monkeypatch.setattr(statsbomb, "fetch_events", lambda match_id, cache_dir, client=None: events)

    recs = statsbomb.load_wc_counts(cache_dir="ignored", seasons=(106,))
    assert len(recs) == 1
    r = recs[0]
    assert (r.home_team, r.away_team) == ("Netherlands", "Morocco")
    assert r.home_corners == 1 and r.away_sot == 1
    assert r.home_goals == 0 and r.away_goals == 1
    assert r.competition == "World Cup 2022"
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_statsbomb.py -k "meta or load_wc" -v`
Expected: FAIL — `AttributeError: module 'touchline.data.statsbomb' has no attribute 'parse_match_meta'`.

- [ ] **Step 3: Write minimal implementation**

```python
# append to touchline/data/statsbomb.py
import json
import time
from pathlib import Path

import httpx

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


def fetch_matches(season_id: int, cache_dir, client: httpx.Client | None = None) -> list[dict]:
    cache_dir = Path(cache_dir)
    url = f"{BASE_URL}/matches/{WC_COMPETITION_ID}/{season_id}.json"
    return _cached_json(url, cache_dir / f"sb_matches_{season_id}.json", 7 * 86400, client)


def fetch_events(match_id: int, cache_dir, client: httpx.Client | None = None) -> list[dict]:
    cache_dir = Path(cache_dir)
    url = f"{BASE_URL}/events/{match_id}.json"
    return _cached_json(url, cache_dir / f"sb_events_{match_id}.json", 30 * 86400, client)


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
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_statsbomb.py -v`
Expected: PASS (5 tests).

- [ ] **Step 5: Commit**

```bash
git add touchline/data/statsbomb.py tests/test_statsbomb.py
git commit -m "feat(statsbomb): cached match/event loaders -> MatchCounts"
```

---

## Task 3: Count rating model (Poisson attack/defense MLE)

**Files:**
- Create: `touchline/model/count_ratings.py`
- Test: `tests/test_count_ratings.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_count_ratings.py
import math
from datetime import date

from touchline.data.statsbomb import MatchCounts
from touchline.model.count_ratings import fit_count_ratings, CountRatings


def test_expected_counts_matches_formula():
    r = CountRatings(attack={"A": 0.3, "B": -0.1}, defense={"A": 0.2, "B": -0.05},
                     home_adv=0.1, intercept=math.log(5.0))
    lam, mu = r.expected_counts("A", "B", apply_home_adv=True)
    assert lam == math.exp(math.log(5.0) + 0.3 - (-0.05) + 0.05)
    assert mu == math.exp(math.log(5.0) + (-0.1) - 0.2 - 0.05)


def test_unknown_team_is_league_average():
    r = CountRatings(attack={"A": 0.5}, defense={"A": 0.0}, home_adv=0.0, intercept=0.0)
    lam, mu = r.expected_counts("A", "Unknown", apply_home_adv=False)
    assert mu == math.exp(0.0)  # unknown attack/defense -> 0.0


def _synthetic(n_per_pair=30):
    # "Strong" takes many corners, "Weak" few, regardless of side.
    recs = []
    d = date(2022, 1, 1)
    for i in range(n_per_pair):
        recs.append(MatchCounts(d, "Strong", "Weak", 9, 2, 0, 0, 0, 0, "syn"))
        recs.append(MatchCounts(d, "Weak", "Strong", 2, 9, 0, 0, 0, 0, "syn"))
    return recs


def test_fit_recovers_attack_ordering():
    r = fit_count_ratings(_synthetic(), stat="corners", half_life_days=3650.0,
                          prior_weight=0.01, as_of=date(2022, 6, 1))
    assert r.attack["Strong"] > r.attack["Weak"]
    lam_strong, _ = r.expected_counts("Strong", "Weak", apply_home_adv=False)
    lam_weak, _ = r.expected_counts("Weak", "Strong", apply_home_adv=False)
    assert lam_strong > lam_weak
    assert 6.0 < lam_strong < 12.0  # near the generating mean of ~9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_count_ratings.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'touchline.model.count_ratings'`.

- [ ] **Step 3: Write minimal implementation**

```python
# touchline/model/count_ratings.py
from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from datetime import date

import numpy as np
from scipy.optimize import minimize

# Identifiability: softly pin mean attack/defense to 0 (the intercept carries the level).
_CENTER_PENALTY = 100.0


@dataclass
class CountRatings:
    attack: dict[str, float]
    defense: dict[str, float]
    home_adv: float
    intercept: float

    def expected_counts(self, home: str, away: str, apply_home_adv: bool) -> tuple[float, float]:
        """(lambda_home, lambda_away) expected counts; symmetric home_adv; unknown
        teams default to 0.0 attack/defense (league-average). Mirrors Ratings.expected_goals."""
        ah, dh = self.attack.get(home, 0.0), self.defense.get(home, 0.0)
        aa, da = self.attack.get(away, 0.0), self.defense.get(away, 0.0)
        half = self.home_adv / 2 if apply_home_adv else 0.0
        return math.exp(self.intercept + ah - da + half), math.exp(self.intercept + aa - dh - half)


def _stat_counts(records, stat: str):
    if stat == "corners":
        return [(r.home_corners, r.away_corners) for r in records]
    if stat == "sot":
        return [(r.home_sot, r.away_sot) for r in records]
    raise ValueError(f"unknown stat: {stat!r}")


def _decay_weight(match_day: date, as_of: date, half_life_days: float) -> float:
    age = max((as_of - match_day).days, 0)
    return math.exp(-math.log(2) / half_life_days * age)


def fit_count_ratings(records, stat: str, half_life_days: float, prior_weight: float,
                      as_of: date, prior_min_games: float = 3.0) -> CountRatings:
    """Time-weighted Poisson attack/defense MLE on a count stat (corners or SoT).

    Same shape as the goal model's fit_ratings but WITHOUT the Dixon-Coles low-score tau
    correction (goals-specific) and WITHOUT the Elo prior (none exists for these stats):
    attack/defense are ridged toward 0 (the center), scaled per effective match with a
    `prior_min_games` floor so thin teams shrink to average. Uses a numerical gradient —
    the WC dataset is small (~128 matches), so analytic gradients aren't needed."""
    teams = sorted({r.home_team for r in records} | {r.away_team for r in records})
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)
    pairs = _stat_counts(records, stat)
    hi = np.array([idx[r.home_team] for r in records], dtype=int)
    ai = np.array([idx[r.away_team] for r in records], dtype=int)
    hc = np.array([p[0] for p in pairs], dtype=float)
    ac = np.array([p[1] for p in pairs], dtype=float)
    w = np.array([_decay_weight(r.match_date, as_of, half_life_days) for r in records])
    wsum = float(w.sum()) if len(records) else 1.0
    team_w = np.zeros(n)
    np.add.at(team_w, hi, w)
    np.add.at(team_w, ai, w)
    team_w_ridge = np.maximum(team_w, prior_min_games)
    mean_count = float((hc.mean() + ac.mean()) / 2) if len(records) else 4.0
    intercept0 = math.log(max(mean_count, 0.1))

    def unpack(p):
        return p[:n], p[n:2 * n], p[2 * n], p[2 * n + 1]

    def nll(p):
        attack, defense, home_adv, intercept = unpack(p)
        half = home_adv / 2
        log_lam = intercept + attack[hi] - defense[ai] + half
        log_mu = intercept + attack[ai] - defense[hi] - half
        lam, mu = np.exp(log_lam), np.exp(log_mu)
        ll = hc * log_lam - lam + ac * log_mu - mu          # Poisson (drop constant log k!)
        weighted = np.sum(w * ll)
        ridge = prior_weight * np.sum(team_w_ridge * (attack ** 2 + defense ** 2))
        center = _CENTER_PENALTY * wsum * (attack.mean() ** 2 + defense.mean() ** 2)
        return -weighted + ridge + center

    x0 = np.concatenate([np.zeros(n), np.zeros(n), [0.0], [intercept0]])
    res = minimize(nll, x0, method="L-BFGS-B")
    if not res.success:
        warnings.warn(f"fit_count_ratings: optimizer did not converge: {res.message}")
    attack, defense, home_adv, intercept = unpack(res.x)
    return CountRatings(
        attack={t: float(attack[idx[t]]) for t in teams},
        defense={t: float(defense[idx[t]]) for t in teams},
        home_adv=float(home_adv), intercept=float(intercept))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_count_ratings.py -v`
Expected: PASS (3 tests).

- [ ] **Step 5: Commit**

```bash
git add touchline/model/count_ratings.py tests/test_count_ratings.py
git commit -m "feat(model): Poisson attack/defense count ratings (no tau, no Elo)"
```

---

## Task 4: Count pricing (Poisson total/team over-under)

**Files:**
- Create: `touchline/model/count_pricing.py`
- Test: `tests/test_count_pricing.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_count_pricing.py
import math

from touchline.model.count_ratings import CountRatings
from touchline.model.count_pricing import price_counts, CountProbs


def _ratings():
    # Both teams ~4.5 expected (neutral): attack/defense 0, intercept=log(4.5).
    return CountRatings(attack={"A": 0.0, "B": 0.0}, defense={"A": 0.0, "B": 0.0},
                        home_adv=0.0, intercept=math.log(4.5))


def test_lambdas_and_total():
    cp = price_counts(_ratings(), "A", "B", apply_home_adv=False,
                      total_lines=[8.5, 9.5], team_lines=[3.5, 4.5])
    assert isinstance(cp, CountProbs)
    assert abs(cp.lam_home - 4.5) < 1e-9 and abs(cp.lam_away - 4.5) < 1e-9
    # P(total > 8.5) with total ~ Poisson(9): just above one half.
    assert 0.50 < cp.total_over[8.5] < 0.60


def test_over_is_monotone_decreasing_in_line():
    cp = price_counts(_ratings(), "A", "B", apply_home_adv=False,
                      total_lines=[8.5, 9.5, 10.5], team_lines=[3.5, 4.5, 5.5])
    assert cp.total_over[8.5] > cp.total_over[9.5] > cp.total_over[10.5]
    assert cp.home_over[3.5] > cp.home_over[4.5] > cp.home_over[5.5]
    for v in list(cp.total_over.values()) + list(cp.home_over.values()):
        assert 0.0 <= v <= 1.0
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_count_pricing.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'touchline.model.count_pricing'`.

- [ ] **Step 3: Write minimal implementation**

```python
# touchline/model/count_pricing.py
from __future__ import annotations

import math
from dataclasses import dataclass

from scipy.stats import poisson

from touchline.model.count_ratings import CountRatings

DEFAULT_TOTAL_LINES = [8.5, 9.5, 10.5, 11.5]
DEFAULT_TEAM_LINES = [3.5, 4.5, 5.5]


@dataclass
class CountProbs:
    lam_home: float
    lam_away: float
    total_over: dict[float, float]   # line -> P(home_count + away_count > line)
    home_over: dict[float, float]    # line -> P(home_count > line)
    away_over: dict[float, float]    # line -> P(away_count > line)


def _p_over(lam: float, line: float) -> float:
    """P(X > line) for X ~ Poisson(lam). For a half-line like 8.5 this is P(X >= 9)
    = 1 - cdf(floor(line))."""
    return float(1.0 - poisson.cdf(math.floor(line), lam))


def price_counts(ratings: CountRatings, home: str, away: str, apply_home_adv: bool,
                 total_lines: list[float] | None = None,
                 team_lines: list[float] | None = None) -> CountProbs:
    """Price total and per-team over-under for a count stat via independent Poissons.
    The sum of two independent Poissons is Poisson(lam_home + lam_away)."""
    total_lines = DEFAULT_TOTAL_LINES if total_lines is None else total_lines
    team_lines = DEFAULT_TEAM_LINES if team_lines is None else team_lines
    lam, mu = ratings.expected_counts(home, away, apply_home_adv=apply_home_adv)
    total = lam + mu
    return CountProbs(
        lam_home=lam, lam_away=mu,
        total_over={ln: _p_over(total, ln) for ln in total_lines},
        home_over={ln: _p_over(lam, ln) for ln in team_lines},
        away_over={ln: _p_over(mu, ln) for ln in team_lines})
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_count_pricing.py -v`
Expected: PASS (2 tests).

- [ ] **Step 5: Commit**

```bash
git add touchline/model/count_pricing.py tests/test_count_pricing.py
git commit -m "feat(model): Poisson total/team over-under pricing for counts"
```

---

## Task 5: Walk-forward count backtest

**Files:**
- Create: `touchline/backtest/counts.py`
- Test: `tests/test_backtest_counts.py`

Reuse existing scorers from `touchline/backtest/scoring.py`: `binary_brier(preds, acts)`, `base_rate_brier(acts)`, `calibration_gap(preds, acts)` (already used by `backtest/harness.py`).

- [ ] **Step 1: Write the failing test**

```python
# tests/test_backtest_counts.py
from datetime import date

from touchline.data.statsbomb import MatchCounts
from touchline.backtest.counts import backtest_counts, CountBacktestResult


def _records():
    # Strong always out-corners Weak; an over/under model fit on history should
    # beat the base rate at line 9.5 (Strong-vs-Weak games clear it, the reverse don't).
    recs = []
    base = date(2022, 1, 1)
    for i in range(40):
        d = date(2022, 1, 1 + (i % 27))
        recs.append(MatchCounts(d, "Strong", "Weak", 9, 3, 0, 0, 0, 0, "syn"))
        recs.append(MatchCounts(d, "Weak", "Strong", 3, 9, 0, 0, 0, 0, "syn"))
    return recs


def test_backtest_runs_and_scores():
    res = backtest_counts(_records(), stat="corners", eval_start=date(2022, 1, 8),
                          half_life_days=3650.0, prior_weight=0.01, total_lines=[9.5])
    assert isinstance(res, CountBacktestResult)
    assert res.stat == "corners"
    assert res.n > 0
    assert 0.0 <= res.total_brier <= 1.0
    # Model should be no worse than predicting the base rate.
    assert res.total_brier <= res.total_base_brier + 1e-9
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_backtest_counts.py -v`
Expected: FAIL — `ModuleNotFoundError: No module named 'touchline.backtest.counts'`.

- [ ] **Step 3: Write minimal implementation**

```python
# touchline/backtest/counts.py
from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from touchline.model.count_ratings import fit_count_ratings
from touchline.model.count_pricing import price_counts
from touchline.backtest.scoring import binary_brier, base_rate_brier, calibration_gap


@dataclass
class CountBacktestResult:
    stat: str
    n: int
    total_brier: float
    total_base_brier: float
    total_calibration_gap: float


def _realized_total(r, stat: str) -> int:
    return (r.home_corners + r.away_corners) if stat == "corners" else (r.home_sot + r.away_sot)


def backtest_counts(records, stat: str, eval_start: date, half_life_days: float,
                    prior_weight: float, total_lines: list[float] | None = None
                    ) -> CountBacktestResult:
    """Walk-forward: for each match on/after eval_start, fit count ratings on prior
    matches only and score the total over/under prediction against the realized count.
    Ratings are re-fit per distinct as-of date (cached) to bound cost."""
    total_lines = [9.5] if total_lines is None else total_lines
    recs = sorted(records, key=lambda r: r.match_date)
    fits: dict[date, object] = {}
    preds: list[float] = []
    acts: list[float] = []
    for r in recs:
        if r.match_date < eval_start:
            continue
        if r.match_date not in fits:
            prior = [p for p in recs if p.match_date < r.match_date]
            if not prior:
                continue
            fits[r.match_date] = fit_count_ratings(prior, stat, half_life_days=half_life_days,
                                                   prior_weight=prior_weight, as_of=r.match_date)
        ratings = fits.get(r.match_date)
        if ratings is None:
            continue
        cp = price_counts(ratings, r.home_team, r.away_team, apply_home_adv=True,
                          total_lines=total_lines, team_lines=[])
        realized = _realized_total(r, stat)
        for ln in total_lines:
            preds.append(cp.total_over[ln])
            acts.append(1.0 if realized > ln else 0.0)
    return CountBacktestResult(
        stat=stat, n=len(preds),
        total_brier=binary_brier(preds, acts),
        total_base_brier=base_rate_brier(acts),
        total_calibration_gap=calibration_gap(preds, acts))
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_backtest_counts.py -v`
Expected: PASS.

If `base_rate_brier`/`calibration_gap` have a different signature than assumed, open `touchline/backtest/scoring.py` and match the exact call (they are the same ones `backtest/harness.py` already calls).

- [ ] **Step 5: Commit**

```bash
git add touchline/backtest/counts.py tests/test_backtest_counts.py
git commit -m "feat(backtest): walk-forward count over/under backtest vs realized + base rate"
```

---

## Task 6: CLI `backtest-counts` command

**Files:**
- Modify: `touchline/cli.py` (imports near the other model imports; subparser after the `backtest` block ~line 167; handler before the final `return 1` ~line 481)
- Test: `tests/test_cli_counts.py`

- [ ] **Step 1: Write the failing test**

```python
# tests/test_cli_counts.py
from datetime import date

from touchline import cli
from touchline.data import statsbomb
from touchline.data.statsbomb import MatchCounts


def test_backtest_counts_command(monkeypatch, capsys):
    recs = []
    for i in range(40):
        d = date(2022, 1, 1 + (i % 27))
        recs.append(MatchCounts(d, "Strong", "Weak", 9, 3, 1, 0, 0, 0, "syn"))
        recs.append(MatchCounts(d, "Weak", "Strong", 3, 9, 0, 1, 0, 0, "syn"))
    monkeypatch.setattr(cli.statsbomb, "load_wc_counts", lambda *a, **k: recs)

    rc = cli.main(["backtest-counts", "--stat", "corners", "--eval-start", "2022-01-08"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "corners" in out.lower()
    assert "brier" in out.lower()
```

- [ ] **Step 2: Run test to verify it fails**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_cli_counts.py -v`
Expected: FAIL — argparse exits non-zero / `invalid choice: 'backtest-counts'`.

- [ ] **Step 3: Write minimal implementation**

Add the import near the other `touchline.data` imports (after `from touchline.data import kalshi_history`):

```python
from touchline.data import statsbomb
```

Add the count backtest function `backtest_counts` import near the model imports (after `from touchline.model.knockout import advance_probs`):

```python
from touchline.backtest.counts import backtest_counts
```

Register the subparser immediately after the `bt_p` (`backtest`) block, before `args = parser.parse_args(argv)`:

```python
    bc_p = sub.add_parser("backtest-counts",
                          help="Walk-forward corner/SoT over-under backtest on StatsBomb WC data")
    bc_p.add_argument("--stat", choices=["corners", "sot", "both"], default="both")
    bc_p.add_argument("--eval-start", default="2022-11-20",
                      help="Only score matches on/after this ISO date")
    bc_p.add_argument("--half-life-days", type=float, default=3650.0)
    bc_p.add_argument("--prior-weight", type=float, default=0.05)
    bc_p.add_argument("--line", type=float, default=9.5, help="Total over/under line to score")
```

Add the handler before the final `return 1`:

```python
    if args.command == "backtest-counts":
        records = statsbomb.load_wc_counts(config.CACHE_DIR)
        if not records:
            print("No StatsBomb count records loaded.")
            return 1
        stats = ["corners", "sot"] if args.stat == "both" else [args.stat]
        eval_start = date.fromisoformat(args.eval_start)
        print(f"Count backtest on {len(records)} WC matches (line {args.line}, "
              f"eval>={args.eval_start})")
        print(f"{'stat':8s} {'n':>4s} {'brier':>7s} {'base':>7s} {'cal_gap':>8s}")
        for stat in stats:
            res = backtest_counts(records, stat, eval_start=eval_start,
                                  half_life_days=args.half_life_days,
                                  prior_weight=args.prior_weight, total_lines=[args.line])
            print(f"{res.stat:8s} {res.n:4d} {res.total_brier:7.3f} "
                  f"{res.total_base_brier:7.3f} {res.total_calibration_gap:8.3f}")
        return 0
```

- [ ] **Step 4: Run test to verify it passes**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_cli_counts.py -v`
Expected: PASS.

- [ ] **Step 5: Run the full suite**

Run: `./.venv/Scripts/python.exe -m pytest -q`
Expected: all green (existing + new tests).

- [ ] **Step 6: Commit**

```bash
git add touchline/cli.py tests/test_cli_counts.py
git commit -m "feat(cli): backtest-counts command for corner/SoT over-under"
```

---

## Task 7: Live data smoke check (manual, no commit)

**Files:** none (operational verification)

- [ ] **Step 1: Pull real StatsBomb data and run the backtest end-to-end**

Run:
```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m touchline.cli backtest-counts --stat both --eval-start 2022-11-20
```
Expected: a `corners` and `sot` row print with `n > 0` and `brier` populated. This downloads the StatsBomb match + event JSON (cached under `CACHE_DIR`) for the 2018 + 2022 World Cups.

- [ ] **Step 2: Record the headline finding**

Note whether `brier < base` for each stat (model beats the base rate) or not. Per the spec, a weak result is itself a valid Phase-1 outcome — capture it for the Phase 2 go/no-go decision and add a one-line note to the spec's "Risks / honest expectations" section.

---

## Self-Review

**Spec coverage:**
- Data layer (StatsBomb loader + aggregation → MatchCounts) → Tasks 1–2. ✅
- Count rating model (Poisson, no τ, no Elo, separate corners/SoT) → Task 3. ✅
- Pricing (total + team over/under) → Task 4. ✅
- Validation (walk-forward vs realized + baseline) → Task 5. ✅
- CLI `backtest-counts --stat corners|sot|both` → Task 6. ✅
- Tests for aggregation, fit (τ-free), pricing, backtest → Tasks 1–6. ✅
- "Answer whether rates are predictable" → Task 7 (live smoke + record finding). ✅

**Placeholder scan:** No TBD/TODO; every code step is complete and runnable.

**Type consistency:** `MatchCounts` fields are used identically in Tasks 1/2/3/5/6. `CountRatings(attack, defense, home_adv, intercept)` and `.expected_counts(home, away, apply_home_adv)` match across Tasks 3/4/5. `CountProbs(lam_home, lam_away, total_over, home_over, away_over)` consistent in Tasks 4/5. `fit_count_ratings(records, stat, half_life_days, prior_weight, as_of, prior_min_games=3.0)` and `backtest_counts(records, stat, eval_start, half_life_days, prior_weight, total_lines=None)` consistent across Tasks 3/5/6. CLI uses `cli.statsbomb` / `cli.backtest_counts` matching the imports added in Task 6.

**Note on `scoring.py`:** Task 5 assumes `binary_brier`, `base_rate_brier`, `calibration_gap` signatures as used by `backtest/harness.py`. If they differ, match the existing harness call sites (Task 5 Step 4 note).
