# In-Play Late-Game Goal-Decay Model Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Calibrate a remaining-goals ("goal decay") model from StatsBomb goal-time data and backtest it at minute 60/70/80 checkpoints against a naive base rate — the go/no-go gate for a live in-play edge module.

**Architecture:** Empirical hazard curve (fraction of regulation goals remaining after minute m) × pre-match Dixon-Coles expected totals (λ+μ from existing ratings) × a 3-bucket margin-state multiplier, giving Poisson remaining-goals. Walk-forward by tournament (decay fit on strictly earlier tournaments; ratings fit on strictly earlier matches — zero leakage). Reuses `scoreline_matrix`/`price_matrix` to reprice full in-play markets by embedding the remaining-goals matrix at the current score offset.

**Tech Stack:** Python 3.11, numpy, httpx, pytest. StatsBomb open data (free raw GitHub JSON). No new dependencies.

**Decision gate (from brainstorm, corners precedent):** the model must beat the pooled train base-rate Brier at the 70' and 80' checkpoints out-of-sample AND show a small p0 calibration gap. If it fails → record the negative verdict and do NOT build the live loop (Phase B is a separate plan, only written if this passes).

**Branch:** `inplay-decay` off `master`. The dirty `docs/predictions/2026-06-19.json` in the working tree is unrelated operator data — never stage it.

---

## File Structure

- **Import from `corners-sot-phase1` branch (unmerged, identical content keeps a future merge clean):**
  - `touchline/data/statsbomb.py` — cached StatsBomb loaders (`_cached_json`, `fetch_matches`, `fetch_events`, `parse_match_meta`, corners `MatchCounts` machinery comes along, harmless)
  - `tests/test_statsbomb.py` — its existing tests
- **Modify:** `touchline/data/statsbomb.py` — add `fetch_competitions`, multi-competition `fetch_matches`, goal-time extraction (`Goal`, `MatchGoals`, `extract_goals`, `load_goal_times`, `INTL_TOURNAMENTS`)
- **Create:** `touchline/model/inplay.py` — `HazardCurve`, `fit_hazard_curve`, `remaining_share`, `state_segments`, `DecayModel`, `fit_decay`, `remaining_lambdas`, `remaining_goals_probs`, `inplay_price`
- **Create:** `touchline/backtest/inplay.py` — `score_at`, `goals_after`, `backtest_inplay`, `make_db_lambda_lookup`, result dataclasses
- **Create:** `touchline/commands/backtest_inplay.py`; **Modify:** `touchline/commands/__init__.py`, `tests/test_cli_registry.py`
- **Tests created:** `tests/test_statsbomb_goals.py`, `tests/test_inplay_model.py`, `tests/test_inplay_backtest.py`

Naming note: `tests/test_inplay.py` already exists on master (the `daily` kickoff filter) — do not touch it; new test files use the `_model`/`_backtest` suffixes.

---

### Task 1: Branch + import the StatsBomb loader from the corners branch

**Files:**
- Create (via git): `touchline/data/statsbomb.py`, `tests/test_statsbomb.py`

- [x] **Step 1: Create the branch**

```bash
git -C C:/Users/dcho0/Documents/touchline checkout -b inplay-decay master
```

- [x] **Step 2: Import the two files exactly as they exist on the corners branch**

```bash
git -C C:/Users/dcho0/Documents/touchline checkout corners-sot-phase1 -- touchline/data/statsbomb.py tests/test_statsbomb.py
```

- [x] **Step 3: Run the imported tests**

Run: `python -m pytest tests/test_statsbomb.py -v` (from the repo root, `.venv` active)
Expected: all PASS (they are self-contained: synthetic events + monkeypatched fetchers).

- [x] **Step 4: Run the full suite to prove no interference**

Run: `python -m pytest -q`
Expected: all pass (master had ~200; plus the imported statsbomb tests).

- [x] **Step 5: Commit**

```bash
git add touchline/data/statsbomb.py tests/test_statsbomb.py
git commit -m "feat(statsbomb): import cached loaders from corners-sot-phase1"
```

---

### Task 2: Discover available international tournaments and pin `INTL_TOURNAMENTS`

StatsBomb open data ids must be verified, not assumed. Expected candidates: WC 2018 (43, 3), WC 2022 (43, 106), Euro 2020 (55, 43), Euro 2024 (55, 282), Copa América 2024 (223, 282).

**Files:**
- Modify: `touchline/data/statsbomb.py`
- Test: `tests/test_statsbomb_goals.py` (new file)

- [x] **Step 1: Write the failing test**

```python
# tests/test_statsbomb_goals.py
from touchline.data import statsbomb


def test_intl_tournaments_pinned():
    # (competition_id, season_id, label) — men's international tournaments with
    # public event data. Labels are unique (used as walk-forward group keys).
    assert len(statsbomb.INTL_TOURNAMENTS) >= 3
    labels = [t[2] for t in statsbomb.INTL_TOURNAMENTS]
    assert len(set(labels)) == len(labels)
    assert (43, 3, "World Cup 2018") in statsbomb.INTL_TOURNAMENTS
    assert (43, 106, "World Cup 2022") in statsbomb.INTL_TOURNAMENTS
```

- [x] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_statsbomb_goals.py -v`
Expected: FAIL with `AttributeError: ... no attribute 'INTL_TOURNAMENTS'`

- [x] **Step 3: Add `fetch_competitions` and run live discovery**

Add to `touchline/data/statsbomb.py` (below `fetch_events`):

```python
def fetch_competitions(cache_dir, client: httpx.Client | None = None) -> list[dict]:
    cache_dir = Path(cache_dir)
    url = f"{BASE_URL}/competitions.json"
    return _cached_json(url, cache_dir / "sb_competitions.json", 7 * 86400, client)
```

Then run discovery (from repo root):

```bash
python -c "from touchline import config; from touchline.data.statsbomb import fetch_competitions; [print(c['competition_id'], c['season_id'], c['competition_name'], c['season_name']) for c in fetch_competitions(config.CACHE_DIR) if c['competition_gender']=='male' and c['competition_international']]"
```

Expected: rows for FIFA World Cup 2018/2022, UEFA Euro 2020/2024, Copa América 2024 (exact season_ids from output).

- [x] **Step 4: Pin the constant with the VERIFIED ids from Step 3 output**

Add to `touchline/data/statsbomb.py`:

```python
# Men's international tournaments with public StatsBomb event data, verified via
# fetch_competitions on 2026-07-06. (competition_id, season_id, label). Labels are
# the walk-forward group keys; keep them unique.
INTL_TOURNAMENTS: list[tuple[int, int, str]] = [
    (43, 3, "World Cup 2018"),
    (55, 43, "Euro 2020"),
    (43, 106, "World Cup 2022"),
    (55, 282, "Euro 2024"),
    (223, 282, "Copa America 2024"),
]
```

(Adjust entries to exactly match discovery output; drop any tournament that is not in the output.)

- [x] **Step 5: Run test to verify it passes**

Run: `python -m pytest tests/test_statsbomb_goals.py -v`
Expected: PASS

- [x] **Step 6: Commit**

```bash
git add touchline/data/statsbomb.py tests/test_statsbomb_goals.py
git commit -m "feat(statsbomb): competitions discovery + pinned international tournament ids"
```

---

### Task 3: Multi-competition `fetch_matches`

Current `fetch_matches(season_id, ...)` hardcodes competition 43. Generalize with a backward-compatible keyword.

**Files:**
- Modify: `touchline/data/statsbomb.py` (the `fetch_matches` function)
- Test: `tests/test_statsbomb_goals.py`

- [x] **Step 1: Write the failing test**

Append to `tests/test_statsbomb_goals.py`:

```python
def test_fetch_matches_takes_competition_id(monkeypatch, tmp_path):
    seen = {}

    def fake_cached(url, cache_file, ttl, client):
        seen["url"] = url
        seen["cache"] = cache_file.name
        return []

    monkeypatch.setattr(statsbomb, "_cached_json", fake_cached)
    statsbomb.fetch_matches(282, tmp_path, competition_id=55)
    assert seen["url"].endswith("/matches/55/282.json")
    assert seen["cache"] == "sb_matches_55_282.json"


def test_fetch_matches_defaults_to_world_cup(monkeypatch, tmp_path):
    seen = {}

    def fake_cached(url, cache_file, ttl, client):
        seen["url"] = url
        return []

    monkeypatch.setattr(statsbomb, "_cached_json", fake_cached)
    statsbomb.fetch_matches(106, tmp_path)
    assert seen["url"].endswith("/matches/43/106.json")
```

- [x] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_statsbomb_goals.py -v`
Expected: FAIL with `TypeError: fetch_matches() got an unexpected keyword argument 'competition_id'`

- [x] **Step 3: Implement**

Replace the body of `fetch_matches` in `touchline/data/statsbomb.py`:

```python
def fetch_matches(season_id: int, cache_dir, client: httpx.Client | None = None,
                  competition_id: int = WC_COMPETITION_ID) -> list[dict]:
    cache_dir = Path(cache_dir)
    url = f"{BASE_URL}/matches/{competition_id}/{season_id}.json"
    return _cached_json(
        url, cache_dir / f"sb_matches_{competition_id}_{season_id}.json",
        7 * 86400, client,
    )
```

(The cache filename gains the competition id; old `sb_matches_{season}.json` caches are simply re-downloaded once.)

- [x] **Step 4: Run tests to verify they pass, plus the imported loader tests**

Run: `python -m pytest tests/test_statsbomb_goals.py tests/test_statsbomb.py -v`
Expected: all PASS (`load_wc_counts` still works via the default).

- [x] **Step 5: Commit**

```bash
git add touchline/data/statsbomb.py tests/test_statsbomb_goals.py
git commit -m "feat(statsbomb): multi-competition fetch_matches"
```

---

### Task 4: Regulation goal-time extraction

Goals = Shot events with `shot.outcome.name == "Goal"` (credited to the shooting team) **plus** `Own Goal For` events (credited to the benefiting team; the paired `Own Goal Against` event is ignored to avoid double counting). Regulation = periods 1–2 only (3/4 = extra time, 5 = shootout). StatsBomb minutes are a cumulative match clock (second half starts at 45); first-half stoppage is recorded as 45+ **in period 1**, which collides with early second-half minutes — so extraction stores an *effective minute*: `min(minute, 45)` for period 1, raw minute for period 2. Downstream (hazard CDF, checkpoint score state) uses one consistent rule with no period special-casing.

**Files:**
- Modify: `touchline/data/statsbomb.py`
- Test: `tests/test_statsbomb_goals.py`

- [x] **Step 1: Write the failing tests**

Append to `tests/test_statsbomb_goals.py`:

```python
from datetime import date

from touchline.data.statsbomb import extract_goals, Goal, MatchGoals


def _goal_events():
    return [
        # 12' open-play goal, France
        {"type": {"name": "Shot"}, "team": {"name": "France"}, "period": 1,
         "minute": 12, "shot": {"outcome": {"name": "Goal"}}},
        # first-half stoppage (45+2 recorded as minute 47, period 1) -> eff minute 45
        {"type": {"name": "Shot"}, "team": {"name": "Croatia"}, "period": 1,
         "minute": 47, "shot": {"outcome": {"name": "Goal"}}},
        # saved shot must not count
        {"type": {"name": "Shot"}, "team": {"name": "France"}, "period": 2,
         "minute": 60, "shot": {"outcome": {"name": "Saved"}}},
        # own goal credited to France (benefiting team)
        {"type": {"name": "Own Goal For"}, "team": {"name": "France"}, "period": 2,
         "minute": 68},
        # extra-time goal must be excluded from regulation
        {"type": {"name": "Shot"}, "team": {"name": "France"}, "period": 3,
         "minute": 97, "shot": {"outcome": {"name": "Goal"}}},
        # goal by an unnamed third team (data noise) ignored
        {"type": {"name": "Shot"}, "team": {"name": "Referee XI"}, "period": 2,
         "minute": 70, "shot": {"outcome": {"name": "Goal"}}},
    ]


def test_extract_goals_regulation_only_with_own_goals_and_stoppage_capping():
    goals = extract_goals(_goal_events(), "France", "Croatia")
    assert [(g.team, g.minute, g.period) for g in goals] == [
        ("France", 12, 1),
        ("Croatia", 45, 1),   # 45+2 capped to effective minute 45
        ("France", 68, 2),    # own goal credited to France
    ]


def test_matchgoals_constructible():
    mg = MatchGoals(match_date=date(2018, 7, 15), home_team="France",
                    away_team="Croatia", goals=[Goal(minute=12, period=1, team="France")],
                    competition="World Cup 2018", went_to_extra_time=False)
    assert mg.goals[0].minute == 12
```

- [x] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_statsbomb_goals.py -v`
Expected: FAIL with `ImportError: cannot import name 'extract_goals'`

- [x] **Step 3: Implement**

Add to `touchline/data/statsbomb.py`:

```python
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
```

- [x] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_statsbomb_goals.py -v`
Expected: PASS

- [x] **Step 5: Commit**

```bash
git add touchline/data/statsbomb.py tests/test_statsbomb_goals.py
git commit -m "feat(statsbomb): regulation goal-time extraction with own goals"
```

---

### Task 5: `load_goal_times` with score reconciliation

**Files:**
- Modify: `touchline/data/statsbomb.py`
- Test: `tests/test_statsbomb_goals.py`

- [x] **Step 1: Write the failing test**

Append to `tests/test_statsbomb_goals.py`:

```python
def test_load_goal_times_uses_injected_fetchers_and_reconciles(monkeypatch, tmp_path):
    matches = [{"match_id": 1, "match_date": "2022-12-09",
                "home_team": {"home_team_name": "Netherlands"},
                "away_team": {"away_team_name": "Argentina"},
                "home_score": 2, "away_score": 2}]
    events = [
        {"type": {"name": "Shot"}, "team": {"name": "Argentina"}, "period": 1,
         "minute": 34, "shot": {"outcome": {"name": "Goal"}}},
        {"type": {"name": "Shot"}, "team": {"name": "Argentina"}, "period": 2,
         "minute": 72, "shot": {"outcome": {"name": "Goal"}}},
        {"type": {"name": "Shot"}, "team": {"name": "Netherlands"}, "period": 2,
         "minute": 82, "shot": {"outcome": {"name": "Goal"}}},
        {"type": {"name": "Shot"}, "team": {"name": "Netherlands"}, "period": 2,
         "minute": 100, "shot": {"outcome": {"name": "Goal"}}},  # 90+11 stoppage
        # extra time was played (period 3 events exist) -> ET flag, no reconciliation
        {"type": {"name": "Pressure"}, "team": {"name": "Argentina"}, "period": 3,
         "minute": 91},
    ]
    monkeypatch.setattr(statsbomb, "fetch_matches", lambda sid, cd, client=None, competition_id=43: matches)
    monkeypatch.setattr(statsbomb, "fetch_events", lambda mid, cd, client=None: events)

    load = statsbomb.load_goal_times(tmp_path, [(43, 106, "World Cup 2022")])
    assert load.score_mismatches == 0
    (mg,) = load.matches
    assert mg.went_to_extra_time is True
    assert mg.competition == "World Cup 2022"
    assert [g.minute for g in mg.goals] == [34, 72, 82, 100]


def test_load_goal_times_counts_group_stage_mismatch(monkeypatch, tmp_path):
    matches = [{"match_id": 2, "match_date": "2022-11-21",
                "home_team": {"home_team_name": "England"},
                "away_team": {"away_team_name": "Iran"},
                "home_score": 6, "away_score": 2}]
    events = [  # only one goal extracted vs meta 6-2, no ET -> mismatch
        {"type": {"name": "Shot"}, "team": {"name": "England"}, "period": 1,
         "minute": 35, "shot": {"outcome": {"name": "Goal"}}},
    ]
    monkeypatch.setattr(statsbomb, "fetch_matches", lambda sid, cd, client=None, competition_id=43: matches)
    monkeypatch.setattr(statsbomb, "fetch_events", lambda mid, cd, client=None: events)

    load = statsbomb.load_goal_times(tmp_path, [(43, 106, "World Cup 2022")])
    assert load.score_mismatches == 1
```

- [x] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_statsbomb_goals.py -v`
Expected: FAIL with `AttributeError: ... no attribute 'load_goal_times'`

- [x] **Step 3: Implement**

Add to `touchline/data/statsbomb.py`:

```python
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
```

- [x] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_statsbomb_goals.py -v`
Expected: PASS

- [x] **Step 5: Live smoke test (downloads ~260 event files into the cache, one-time)**

```bash
python -c "from touchline import config; from touchline.data.statsbomb import load_goal_times; r = load_goal_times(config.CACHE_DIR); print(len(r.matches), 'matches,', sum(len(m.goals) for m in r.matches), 'regulation goals,', r.score_mismatches, 'mismatches')"
```

Expected: ~230–290 matches, ~600–800 goals, **0 mismatches** (a handful is tolerable if inspection shows credited-own-goal edge cases; >5 means the extraction is wrong — stop and debug before proceeding).

- [x] **Step 6: Commit**

```bash
git add touchline/data/statsbomb.py tests/test_statsbomb_goals.py
git commit -m "feat(statsbomb): load_goal_times across tournaments with score reconciliation"
```

---

### Task 6: Hazard curve — `fit_hazard_curve` / `remaining_share`

**Files:**
- Create: `touchline/model/inplay.py`
- Test: `tests/test_inplay_model.py` (new file)

- [x] **Step 1: Write the failing tests**

```python
# tests/test_inplay_model.py
from datetime import date

import pytest

from touchline.data.statsbomb import Goal, MatchGoals
from touchline.model.inplay import fit_hazard_curve, remaining_share, MAX_MINUTE


def _mg(goals, home="A", away="B"):
    return MatchGoals(match_date=date(2022, 11, 21), home_team=home, away_team=away,
                      goals=goals, competition="T", went_to_extra_time=False)


def test_hazard_curve_remaining_share_is_fraction_of_goals_after_minute():
    # goals at 10', 50', 80', 90' -> after minute 60 lie 2 of 4 goals
    m = _mg([Goal(10, 1, "A"), Goal(50, 2, "B"), Goal(80, 2, "A"), Goal(90, 2, "A")])
    curve = fit_hazard_curve([m])
    assert remaining_share(curve, 0) == pytest.approx(1.0)
    assert remaining_share(curve, 60) == pytest.approx(0.5)
    assert remaining_share(curve, 81) == pytest.approx(0.25)   # only the 90' goal left
    assert remaining_share(curve, MAX_MINUTE + 1) == pytest.approx(0.0)


def test_hazard_curve_boundary_goal_at_checkpoint_counts_as_remaining():
    # a goal AT minute 60 is scored at eff-minute >= 60 -> remaining at checkpoint 60
    m = _mg([Goal(60, 2, "A")])
    curve = fit_hazard_curve([m])
    assert remaining_share(curve, 60) == pytest.approx(1.0)
    assert remaining_share(curve, 61) == pytest.approx(0.0)


def test_hazard_curve_requires_goals():
    with pytest.raises(ValueError):
        fit_hazard_curve([_mg([])])
```

- [x] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_inplay_model.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'touchline.model.inplay'`

- [x] **Step 3: Implement**

```python
# touchline/model/inplay.py
"""Late-game goal-decay ("remaining goals") model.

Remaining regulation goals from minute m are modeled as Poisson with intensity
    (lam + mu) * remaining_share(m) * margin_mult[state]
where lam/mu are the pre-match Dixon-Coles expected goals, remaining_share is an
empirical hazard curve (fraction of regulation goals scored at effective minute
>= m, stoppage included at its recorded minute), and margin_mult is a 3-bucket
multiplier for the current score margin (0 = level, 1, 2 = two or more).

The current margin's multiplier is applied to the whole remaining window — a
knowing simplification (the state collapses after the next goal anyway)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from touchline.data.statsbomb import MatchGoals
from touchline.model.dixon_coles import scoreline_matrix
from touchline.model.pricing import MarketProbs, price_matrix

# Recorded regulation minutes run past 90 (second-half stoppage); 105 covers the
# longest stoppage observed in the data with headroom.
MAX_MINUTE = 105


@dataclass
class HazardCurve:
    # cum_share[m] = fraction of regulation goals at effective minute < m,
    # m in 0..MAX_MINUTE+1 (so cum_share[0]=0.0 and cum_share[MAX_MINUTE+1]=1.0).
    cum_share: np.ndarray


def fit_hazard_curve(matches: list[MatchGoals]) -> HazardCurve:
    counts = np.zeros(MAX_MINUTE + 1)
    for mg in matches:
        for g in mg.goals:
            counts[min(g.minute, MAX_MINUTE)] += 1
    total = counts.sum()
    if total == 0:
        raise ValueError("cannot fit a hazard curve on zero goals")
    cum = np.concatenate([[0.0], np.cumsum(counts) / total])
    return HazardCurve(cum_share=cum)


def remaining_share(curve: HazardCurve, minute: int) -> float:
    """Fraction of a match's goal intensity at effective minute >= `minute`
    (a goal AT the checkpoint minute counts as remaining)."""
    m = int(np.clip(minute, 0, len(curve.cum_share) - 1))
    return float(1.0 - curve.cum_share[m])
```

- [x] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_inplay_model.py -v`
Expected: PASS

- [x] **Step 5: Commit**

```bash
git add touchline/model/inplay.py tests/test_inplay_model.py
git commit -m "feat(inplay): empirical goal-time hazard curve"
```

---

### Task 7: Margin-state segments + `fit_decay`

Closed-form Poisson MLE for the 3 margin multipliers: `g_s = observed goals in state s / (mean_total * hazard-share exposure in state s)`. Each match's segments cover the full [0, MAX_MINUTE+1) timeline, so exposures sum to ~1.0 per match and the multipliers are a proper reweighting (weighted average ≈ 1).

**Boundary convention (matters):** a goal at minute *t* ends its segment at *t*, and the *next* segment starts at *t* — but the goal's own hazard mass (`counts[t]`) belongs to the **pre-goal** state that produced it. Exposure therefore uses a +1-shifted window (`cum[t1+1] - cum[t0+1]`), so minute-*t* mass lands in the segment that *ends* at *t*. Without the shift, every goal's mass is credited to the post-goal state and the multipliers are systematically wrong.

**Files:**
- Modify: `touchline/model/inplay.py`
- Test: `tests/test_inplay_model.py`

- [x] **Step 1: Write the failing tests**

Append to `tests/test_inplay_model.py`:

```python
from touchline.model.inplay import state_segments, fit_decay


def test_state_segments_track_margin_buckets():
    m = _mg([Goal(30, 1, "A"), Goal(60, 2, "A"), Goal(75, 2, "B")])
    segs = state_segments(m)
    assert segs == [
        (0, 30, 0),                 # 0-0 level
        (30, 60, 1),                # 1-0
        (60, 75, 2),                # 2-0
        (75, MAX_MINUTE + 1, 1),    # 2-1
    ]


def test_state_segments_goalless_match_is_one_level_segment():
    assert state_segments(_mg([])) == [(0, MAX_MINUTE + 1, 0)]


def test_fit_decay_uniform_level_scoring_gives_neutral_multipliers():
    # Two matches, each with one goal at 89' scored from a LEVEL game. With the
    # +1-shifted exposure, all hazard mass (minute 89) lands in the level
    # segment that ends at 89 -> exposure[0] = 1.0/match, observed[0] = 1/match,
    # mean_total = 1.0 -> mult[0] = 1.0 exactly. Buckets with zero exposure
    # default to neutral 1.0.
    ms = [_mg([Goal(89, 2, "A")]), _mg([Goal(89, 2, "B")])]
    model = fit_decay(ms)
    assert model.mean_total == pytest.approx(1.0)
    assert model.margin_mult[0] == pytest.approx(1.0)
    assert model.margin_mult[1] == pytest.approx(1.0)  # no exposure -> neutral
    assert model.margin_mult[2] == pytest.approx(1.0)


def test_fit_decay_goal_is_attributed_to_the_state_before_it():
    # Match 1: goal at 50' from level (state 0), goal at 70' while ahead (state 1).
    # Match 2: goalless (pure level exposure). Hazard mass: half at 50, half at 70.
    # Exposures (+1 shift): state0 = 0.5 (m1 pre-50) + 1.0 (m2) = 1.5; state1 = 0.5.
    # Observed: state0 = 1, state1 = 1. mean_total = 1.0.
    model = fit_decay([_mg([Goal(50, 2, "A"), Goal(70, 2, "A")]), _mg([])])
    assert model.margin_mult[0] == pytest.approx(1 / 1.5)
    assert model.margin_mult[1] == pytest.approx(2.0)
    assert model.margin_mult[2] == pytest.approx(1.0)  # no exposure -> neutral
```

- [x] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_inplay_model.py -v`
Expected: FAIL with `ImportError: cannot import name 'state_segments'`

- [x] **Step 3: Implement**

Append to `touchline/model/inplay.py`:

```python
def state_segments(mg: MatchGoals) -> list[tuple[int, int, int]]:
    """(start_minute, end_minute, margin_bucket) segments covering
    [0, MAX_MINUTE+1). The margin bucket is min(2, |home-away|) during the
    segment; a goal ends its segment and starts the next one."""
    segs: list[tuple[int, int, int]] = []
    h = a = 0
    start = 0
    for g in mg.goals:
        bucket = min(2, abs(h - a))
        if g.minute > start:
            segs.append((start, g.minute, bucket))
            start = g.minute
        if g.team == mg.home_team:
            h += 1
        else:
            a += 1
    segs.append((start, MAX_MINUTE + 1, min(2, abs(h - a))))
    return segs


def _goal_state_buckets(mg: MatchGoals) -> list[int]:
    """Margin bucket in effect just BEFORE each goal (the state that produced it)."""
    buckets: list[int] = []
    h = a = 0
    for g in mg.goals:
        buckets.append(min(2, abs(h - a)))
        if g.team == mg.home_team:
            h += 1
        else:
            a += 1
    return buckets


@dataclass
class DecayModel:
    curve: HazardCurve
    margin_mult: dict[int, float]   # bucket (0 level / 1 / 2 = two+) -> multiplier
    mean_total: float               # train-set mean regulation goals per match


def _exposure_share(curve: HazardCurve, t0: int, t1: int) -> float:
    """Hazard mass a state segment [t0, t1) is exposed to. The +1 shift
    attributes a goal-minute's mass to the segment that ENDS at that minute —
    i.e. to the state in effect when the goal was scored, not the state the
    goal created."""
    last = len(curve.cum_share) - 1
    hi = int(np.clip(t1 + 1, 0, last))
    lo = int(np.clip(t0 + 1, 0, last))
    return float(curve.cum_share[hi] - curve.cum_share[lo])


def fit_decay(matches: list[MatchGoals]) -> DecayModel:
    curve = fit_hazard_curve(matches)
    mean_total = sum(len(m.goals) for m in matches) / len(matches)
    observed = {0: 0.0, 1: 0.0, 2: 0.0}
    exposure = {0: 0.0, 1: 0.0, 2: 0.0}   # in hazard-share units (~1 per match)
    for mg in matches:
        for (t0, t1, b) in state_segments(mg):
            exposure[b] += _exposure_share(curve, t0, t1)
        for b in _goal_state_buckets(mg):
            observed[b] += 1
    mult: dict[int, float] = {}
    for b in (0, 1, 2):
        expected = mean_total * exposure[b]
        mult[b] = observed[b] / expected if expected > 0 else 1.0
    return DecayModel(curve=curve, margin_mult=mult, mean_total=mean_total)
```

- [x] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_inplay_model.py -v`
Expected: PASS

- [x] **Step 5: Commit**

```bash
git add touchline/model/inplay.py tests/test_inplay_model.py
git commit -m "feat(inplay): margin-state exposure decomposition + decay model fit"
```

---

### Task 8: Remaining-goals probabilities + full in-play market repricing

`inplay_price` builds the remaining-goals scoreline matrix (rho=0: the Dixon-Coles tau was fitted on full matches, not partial windows) and embeds it at the current-score offset, so `price_matrix` prices final-score markets (1X2, totals over FULL-match lines, BTTS, correct score) with zero new market code.

**Files:**
- Modify: `touchline/model/inplay.py`
- Test: `tests/test_inplay_model.py`

- [x] **Step 1: Write the failing tests**

Append to `tests/test_inplay_model.py`:

```python
from touchline.model.inplay import (
    DecayModel, HazardCurve, remaining_lambdas, remaining_goals_probs, inplay_price,
)
import numpy as np


def _flat_model(mult=None):
    # Linear hazard: goals uniform over minutes 0..MAX_MINUTE -> share(m) linear.
    n = MAX_MINUTE + 2
    cum = np.linspace(0.0, 1.0, n)
    return DecayModel(curve=HazardCurve(cum_share=cum),
                      margin_mult=mult or {0: 1.0, 1: 1.0, 2: 1.0},
                      mean_total=2.6)


def test_remaining_lambdas_scale_by_share_and_margin():
    model = _flat_model(mult={0: 1.0, 1: 0.8, 2: 1.0})
    lam, mu = remaining_lambdas(model, 1.5, 1.0, 0, 0, 0)
    assert (lam, mu) == (pytest.approx(1.5), pytest.approx(1.0))  # full match, level
    lam1, mu1 = remaining_lambdas(model, 1.5, 1.0, 0, 1, 0)       # one-goal margin
    assert lam1 == pytest.approx(1.5 * 0.8)
    assert mu1 == pytest.approx(1.0 * 0.8)


def test_remaining_goals_probs_is_poisson_over_total_remaining():
    import math
    model = _flat_model()
    p0, p1, p2 = remaining_goals_probs(model, 1.5, 1.0, 0, 0, 0)
    lam_tot = 2.5
    assert p0 == pytest.approx(math.exp(-lam_tot))
    assert p1 == pytest.approx(lam_tot * math.exp(-lam_tot))
    assert p0 + p1 + p2 == pytest.approx(1.0)


def test_inplay_price_embeds_current_score():
    model = _flat_model()
    # 2-0 late: home win prob must dominate; over 2.5 = P(at least 1 more goal).
    probs = inplay_price(model, 1.3, 1.1, 85, 2, 0, total_lines=[2.5])
    assert probs.home > 0.9
    assert probs.away < 0.01
    # over 2.5 with current total 2 == P(>=1 more remaining goal)
    p0, _, _ = remaining_goals_probs(model, 1.3, 1.1, 85, 2, 0)
    assert probs.over[2.5] == pytest.approx(1.0 - p0, abs=1e-6)


def test_inplay_price_btts_reflects_current_scorers():
    model = _flat_model()
    # away already scored: BTTS = P(home scores at least once more)
    probs = inplay_price(model, 1.3, 1.1, 60, 0, 1)
    lam, _ = remaining_lambdas(model, 1.3, 1.1, 60, 0, 1)
    import math
    assert probs.btts_yes == pytest.approx(1.0 - math.exp(-lam), abs=1e-6)
```

- [x] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_inplay_model.py -v`
Expected: FAIL with `ImportError: cannot import name 'remaining_lambdas'`

- [x] **Step 3: Implement**

Append to `touchline/model/inplay.py`:

```python
def remaining_lambdas(model: DecayModel, lam: float, mu: float, minute: int,
                      home_score: int, away_score: int) -> tuple[float, float]:
    share = remaining_share(model.curve, minute)
    g = model.margin_mult[min(2, abs(home_score - away_score))]
    return lam * share * g, mu * share * g


def remaining_goals_probs(model: DecayModel, lam: float, mu: float, minute: int,
                          home_score: int, away_score: int) -> tuple[float, float, float]:
    """(P(0 more), P(exactly 1 more), P(2+ more)) regulation goals."""
    lr, mr = remaining_lambdas(model, lam, mu, minute, home_score, away_score)
    lam_tot = lr + mr
    p0 = math.exp(-lam_tot)
    p1 = lam_tot * p0
    return p0, p1, max(0.0, 1.0 - p0 - p1)


def inplay_price(model: DecayModel, lam: float, mu: float, minute: int,
                 home_score: int, away_score: int,
                 total_lines: list[float] | None = None,
                 handicap_lines: list[float] | None = None,
                 score_lines: list[tuple[int, int]] | None = None,
                 max_goals: int = 10) -> MarketProbs:
    """Reprice full-match markets mid-game: remaining-goals matrix (independent
    Poisson; the DC tau is a full-match low-score correction, so rho=0 here)
    embedded at the current-score offset, then priced with the standard
    price_matrix (total/handicap lines stay in FULL-match units)."""
    lr, mr = remaining_lambdas(model, lam, mu, minute, home_score, away_score)
    rem = scoreline_matrix(lr, mr, rho=0.0, max_goals=max_goals)
    n = max(home_score, away_score) + max_goals + 1
    final = np.zeros((n, n))
    final[home_score:home_score + max_goals + 1,
          away_score:away_score + max_goals + 1] = rem
    return price_matrix(final, total_lines, handicap_lines, score_lines)
```

- [x] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_inplay_model.py -v`
Expected: PASS

- [x] **Step 5: Commit**

```bash
git add touchline/model/inplay.py tests/test_inplay_model.py
git commit -m "feat(inplay): remaining-goals Poisson + in-play market repricing"
```

---

### Task 9: Walk-forward backtest

Tournaments ordered by first match date; each is evaluated with a decay model fit on all strictly earlier tournaments (the earliest is train-only). Pre-match λ/μ come from an injected `lambda_lookup(mg) -> (lam, mu) | None` (None = skip: unknown team or no prior data) so the core is DB-free and testable; `make_db_lambda_lookup` wires the real per-date walk-forward `fit_ratings` (same convention as `backtest/harness.py`: strictly-prior matches, `apply_home_adv=True`).

Baseline to beat: the pooled TRAIN distribution of `min(2, goals after checkpoint)` — a constant per-checkpoint predictor.

**Files:**
- Create: `touchline/backtest/inplay.py`
- Test: `tests/test_inplay_backtest.py` (new file)

- [x] **Step 1: Write the failing tests**

```python
# tests/test_inplay_backtest.py
from datetime import date

import pytest

from touchline.data.statsbomb import Goal, MatchGoals
from touchline.backtest.inplay import score_at, goals_after, backtest_inplay


def _mg(goals, comp, d, home="A", away="B"):
    return MatchGoals(match_date=d, home_team=home, away_team=away, goals=goals,
                      competition=comp, went_to_extra_time=False)


def test_score_at_and_goals_after():
    m = _mg([Goal(30, 1, "A"), Goal(70, 2, "B"), Goal(88, 2, "A")],
            "T", date(2022, 11, 21))
    assert score_at(m, 60) == (1, 0)
    assert goals_after(m, 60) == 2
    assert score_at(m, 70) == (1, 0)      # goal AT 70 counts as remaining
    assert goals_after(m, 70) == 2
    assert goals_after(m, 89) == 0


def test_backtest_walks_forward_by_tournament():
    train = [_mg([Goal(20, 1, "A"), Goal(75, 2, "B")], "T1", date(2018, 6, 1))
             for _ in range(4)]
    eval_ = [_mg([Goal(80, 2, "A")], "T2", date(2022, 11, 21)),
             _mg([], "T2", date(2022, 11, 22))]
    res = backtest_inplay(train + eval_, lambda mg: (1.3, 1.2), checkpoints=(70,))
    assert res.eval_tournaments == ["T2"]
    (cp,) = res.checkpoints
    assert cp.minute == 70
    assert cp.n == 2
    assert 0.0 <= cp.brier <= 2.0
    assert 0.0 <= cp.base_brier <= 2.0
    assert 0.0 <= cp.p0_mean <= 1.0
    assert cp.p0_rate == pytest.approx(0.5)   # one of the two had 0 goals after 70


def test_backtest_skips_matches_lambda_lookup_declines():
    train = [_mg([Goal(20, 1, "A")], "T1", date(2018, 6, 1))]
    eval_ = [_mg([], "T2", date(2022, 11, 21)), _mg([], "T2", date(2022, 11, 22))]

    def lookup(mg):
        return None if mg.match_date == date(2022, 11, 22) else (1.3, 1.2)

    res = backtest_inplay(train + eval_, lookup, checkpoints=(70,))
    assert res.skipped == 1
    assert res.checkpoints[0].n == 1


def test_backtest_needs_two_tournaments():
    only = [_mg([Goal(20, 1, "A")], "T1", date(2018, 6, 1))]
    with pytest.raises(ValueError):
        backtest_inplay(only, lambda mg: (1.3, 1.2), checkpoints=(70,))
```

- [x] **Step 2: Run tests to verify they fail**

Run: `python -m pytest tests/test_inplay_backtest.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'touchline.backtest.inplay'`

- [x] **Step 3: Implement**

```python
# touchline/backtest/inplay.py
"""Walk-forward backtest for the in-play goal-decay model.

Split is by TOURNAMENT (decay curves are tournament-regime objects): each eval
tournament uses a decay model fit on all strictly earlier tournaments. Pre-match
lambdas come from a caller-supplied lookup so the core stays DB-free."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Callable

from touchline.data.statsbomb import MatchGoals
from touchline.data.teams import canonical_team
from touchline.data.elo import EloTable
from touchline.model.fit import fit_ratings
from touchline.model.inplay import fit_decay, remaining_goals_probs
from touchline.models import Match
from touchline.backtest.scoring import brier_score

CHECKPOINT_MINUTES = (60, 70, 80)

LambdaLookup = Callable[[MatchGoals], tuple[float, float] | None]


def score_at(mg: MatchGoals, minute: int) -> tuple[int, int]:
    """(home, away) score just before `minute` (a goal AT the minute is remaining)."""
    h = a = 0
    for g in mg.goals:
        if g.minute < minute:
            if g.team == mg.home_team:
                h += 1
            else:
                a += 1
    return h, a


def goals_after(mg: MatchGoals, minute: int) -> int:
    return sum(1 for g in mg.goals if g.minute >= minute)


@dataclass
class CheckpointScore:
    minute: int
    n: int
    brier: float        # multiclass Brier over {0, 1, 2+} remaining goals
    base_brier: float   # constant train-distribution predictor at this checkpoint
    p0_mean: float      # mean predicted P(no more goals) — calibration numerator
    p0_rate: float      # realized rate of "no more goals"


@dataclass
class InplayBacktestResult:
    eval_tournaments: list[str]
    skipped: int        # eval matches dropped (unknown team / no prior ratings)
    checkpoints: list[CheckpointScore] = field(default_factory=list)


def _train_base(train: list[MatchGoals], minute: int) -> tuple[float, float, float]:
    counts = [0, 0, 0]
    for mg in train:
        counts[min(2, goals_after(mg, minute))] += 1
    total = sum(counts)
    return tuple(c / total for c in counts) if total else (1 / 3, 1 / 3, 1 / 3)


def backtest_inplay(matches: list[MatchGoals], lambda_lookup: LambdaLookup,
                    checkpoints: tuple[int, ...] = CHECKPOINT_MINUTES,
                    ) -> InplayBacktestResult:
    by_comp: dict[str, list[MatchGoals]] = {}
    for mg in matches:
        by_comp.setdefault(mg.competition, []).append(mg)
    ordered = sorted(by_comp, key=lambda c: min(m.match_date for m in by_comp[c]))
    if len(ordered) < 2:
        raise ValueError("walk-forward needs at least 2 tournaments (1 train, 1 eval)")

    skipped = 0
    # per checkpoint: (model probs, base probs, outcomes)
    rows: dict[int, tuple[list, list, list]] = {m: ([], [], []) for m in checkpoints}
    for i, comp in enumerate(ordered):
        if i == 0:
            continue
        train = [m for c in ordered[:i] for m in by_comp[c]]
        decay = fit_decay(train)
        bases = {m: _train_base(train, m) for m in checkpoints}
        for mg in by_comp[comp]:
            lams = lambda_lookup(mg)
            if lams is None:
                skipped += 1
                continue
            lam, mu = lams
            for m in checkpoints:
                h, a = score_at(mg, m)
                probs = remaining_goals_probs(decay, lam, mu, m, h, a)
                rows[m][0].append(probs)
                rows[m][1].append(bases[m])
                rows[m][2].append(min(2, goals_after(mg, m)))

    scores = []
    for m in checkpoints:
        preds, base, outs = rows[m]
        n = len(outs)
        p0_mean = sum(p[0] for p in preds) / n if n else 0.0
        p0_rate = sum(1 for o in outs if o == 0) / n if n else 0.0
        scores.append(CheckpointScore(
            minute=m, n=n,
            brier=brier_score(preds, outs),
            base_brier=brier_score(base, outs),
            p0_mean=p0_mean, p0_rate=p0_rate,
        ))
    return InplayBacktestResult(eval_tournaments=ordered[1:], skipped=skipped,
                                checkpoints=scores)


def make_db_lambda_lookup(db_matches: list[Match], elo: EloTable,
                          half_life_days: float, prior_weight: float) -> LambdaLookup:
    """Pre-match lambdas from a per-date walk-forward fit on the match DB
    (strictly-prior matches only; same convention as backtest/harness.py).
    Returns None for teams absent from the fitted ratings — a silent
    league-average default would poison the eval."""
    played = sorted(
        [m for m in db_matches if m.played and m.home_goals is not None
         and m.away_goals is not None],
        key=lambda m: m.match_date,
    )
    fits: dict[date, object] = {}

    def lookup(mg: MatchGoals) -> tuple[float, float] | None:
        d = mg.match_date
        if d not in fits:
            prior = [p for p in played if p.match_date < d]
            fits[d] = (fit_ratings(prior, elo, half_life_days=half_life_days,
                                   prior_weight=prior_weight, as_of=d)
                       if prior else None)
        ratings = fits[d]
        if ratings is None:
            return None
        home, away = canonical_team(mg.home_team), canonical_team(mg.away_team)
        if home not in ratings.attack or away not in ratings.attack:
            return None
        return ratings.expected_goals(home, away, apply_home_adv=True)

    return lookup
```

- [x] **Step 4: Run tests to verify they pass**

Run: `python -m pytest tests/test_inplay_backtest.py -v`
Expected: PASS

- [x] **Step 5: Commit**

```bash
git add touchline/backtest/inplay.py tests/test_inplay_backtest.py
git commit -m "feat(backtest): walk-forward in-play remaining-goals backtest"
```

---

### Task 10: CLI command `backtest-inplay`

**Files:**
- Create: `touchline/commands/backtest_inplay.py`
- Modify: `touchline/commands/__init__.py`, `tests/test_cli_registry.py`

- [x] **Step 1: Write the failing test**

In `tests/test_cli_registry.py`, add `"backtest-inplay"` to the `EXPECTED` set:

```python
EXPECTED = {
    "ingest", "fetch-elo", "fit-ratings", "price", "kalshi-discover", "daily",
    "capture-prices", "backtest-market", "backtest-club", "backtest", "knockouts",
    "backtest-inplay",
}
```

- [x] **Step 2: Run test to verify it fails**

Run: `python -m pytest tests/test_cli_registry.py -v`
Expected: FAIL — `test_registry_covers_all_commands` set mismatch.

- [x] **Step 3: Implement the command module**

```python
# touchline/commands/backtest_inplay.py
from __future__ import annotations

from touchline import config
from touchline.data.elo import EloTable, load_elo
from touchline.data.statsbomb import fetch_competitions, load_goal_times
from touchline.backtest.inplay import backtest_inplay, make_db_lambda_lookup
from touchline.storage.db import Database


def register(sub) -> None:
    p = sub.add_parser(
        "backtest-inplay",
        help="Walk-forward backtest of the in-play goal-decay model (StatsBomb)",
    )
    p.add_argument("--checkpoints", default="60,70,80",
                   help="Comma-separated checkpoint minutes")
    p.add_argument("--half-life-days", type=float, default=900.0)
    p.add_argument("--prior-weight", type=float, default=0.05)
    p.add_argument("--list-competitions", action="store_true",
                   help="List StatsBomb open-data competitions and exit")
    p.set_defaults(func=run)


def run(args) -> int:
    if args.list_competitions:
        for c in fetch_competitions(config.CACHE_DIR):
            print(f"{c['competition_id']:>4} {c['season_id']:>4} "
                  f"{c['competition_name']} {c['season_name']} "
                  f"({c['competition_gender']}"
                  f"{', intl' if c.get('competition_international') else ''})")
        return 0

    load = load_goal_times(config.CACHE_DIR)
    print(f"Loaded {len(load.matches)} matches, "
          f"{sum(len(m.goals) for m in load.matches)} regulation goals "
          f"({load.score_mismatches} score mismatches).")

    db = Database(config.DB_PATH)
    db.init_schema()
    elo_path = config.CACHE_DIR / "elo.csv"
    elo = load_elo(elo_path) if elo_path.is_file() else EloTable()
    lookup = make_db_lambda_lookup(db.all_matches(), elo,
                                   half_life_days=args.half_life_days,
                                   prior_weight=args.prior_weight)
    checkpoints = tuple(int(x) for x in args.checkpoints.split(","))
    res = backtest_inplay(load.matches, lookup, checkpoints=checkpoints)

    print(f"Eval tournaments: {', '.join(res.eval_tournaments)} "
          f"(skipped {res.skipped} matches without ratings).")
    print("Remaining-goals {0,1,2+} multiclass Brier vs train base rate:")
    for cp in res.checkpoints:
        verdict = "BEATS base" if cp.brier < cp.base_brier else "below base"
        print(f"  {cp.minute}': n={cp.n} Brier={cp.brier:.4f} "
              f"(base {cp.base_brier:.4f}) {verdict} | "
              f"P(no more goals) predicted {cp.p0_mean:.1%} vs actual {cp.p0_rate:.1%}")
    return 0
```

- [x] **Step 4: Register it**

In `touchline/commands/__init__.py`, add `backtest_inplay` to both the import and `ALL_COMMANDS`:

```python
from touchline.commands import (
    ingest, fetch_elo, fit_ratings, price, kalshi_discover, daily,
    capture_prices, backtest_market, backtest_club, backtest, knockouts,
    backtest_inplay,
)

ALL_COMMANDS = [
    ingest, fetch_elo, fit_ratings, price, kalshi_discover, daily,
    capture_prices, backtest_market, backtest_club, backtest, knockouts,
    backtest_inplay,
]
```

- [x] **Step 5: Run tests to verify they pass**

Run: `python -m pytest tests/test_cli_registry.py -v`
Expected: PASS (all three registry tests, including register/run presence).

- [x] **Step 6: Run the full suite**

Run: `python -m pytest -q`
Expected: all pass.

- [x] **Step 7: Commit**

```bash
git add touchline/commands/backtest_inplay.py touchline/commands/__init__.py tests/test_cli_registry.py
git commit -m "feat(cli): backtest-inplay command"
```

---

### Task 11: Live run, results, and the go/no-go verdict

**Files:**
- Modify: `docs/superpowers/plans/2026-07-06-inplay-goal-decay.md` (append a Results section)

- [x] **Step 1: Run the real backtest**

```bash
python -m touchline.cli backtest-inplay
```

(Or however `cli.py` is invoked per its `__main__` convention — check `python -m touchline.cli --help` first.)

Expected: a per-checkpoint table. First run downloads ~260 event JSONs (one-time, cached).

- [x] **Step 2: Sanity-check the decay model's fitted numbers**

```bash
python -c "from touchline import config; from touchline.data.statsbomb import load_goal_times; from touchline.model.inplay import fit_decay, remaining_share; r = load_goal_times(config.CACHE_DIR); m = fit_decay(r.matches); print('mean total', round(m.mean_total, 2)); print('margin mult', {k: round(v, 3) for k, v in m.margin_mult.items()}); print('share left @60/70/80:', [round(remaining_share(m.curve, x), 3) for x in (60, 70, 80)])"
```

Expected sanity ranges (literature priors, not pass/fail): mean_total ≈ 2.3–2.8; share left @70 ≈ 0.28–0.40 (late goals are over-represented); margin multipliers within ~0.7–1.3.

- [x] **Step 3: Record results + verdict in this plan file**

Append a `## Results (2026-07-06)` section with: the checkpoint table verbatim, fitted hazard/multiplier numbers, and the explicit verdict against the decision gate (beats base at 70' AND 80', p0 gap small). Positive → Phase B (live Kalshi loop) gets its own plan. Negative → record retirement (corners precedent) and stop.

- [x] **Step 4: Commit**

```bash
git add docs/superpowers/plans/2026-07-06-inplay-goal-decay.md
git commit -m "docs: in-play decay backtest results + go/no-go verdict"
```

---

## Results (2026-07-06)

**Data:** 314 matches / 771 regulation goals across 6 tournaments (WC 2018: 64, Euro 2020: 51, WC 2022: 64, AFCON 2023: 52, Copa América 2024: 32, Euro 2024: 51). **0 score mismatches** — extraction reconciles perfectly with official scores. 5 eval matches skipped (teams without ratings coverage).

**Fitted decay (full pool):** mean_total 2.46; hazard share remaining @60/70/80 = 0.418 / 0.298 / 0.192 (30% of goals come after 70' — late-game loading confirmed; uniform would be 22%); margin multipliers level 0.96 / one-goal 1.02 / two+ 1.11 (blowouts run hot, level games slightly cold). All within the pre-registered sanity ranges.

**Walk-forward backtest (n=245 eval matches, 5 eval tournaments):**

| Checkpoint | Brier | Base Brier | Verdict | paired t | model better | P(0 more) pred vs actual |
|---|---|---|---|---|---|---|
| 60' | 0.6588 | 0.6696 | beats base | −1.27 | 60% | 36.9% vs 40.0% |
| 70' | 0.6083 | 0.6175 | beats base | −1.31 | 55% | 49.3% vs 51.8% |
| 80' | 0.5136 | 0.5171 | beats base | −0.73 | 54% | 63.7% vs 62.9% |

**Verdict: PASS on the letter of the gate, with an honest caveat.** The model beats the train base rate at all three checkpoints (gate required 70' and 80') and the p0 calibration gaps are small (−3.1 / −2.5 / +0.8 pp). However, the improvement over naive time-decay is NOT statistically significant on this sample (|t| ≈ 1.3) — it is a consistent-direction, modest information gain from team strength + margin state, not a proven predictive edge. This is categorically better than the corners result (which was WORSE than base by 0.10 — deviations actively hurt); here deviations help, just not provably at n=245.

**What this means for Phase B:** the property that matters for a live edge-flagger is *calibration* (model fair value must be trustworthy when compared to a market price), and that is demonstrated. The unproven part is whether Kalshi's in-play prices are worse-calibrated than this model — the pre-match lesson (PRs #18/#19: market beat the model on every market type at the close) says never assume that. Phase B should therefore be built as a *measurement-first* tool: log model-vs-market divergences live, treat flagged edges as second-opinion signals only, small size, and grade the record before believing it.

## Explicitly Out of Scope (Phase B — separate plan, only if the gate passes)

- Live score polling (ESPN unofficial scoreboard API or equivalent), the `inplay` live CLI command, Kalshi book comparison, edge flagging, and the no-trade window around goals/VAR/red cards.
- Red-card state in the decay model (rare; adds parameters; revisit only with evidence).
- Persisting the fitted DecayModel (refit from cache is seconds).
