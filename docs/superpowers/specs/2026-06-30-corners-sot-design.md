# Corner & Shots-on-Target Modeling — Phase 1 (StatsBomb World Cup)

- **Date:** 2026-06-30
- **Status:** Approved design (Phase 1). Phase 2 (live pricing) deferred to a separate spec.

## Context

Touchline prices World Cup / international goal markets with a Dixon-Coles model and
grades against Kalshi. Kalshi also lists **corner** and **shots-on-target** markets that
we currently cannot price: our match feeds (openfootball, worldcupjson,
international_results) carry only goals/results — no corner or shot data.

Data-source survey (2026-06-30):
- **football-data.co.uk** carries corners (`HC/AC`) and SoT (`HST/AST`) — but **club leagues only**.
- **FBref** has broad international coverage but **blocks automated access (HTTP 403)** — off the table.
- **StatsBomb open data** provides full event data, **free and keyless**, for the Men's
  World Cup **2018 (season 3)** and **2022 (season 106)** under `competition_id 43` (plus
  older, thinner tournaments). Per-team corners and shots-on-target are derivable from events.
- **API-Football** (free key, 100 req/day) lists Corner Kicks + Shots on Goal for
  internationals incl. live 2026 — reserved for **Phase 2**.

Decision: build and validate the corner/SoT engine on StatsBomb WC data first (on-target,
free, keyless, real national-team counts), then wire live pricing in Phase 2.

## Goals (Phase 1)

1. Derive per-team corner and shots-on-target counts for WC 2018+2022 from StatsBomb open data.
2. Fit a generic Poisson attack/defense rate model per stat, reusing the goal-model MLE.
3. Price **total** and **team** over/under for corners and SoT.
4. Walk-forward backtest the model's calibration/accuracy vs realized counts against simple baselines.
5. Answer the real question: **are national-team corner/SoT rates predictable enough to be worth betting?**

## Non-goals (Phase 1)

- Live 2026 pricing (Phase 2, API-Football).
- Kalshi corner/SoT market parsing + edge pricing (Phase 2).
- Negative-binomial / correlated (bivariate) models — only if the Phase 1 backtest shows Poisson miscalibration.
- Any change to the international `Match` / SQLite goal pipeline.

## Design

### 1. Data layer — `touchline/data/statsbomb.py`

Pull StatsBomb open-data JSON from raw GitHub (no key), with a TTL file cache like
[`footballdata.py`](../../../touchline/data/footballdata.py):
- `data/competitions.json` → resolve WC seasons `{2018: 3, 2022: 106}` under `competition_id 43`.
- `data/matches/43/{season_id}.json` → match list (date, home/away team, score).
- `data/events/{match_id}.json` → events, aggregated **per team per match**:
  - **corners** = count of `Pass` events with `pass.type.name == "Corner"` (corner kicks taken — the market definition).
  - **shots on target** = count of `Shot` events with `shot.outcome.name ∈ {"Goal", "Saved", "Saved to Post"}` (definition documented + a module-level constant so it's tunable).
  - **goals** = from the match score (cross-check vs `Shot` outcome "Goal").

Output: a list of
`MatchCounts(date, home, away, home_corners, away_corners, home_sot, away_sot, home_goals, away_goals, competition)`
dataclasses. **Separate from `Match`/DB** — club/WC stat counts are a distinct concern and
WC `Match` rows have no corner data; we don't pollute the goal pipeline with null columns.

### 2. Count rating model — `touchline/model/count_ratings.py`

`fit_count_ratings(records, stat, half_life_days, prior_weight, as_of) -> CountRatings`

The same time-weighted Poisson attack/defense MLE as [`fit.py`](../../../touchline/model/fit.py),
with two deliberate removals:
- **No Dixon-Coles τ correction** — that low-score (0-0/1-0/0-1/1-1) adjustment is
  goals-specific and meaningless at corner means (~5/team) or SoT means (~4/team).
- **No Elo prior** — none exists for corners/SoT. Ridge toward the dataset center (mean
  attack/defense → 0) with the existing `prior_min_games` floor so thin teams shrink to average.

Keeps the symmetric `home_adv` + `intercept`. `CountRatings(attack, defense, home_adv, intercept)`
exposes `expected_counts(home, away, apply_home_adv) -> (lam_home, lam_away)`.
Fit **separately for corners and for SoT** (two independent rating sets).

### 3. Pricing — `touchline/model/count_pricing.py`

`price_counts(ratings, home, away, apply_home_adv, lines) -> CountProbs`
- (λ_home, λ_away) → independent Poisson.
- **Total** over/under at given lines: `P(home_count + away_count > line)` via Poisson-sum (λ_home+λ_away).
- **Team** over/under: `P(home_count > line)`, `P(away_count > line)`.
- Poisson independence is the first cut; revisit correlation only if the backtest demands it.

### 4. Validation — `touchline/backtest/counts.py` + CLI

`backtest_counts(records, stat, eval_start, half_life_days, prior_weight)`:
- Walk-forward: for each match from `eval_start`, fit on **prior matches only**, predict total
  & team over/under at standard lines (e.g. corners 8.5–11.5, SoT 6.5–8.5), score vs realized counts.
- Metrics: Brier + log-loss, plus a **calibration gap**, against two baselines:
  (a) tournament-average rate, (b) each team's running average to date.
- Success = beats both baselines with a small calibration gap.
- CLI: `touchline backtest-counts --stat corners|sot|both` prints the per-stat table.

### 5. Tests

- **Aggregation:** corners (`pass.type Corner`) and SoT (on-target outcomes) from a small
  synthetic/sampled events fixture; goal cross-check.
- **Fit:** recovers known attack/defense on synthetic Poisson data; asserts no τ term.
- **Pricing:** Poisson total/team probabilities are monotone in line and consistent.
- **Backtest:** smoke test runs walk-forward and emits finite metrics.

## Risks / honest expectations

- **Thin fitting sample.** 128 matches, ~7 games/team, roster turnover between 2018↔2022.
  Phase 1 validates the **method + pipeline + baselines**, not production WC ratings.
  Expect heavy shrinkage to the mean and possibly only marginal lift over the team-average
  baseline — and that finding is itself the deliverable (know it before betting WC corners).
- **On-target definition** is a modeling choice (Goal/Saved/Saved to Post); documented and tunable.
- **Older WC seasons** (1958–1990) exist in StatsBomb but with thinner/older event schemas;
  Phase 1 uses 2018+2022 only, with the loader written to accept more seasons later.

## Phase 1 Results (2026-06-30)

Built and tested end-to-end (Tasks 1–6, full suite green). Live backtest on real
StatsBomb data — 2022 WC scored walk-forward off 2018 + earlier-2022 priors,
`touchline backtest-counts --stat both --eval-start 2022-11-20`, total line 9.5:

| stat | n | model Brier | base-rate Brier | calibration gap |
|---|---|---|---|---|
| corners | 64 | 0.330 | 0.226 | +0.061 |
| sot | 64 | 0.257 | 0.215 | −0.051 |

**Verdict: the model does NOT beat a naive base rate on WC corner/SoT totals** — its
confident deviations hurt (corners materially worse; SoT marginally worse). National-team
corner/SoT totals are not predictable enough from this data to carry an edge. Consistent
with the "thin fitting sample" risk above (stale 2018 priors for early-2022 games, ~7
games/team, roster turnover). **Recommendation: do NOT proceed to Phase 2 live betting on
the expectation of edge.** The engine is sound and reusable if a much broader international
fitting set later changes the picture; on current evidence, WC corner/SoT betting is a pass.

## Phase 2 (future spec — needs an API-Football free key) — ON HOLD per Phase 1 result

- API-Football (free tier) for **live 2026** + **recent internationals** → fit current
  national-team corner/SoT rates (the breadth Phase 1 lacks).
- Parse Kalshi corner / shots-on-target markets; route model probabilities through the
  existing edge pipeline (`compute_edge` / `rank_picks`) and the `knockouts`/`daily` reports.
