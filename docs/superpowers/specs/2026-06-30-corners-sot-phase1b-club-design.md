# Corner / Shots / SoT Modeling — Phase 1b (Club leagues, per-team)

- **Date:** 2026-06-30
- **Status:** Design for review. Builds on Phase 1 (`2026-06-30-corners-sot-design.md`).
- **Branch:** off `corners-sot-phase1` (reuses the Phase 1 count engine).

## Context — why move to club leagues

Phase 1 (StatsBomb World Cup) built the count engine and validated it on real data. The
diagnostic that followed was decisive:

- **There IS a real per-team signal** — in-sample the model beats the base rate (corners
  Brier 0.185 vs 0.234; SoT 0.174 vs 0.199), and corner tendency persists across
  tournaments (corr(2018, 2022) = **0.47** for teams in both). Playstyle is a sticky trait.
- **But it didn't generalize out-of-sample** (corners 0.330, SoT 0.257 — worse than base).
  Signature of *estimate noise from thin data* (~7 games/team) + roster turnover, not absence
  of signal.
- **Per-match noise caps corners specifically**: per-game total corners mean 9.0, sd **3.1**
  — pure Poisson noise alone gives sd ≈ 3.0. Almost no exploitable match-level structure.
  **SoT is over-dispersed** (sd 3.8 vs Poisson 2.9) → more signal than corners.

Conclusion: the fix is **more games per team + stable squads**, not a shorter window. (A
"last 5 games" average has sd ≈ 3/√5 ≈ 1.3 — it *adds* noise given how stable the trait is.)
Club leagues provide exactly that: **football-data.co.uk CSVs (already fetched, free, no key)
carry `HC/AC` corners, `HS/AS` shots, `HST/AST` shots-on-target, ~38 games/team/season,
stable squads** (verified present + populated, e.g. fd_B1_2425.csv).

## Goals (Phase 1b)

1. Extend the Phase 1 count engine to club data via football-data.co.uk.
2. Per-team, recency-weighted ratings for **corners, SoT, and shots** (reusing `fit_count_ratings`).
3. Walk-forward backtest vs the base rate on a data-rich league.
4. Answer decisively: **does a per-team count model beat the base rate where the data can
   support it?** SoT-first (most signal per the Phase 1 over-dispersion).

## Non-goals (Phase 1b)

- Joint "shots-inform-corners" attacking-pressure model — Phase 1c **only if** the independent
  models show edge here. (YAGNI: don't build the joint model on faith.)
- Live / Kalshi / market integration; bookmaker corner odds (football-data has none → we
  validate predictive calibration vs realized counts, not market edge).
- World Cup / international (Phase 1 showed it's data-starved for this).
- A literal 5-game window (rejected by the diagnostic above).

## Design — maximal reuse of the Phase 1 engine

### 1. Data — extend `touchline/data/footballdata.py`
- `parse_csv_counts(text, competition) -> list[MatchCounts]`: read `HC/AC` (corners),
  `HST/AST` (SoT), `HS/AS` (shots), `FTHG/FTAG` (goals); skip rows missing any. Reuses the
  existing date parsing + `fetch_season` TTL cache.
- `load_club_counts(league, seasons, cache_dir) -> list[MatchCounts]`: fetch+parse each
  season CSV (e.g. league="E0", seasons=["2122","2223","2324","2425","2526"]).

### 2. `MatchCounts` — add shots (`touchline/data/statsbomb.py`)
Add `home_shots: int = 0`, `away_shots: int = 0` **with defaults** so the existing StatsBomb
`load_wc_counts` (which doesn't set them) is unaffected.

### 3. Count model — `touchline/model/count_ratings.py`
Extend `_stat_counts` to handle `"shots"` (returns `(home_shots, away_shots)`). `fit_count_ratings`
is otherwise unchanged; club runs use a shorter **half-life ≈ 365 days** (recency-weighted,
the same default `backtest-club` already uses) — recency *with* all games, not a 5-game cutoff.

### 4. Pricing — `touchline/model/count_pricing.py`
Reuse `price_counts` unchanged (stat-agnostic). Per-stat default lines: corners ~9.5/10.5,
SoT ~7.5/8.5, shots ~24.5/25.5 (club totals run higher).

### 5. Backtest + CLI — `touchline/backtest/counts.py`, `touchline/cli.py`
- Extend `_realized_total` to handle `"shots"`. Reuse `backtest_counts`.
- New CLI `touchline backtest-club-counts --league E0 --seasons 2122,2223,2324,2425,2526
  --stat corners|sot|shots|all --line L`: load club counts, walk-forward backtest with the
  last season as the eval window, print the per-stat Brier vs base-rate table.

### 6. Tests
- `parse_csv_counts` extracts corners/SoT/shots/goals from a small CSV fixture; rows with
  missing stats skipped.
- `load_club_counts` with an injected fetcher.
- `_stat_counts`/`_realized_total` handle `"shots"`; a fit + backtest run on synthetic shots.
- CLI smoke (`backtest-club-counts` with monkeypatched loader).

## Validation expectation

Per Phase 1, **SoT/shots should out-discriminate corners**. The bar is beating the base rate
out-of-sample with rich data. If even 38 games/team + corners-and-shots features can't beat
base, corner/shot totals are a noise market and we drop them for good — that verdict is the
deliverable either way. If SoT/shots **do** beat base here, Phase 1c adds the joint
shots→corners model and we revisit a (better-powered) international path.

## Phase 1b Results (2026-06-30)

Built and tested (Tasks 1–3, full suite green). Live backtest:
`touchline backtest-club-counts --league E0 --seasons 2122,2223,2324,2425,2526 --stat all`
(1,900 EPL matches, 2025/26 evaluated = 380 games, 365-day half-life):

| stat | line | n | model Brier | base-rate Brier | vs base |
|---|---|---|---|---|---|
| corners | 9.5 | 380 | 0.253 | 0.246 | worse by 0.007 |
| sot | 7.5 | 380 | 0.249 | 0.240 | worse by 0.009 |
| shots | 24.5 | 380 | 0.252 | 0.250 | worse by 0.002 |

**Verdict: even with 38 games/team, 5 seasons of history, rich features and recency, the model
does NOT beat the base rate on any stat.** But more data *closed the gap dramatically* vs Phase 1
(WC corners 0.330 vs 0.226 → club 0.253 vs 0.246): the per-team signal is real (in-sample it
separates teams; 0.47 cross-tournament stability), but match-level variance dominates and the
model only reaches *parity* with the base rate out-of-sample. Parity ≠ edge once vig is paid.

**Decision: corner/shot/SoT totals are a noise market for betting — retire the line of work.**
Do NOT proceed to Phase 1c (joint shots→corners): all three independent stats sit at/under base,
so chasing the residual with more model complexity would be overfitting. The count engine
(`fit_count_ratings`/`price_counts`/`backtest_counts` + StatsBomb & football-data loaders) is
sound and stays available if a fundamentally different data angle ever emerges.

## Open choices (settled)
- **League/seasons:** ran EPL `E0`, 2021/22–2025/26 (1,900 games), eval on 2025/26. Result above
  is stable enough to conclude; re-pointing at other leagues would not change the verdict (parity
  is a structural property of the noise, not a league quirk).
