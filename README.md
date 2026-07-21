# Touchline

A deterministic statistical engine that prices **Kalshi World Cup markets** — estimating its own probability for every match, comparing it to the market, and flagging where the two disagree.

Built and run live through the 2026 FIFA World Cup (USA / Canada / Mexico). Every prediction below was committed to this repo **before kickoff** and graded afterwards against settled results.

It is an **analysis tool, not an auto-bettor**. The Kalshi client is read-only; there is no order-placement code anywhere in the project.

---

## Results

**51 locked predictions** graded against final results — 26 group-stage match-winner calls and 25 knockout to-advance calls.

| | Record |
|---|---|
| **Conviction picks** (model ≥60% in knockouts) | **16 / 17 — 94.1%** |
| Knockout favorite correct (all ties) | 21 / 25 — 84.0% |
| **Coin-flip band** (model 50–60%) | **5 / 8 — 62%** (avg. predicted 56%) |
| **Disagreements with the market** | **3 / 4 — 75%** |
| Group-stage top pick correct | 17 / 26 — 65.4% |
| Champion | **Spain, 53%** — correct |

Four times the model's favorite differed from the market's, and it was right three: **Spain over France** and **Argentina over England** — both semifinals — plus Belgium over the USA. Its one miss was Australia over Egypt.

In the final, the model gave **Spain 53%** to lift the trophy (market: 59%) and assigned that match its **highest draw probability of the tournament, 33%**. Spain won, and the final went to extra time.

### Calibration

A model that says "70%" should be right about 70% of the time. Every locked prediction, bucketed by its own stated confidence:

**Knockout — to advance** (n = 25)

| Confidence | n | Predicted | Actual |
|---|---|---|---|
| 50–60% | 8 | 56% | 62% |
| 60–70% | 11 | 65% | **91%** |
| 70–80% | 2 | 74% | 100% |
| 80%+ | 4 | 85% | 100% |

**Group stage — match winner** (n = 26)

| Confidence | n | Predicted | Actual |
|---|---|---|---|
| <40% | 2 | 37% | **0%** |
| 40–50% | 6 | 46% | 67% |
| 50–60% | 6 | 56% | 50% |
| 60%+ | 12 | 74% | 83% |

Read these with the sample sizes in view. The knockout buckets run **under-confident** — the 60–70% band predicted 65% and delivered 91%, which is the safe direction to be wrong in. The group-stage `<40%` bucket went 0-for-2 against a 37% forecast, the worst miss on the board, though two games is far too small to conclude anything from.

### The market still beats the model on raw accuracy

| | Model Brier | Market Brier | Baseline |
|---|---|---|---|
| Group stage (3-way) | 0.4731 | **0.4353** (devigged) | 0.6667 (uniform) |
| Knockout (binary) | 0.1552 | **0.1494** | 0.2500 (coin flip) |

On the same 26 group games, the market's top pick was right 73.1% of the time versus the model's 65.4%. **Touchline does not out-price a liquid market at the close, and this repo does not claim it does.** A separate experiment (below) tested blending the two and found the optimal weight on the model was zero.

What the tournament *did* demonstrate is narrower and more useful: the model is a **calibrated conviction filter**. When it commits at ≥60%, it hits — and its rare, genuine disagreements with the market were right three times out of four, including both semifinals.

---

## How it works

```
ingest ──→ fit-ratings ──→ price ──→ ranked report / knockout board
                              ↑
                    backtest & calibrate  (gates every change)
```

**Goal model.** Dixon-Coles bivariate Poisson. Each team gets attack and defense ratings fit by **time-decay-weighted maximum likelihood** (900-day half-life, chosen by grid search), ridged toward an **international Elo prior** with a minimum-games floor so thin-sample teams stay sane. A single scoreline-probability matrix prices every market — match winner, totals, both-teams-to-score, spreads, correct score.

**Context factors.** Deterministic adjustments for conditional host advantage (only USA/Canada/Mexico playing at home), travel distance, altitude and acclimatization (Mexico City at 2,240m), heat via WBGT from Open-Meteo (suppressed at roofed/air-conditioned stadiums), saturated rest-day effects, and a curated squad-injury overlay.

**Knockout mode.** Knockouts can't end level, so the engine collapses the 1X2 distribution into a probability of *advancing*, splitting the draw 50/50 for extra time and penalties. That split is a backtested result, not an assumption: across 70 World Cup knockout games from 2006–2022 (advancement inferred from the bracket, validated with zero mismatches on 54 decisive games), the favorite advanced from a 90-minute draw 10 times in 16 — too few to distinguish from a coin flip — and a 0.50 split scored the best Brier (0.221) of any weighting tried. A published study of shootouts from 2000–2025 independently finds stronger teams don't win them more often.

**Validation.** A walk-forward backtest replays completed matches using only data available before each kickoff, scoring with Brier and log-loss against explicit baselines.

---

## Experiment ledger

Eleven factor ideas were tested. **Two shipped. Nine were killed by their own backtests.**

| Experiment | Verdict | Evidence |
|---|---|---|
| Heat / WBGT wiring | **Adopted** | Factor was calibrated but never actually called in production — found by audit |
| Venue-aware knockout context | **Adopted** | Host boost + altitude from the real fixture venue (flipped Mexico–England at the Azteca from a false 69% pick to a no-bet) |
| Corners / shots / SoT modeling | Rejected | Built on StatsBomb + 1,900 club matches; best case was base-rate *parity* (0.253 vs 0.246). Per-game corner sd is 3.1 vs 3.0 for pure chance — a dice roll |
| Friendly-match down-weighting | Rejected | Monotonically worse across 983 internationals (0.4869 → 0.4889) — national teams play too few games to discard any |
| Squad market value prior | Rejected | Zero weight optimal across three World Cups (232 matches); duplicates Elo and adds noise |
| FIFA World Ranking prior | Rejected | Zero weight optimal (Brier 0.5758 vs 0.5785 at full weight) |
| Recent form / player ratings | Rejected | Tested the root hypothesis before building a scraper: form autocorrelation was **−0.09** over 336 team-games. Form mean-reverts |
| Joint factor optimization | Rejected | Leave-one-tournament-out grid picked the untouched baseline in all three folds |
| Model × market blend | Rejected | Optimal weight on the market was 1.0 across 91 games with full captured books — the market is the best price at the close |
| Third-place-game goal boost | Real, but priced | Third-place games do average 3.8 goals vs 2.6 baseline (model residual +2.4/game) — the market already prices it in full |
| Favorite-weighted shootout split | Rejected | Historical data can't reject 50/50 |

The rejections are the point. Each was implemented, tested walk-forward, and reverted when the evidence said so — including ideas that were intuitive, published in the literature, or personally appealing.

---

## Reproduce the results

Every figure above is regenerated from the committed prediction files:

```bash
python -m venv .venv && .venv/Scripts/pip install -r requirements.txt

python -m touchline.cli ingest          # historical + live matches into SQLite
python -m touchline.cli fetch-elo       # refresh the Elo prior
python -m touchline.cli fit-ratings     # fit Dixon-Coles ratings
python scripts/tournament_ledger.py     # regenerate every accuracy figure in this README
```

Day-to-day use:

```bash
python -m touchline.cli daily                    # full pipeline → ranked edge report
python -m touchline.cli knockouts                # live to-advance board vs the market
python -m touchline.cli knockouts --grade        # score settled ties on who advanced
python -m touchline.cli backtest --calibrate     # grid-search hyperparameters
```

Locked predictions live in [`docs/predictions/`](docs/predictions) — 13 timestamped files, committed before their matches kicked off.

---

## Architecture

```
touchline/
├── data/        openfootball + live feeds, Elo scraper, read-only Kalshi client,
│                venue table, Open-Meteo weather, StatsBomb & football-data loaders
├── model/       Dixon-Coles matrix, ratings, weighted MLE fit, factors, pricing,
│                knockout to-advance, count models, market-consensus blend
├── edge/        quotes, model lookup, edge/EV/confidence, context, ranking
├── backtest/    walk-forward harness, scoring, hyperparameter calibration
├── commands/    one module per CLI subcommand, registry-dispatched
└── pipeline.py  ingest / price / daily orchestration
```

Python 3.11, numpy/scipy, SQLite, httpx. **276 tests, all network-free.** No LLM or API key required at runtime. Design specs and phase-by-phase implementation plans are in [`docs/superpowers/`](docs/superpowers).

## Data sources

- [openfootball/worldcup](https://github.com/openfootball/worldcup) + [worldcup.json](https://github.com/openfootball/worldcup.json) — results and fixtures (CC0, no key)
- [martj42/international_results](https://github.com/martj42/international_results) — international match history
- eloratings.net (prior) · Open-Meteo (weather) · [StatsBomb open data](https://github.com/statsbomb/open-data) · football-data.co.uk — all free, no keys

## Scope and limits

No automated betting and no order path, by design. Factor coefficients are expert-set where no historical data exists to fit them (venue weather, host effects). Corner and player-prop markets are deliberately unmodeled — the engine for them was built, tested, and shelved because it never beat a base rate. The model's edge over a liquid market at the close is, on this evidence, zero; its demonstrated value is calibrated conviction and disagreement detection.
