# CLI Commands Refactor + Graph-Survey Improvements — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Split the 517-line `cli.py` monolith (11 inline subcommands) into a `touchline/commands/` package with registry dispatch, surface silent quote-join failures (unknown team names), and retire the superseded group-stage grading script.

**Architecture:** Orchestration helpers (`run_ingest`, `run_price`, `run_daily`, `_gather_historical`) move to `touchline/pipeline.py`; `cli.py` re-exports them (tests import from `touchline.cli`). Each subcommand becomes `touchline/commands/<name>.py` exposing `register(sub)` + `run(args)`; `cli.main()` iterates the registry and dispatches `args.func(args)`. No behavior change except one new `UserWarning` for unmatched quote teams.

**Tech Stack:** Python 3.11, argparse, pytest. Repo: `C:\Users\dcho0\Documents\touchline`, branch `refactor/cli-commands` (off master). Run tests with `./.venv/Scripts/python.exe -m pytest` (prefix `PYTHONIOENCODING=utf-8` on Unicode console errors).

**Context facts (verified):**
- Tests touch cli ONLY via `from touchline.cli import run_daily` (test_daily.py), `run_ingest` (test_ingest.py), `run_price` (test_price_cli.py). No test calls `cli.main()` or patches cli module attributes.
- The 11 commands: ingest, fetch-elo, fit-ratings, price, kalshi-discover, daily, capture-prices, backtest-market, backtest-club, backtest, knockouts.
- `canonical_team` (touchline/data/teams.py) returns unknown names trimmed — silent join misses happen downstream in `run_price` when a quote's team names match no fixture.
- `scripts/grade_predictions.py` grades the OLD locked-file schema (group-stage `buys` lists, 1X2); knockout grading now lives in `touchline knockouts --grade`. The tournament is in knockouts; the script is schema-stale and recoverable from git history.

---

## File Structure

- Create `touchline/pipeline.py` — `run_ingest`, `_gather_historical`, `run_price`, `run_daily` (moved verbatim from cli.py) + the new unmatched-team warning in `run_price`.
- Create `touchline/commands/__init__.py` — `ALL_COMMANDS` registry + `register_all(sub)`.
- Create `touchline/commands/{ingest,fetch_elo,fit_ratings,price,kalshi_discover,daily,capture_prices,backtest_market,backtest_club,backtest,knockouts}.py` — one module per subcommand.
- Rewrite `touchline/cli.py` — thin: re-exports pipeline helpers, `main()` builds parser + dispatches.
- Delete `scripts/grade_predictions.py`.
- Tests: `tests/test_cli_registry.py` (new), `tests/test_unknown_team_warning.py` (new); existing suite is the regression guard.

---

## Task 1: Extract pipeline helpers to `touchline/pipeline.py`

**Files:**
- Create: `touchline/pipeline.py`
- Modify: `touchline/cli.py`
- Test: existing `tests/test_daily.py`, `tests/test_ingest.py`, `tests/test_price_cli.py`

- [ ] **Step 1: Create `touchline/pipeline.py`.** Move — verbatim, cut-and-paste — these four functions from `touchline/cli.py`: `run_ingest`, `_gather_historical`, `run_price`, `run_daily`, plus the module-level `_YEAR_RE` regex they use. Carry over exactly the imports those functions need (from cli.py's import block): `re`, `Counter` is NOT needed (it's used by command handlers, check), `config`, `openfootball`, `build_context`, `compute_edge`, `model_prob`, `fixture_lines`, `fixture_score_lines`, `MarketQuoteRow`, `rank_picks`, `RankedPick`, `size_stakes`, `price_fixture`, `Ratings`, `Match`, `dedupe_matches`, `load_overlay` is NOT needed (handler-level; check), `fixture_multipliers`, `render_markdown`, `render_json`, `Database`. Verify each import against the four function bodies — include exactly what they reference, nothing more. Module docstring: `"""Pipeline orchestration: ingest, price, daily-report. Import-light on purpose — command modules and tests both use these."""`

- [ ] **Step 2: Rewrite cli.py's use.** In `touchline/cli.py`, delete the four function bodies and `_YEAR_RE`, and add near the top:

```python
# Re-exported for back-compat: tests and external callers import these from
# touchline.cli; the implementations live in touchline.pipeline.
from touchline.pipeline import run_ingest, _gather_historical, run_price, run_daily
```

Remove any imports from cli.py that are now unused (only the pipeline functions used them). Keep every import that command handlers inside `main()` still reference.

- [ ] **Step 3: Run the full suite**

Run: `PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m pytest -q -p no:warnings`
Expected: all green (tests import `run_*` from `touchline.cli`, which re-exports).

- [ ] **Step 4: Commit**

```bash
git add touchline/pipeline.py touchline/cli.py
git commit -m "refactor: move pipeline orchestration out of cli.py (re-exported)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 2: `touchline/commands/` package + registry dispatch

**Files:**
- Create: `touchline/commands/__init__.py` and 11 command modules
- Modify: `touchline/cli.py`
- Test: `tests/test_cli_registry.py` (new) + full suite

- [ ] **Step 1: Write the failing test** — create `tests/test_cli_registry.py`:

```python
import argparse

from touchline.commands import ALL_COMMANDS, register_all

EXPECTED = {
    "ingest", "fetch-elo", "fit-ratings", "price", "kalshi-discover", "daily",
    "capture-prices", "backtest-market", "backtest-club", "backtest", "knockouts",
}


def test_registry_covers_all_commands():
    parser = argparse.ArgumentParser(prog="touchline")
    sub = parser.add_subparsers(dest="command", required=True)
    register_all(sub)
    assert set(sub.choices.keys()) == EXPECTED


def test_every_command_module_has_register_and_run():
    for mod in ALL_COMMANDS:
        assert callable(getattr(mod, "register"))
        assert callable(getattr(mod, "run"))


def test_registered_parsers_bind_run_as_func():
    parser = argparse.ArgumentParser(prog="touchline")
    sub = parser.add_subparsers(dest="command", required=True)
    register_all(sub)
    args = parser.parse_args(["fit-ratings"])
    assert callable(args.func)
```

- [ ] **Step 2: Run it, confirm FAILS** (`ModuleNotFoundError: touchline.commands`):

Run: `./.venv/Scripts/python.exe -m pytest tests/test_cli_registry.py -v`

- [ ] **Step 3: Create the command modules.** The recipe, per command — using `fit-ratings` as the fully-worked example (`touchline/commands/fit_ratings.py`):

```python
from __future__ import annotations

from datetime import date

from touchline import config
from touchline.data.elo import EloTable, load_elo
from touchline.model.fit import fit_ratings
from touchline.storage.db import Database


def register(sub) -> None:
    p = sub.add_parser("fit-ratings", help="Fit Dixon-Coles ratings from stored matches")
    # Defaults calibrated via `backtest --calibrate` on 2018+ WC matches
    # (best log-loss at half_life=900, prior_weight=0.05; longer memory wins for
    # stable national teams). Re-run calibration as the dataset grows.
    p.add_argument("--half-life-days", type=float, default=900.0)
    p.add_argument("--prior-weight", type=float, default=0.05)
    p.set_defaults(func=run)


def run(args) -> int:
    db = Database(config.DB_PATH)
    db.init_schema()
    matches = db.all_matches()
    if not matches:
        print("No matches in the database. Run `touchline ingest` first.")
        return 1
    elo_path = config.CACHE_DIR / "elo.csv"
    elo = load_elo(elo_path) if elo_path.is_file() else EloTable()
    ratings = fit_ratings(
        matches, elo,
        half_life_days=args.half_life_days,
        prior_weight=args.prior_weight,
        as_of=date.today(),
    )
    db.save_ratings(ratings)
    print(f"Fit ratings for {len(ratings.attack)} teams "
          f"(home_adv={ratings.home_adv:.3f}, rho={ratings.rho:.3f}).")
    return 0
```

Apply the same recipe to the other 10 commands. For each `if args.command == "X":` block in `cli.py`'s `main()`:
1. Module name = command name with `-` → `_` (`fetch-elo` → `fetch_elo.py`).
2. `register(sub)` gets the command's `sub.add_parser(...)` + `add_argument(...)` lines, moved verbatim (comments included), ending with `p.set_defaults(func=run)`.
3. `run(args) -> int` gets the handler body, moved verbatim, with `return`s preserved (a handler with no explicit failure path ends `return 0`, as in cli.py today).
4. Imports: copy from cli.py exactly the names the moved body references (e.g. `daily.py` needs `run_daily`, `run_ingest`, `_gather_historical` — import them `from touchline.pipeline import ...`; `knockouts.py` needs `kalshi_quotes`, `price_fixture`, `FactorContext`, `advance_probs`, `Database`, `config`). Import modules as modules (`from touchline.data import kalshi_quotes`) matching cli.py's current style so behavior is identical.
5. Do NOT edit any handler logic. This is a move, not a rewrite.

Then `touchline/commands/__init__.py`:

```python
"""Subcommand registry. Adding a command = adding a module here + one list entry —
no edits to cli.py, no collisions between features."""
from touchline.commands import (
    ingest, fetch_elo, fit_ratings, price, kalshi_discover, daily,
    capture_prices, backtest_market, backtest_club, backtest, knockouts,
)

ALL_COMMANDS = [
    ingest, fetch_elo, fit_ratings, price, kalshi_discover, daily,
    capture_prices, backtest_market, backtest_club, backtest, knockouts,
]


def register_all(sub) -> None:
    for mod in ALL_COMMANDS:
        mod.register(sub)
```

- [ ] **Step 4: Rewrite `touchline/cli.py`** to the thin façade:

```python
from __future__ import annotations

import argparse

# Re-exported for back-compat: tests and external callers import these from
# touchline.cli; the implementations live in touchline.pipeline.
from touchline.pipeline import run_ingest, _gather_historical, run_price, run_daily
from touchline.commands import register_all


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="touchline")
    sub = parser.add_subparsers(dest="command", required=True)
    register_all(sub)
    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
```

(`return 1` fallback is gone: argparse `required=True` guarantees a command, and every parser binds `func`.)

- [ ] **Step 5: Run the registry test, then the FULL suite, then a live smoke**

```
./.venv/Scripts/python.exe -m pytest tests/test_cli_registry.py -v
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m pytest -q -p no:warnings
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m touchline.cli backtest --eval-start 2026-06-01
```
All green; the smoke command must print the same backtest table format as before the refactor.

- [ ] **Step 6: Commit**

```bash
git add touchline/commands/ touchline/cli.py tests/test_cli_registry.py
git commit -m "refactor: split cli.py into touchline/commands/ registry (11 modules)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 3: Warn on quotes whose teams match nothing in match history

**Files:**
- Modify: `touchline/pipeline.py` (`run_price`)
- Test: `tests/test_unknown_team_warning.py` (new)

- [ ] **Step 1: Write the failing test** — create `tests/test_unknown_team_warning.py`:

```python
import warnings
from datetime import date

import pytest

from touchline.pipeline import run_price
from touchline.edge.quotes import MarketQuoteRow
from touchline.models import Match
from touchline.model.ratings import Ratings


def _history():
    return [Match(match_date=date(2026, 6, 1), home_team="Brazil", away_team="France",
                  home_goals=1, away_goals=0, competition="World Cup 2026",
                  stage=None, venue="X", played=True, source="t")]


def _ratings():
    return Ratings(attack={"Brazil": 0.2, "France": 0.1},
                   defense={"Brazil": 0.1, "France": 0.1},
                   home_adv=0.2, rho=-0.05, intercept=0.1)


def test_quote_with_unknown_team_warns():
    # "Congo DR" appears in no history match -> canonicalization gap; must warn.
    quotes = [MarketQuoteRow("Congo DR", "Brazil", "1x2", "home", None, 0.4, "T1")]
    with pytest.warns(UserWarning, match="Congo DR"):
        run_price(_ratings(), {}, quotes, fixtures=[], history=_history(),
                  team_games={}, as_of="2026-07-01")


def test_known_teams_do_not_warn():
    quotes = [MarketQuoteRow("Brazil", "France", "1x2", "home", None, 0.5, "T2")]
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # any warning fails the test
        run_price(_ratings(), {}, quotes, fixtures=[], history=_history(),
                  team_games={}, as_of="2026-07-01")
```

(If `Match`'s constructor signature differs, open `touchline/models.py` and match it exactly — keyword arguments as in other tests, e.g. tests/test_dedupe.py.)

- [ ] **Step 2: Run it, confirm FAILS** (no warning raised):

Run: `./.venv/Scripts/python.exe -m pytest tests/test_unknown_team_warning.py -v`

- [ ] **Step 3: Implement in `touchline/pipeline.py`.** Add `import warnings` to the imports. In `run_price`, immediately after the signature's docstring (before the fixtures loop), add:

```python
    # Surface canonicalization gaps: a quote naming a team that appears nowhere in
    # our match history will silently join to no fixture (e.g. a new Kalshi alias
    # missing from teams._ALIASES). Warn so the miss is visible instead of eaten.
    known = {t for m in history for t in (m.home_team, m.away_team)}
    unknown = {t for q in quotes for t in (q.home, q.away)} - known
    if unknown:
        warnings.warn(f"quotes reference teams not in match history "
                      f"(possible alias gap in data/teams.py): {sorted(unknown)}",
                      UserWarning, stacklevel=2)
```

- [ ] **Step 4: Run the new test + full suite**

```
./.venv/Scripts/python.exe -m pytest tests/test_unknown_team_warning.py -v
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m pytest -q -p no:warnings
```
If an existing test now trips the warning with real-ish quote fixtures, that test is using synthetic team names absent from its history — extend that test's history or add the team, do NOT weaken the warning.

- [ ] **Step 5: Commit**

```bash
git add touchline/pipeline.py tests/test_unknown_team_warning.py
git commit -m "feat(pipeline): warn when quotes name teams absent from match history

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 4: Retire `scripts/grade_predictions.py`

**Files:**
- Delete: `scripts/grade_predictions.py`

- [ ] **Step 1: Verify nothing references it**

Run: `grep -rn "grade_predictions" --include="*.py" --include="*.md" . | grep -v scripts/grade_predictions.py | grep -v graphify-out | grep -v docs/superpowers`
Expected: no hits (docs/superpowers plan files may mention it historically — those don't count as references).

- [ ] **Step 2: Delete and commit**

```bash
git rm scripts/grade_predictions.py
git commit -m "chore: retire grade_predictions script (superseded by knockouts --grade)

Group-stage locked-file grading used the old buys schema; knockout slates are
graded on advancement via 'touchline knockouts --grade'. Recoverable from git.

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

- [ ] **Step 3: Full suite one last time**

Run: `PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m pytest -q -p no:warnings`
Expected: all green.

---

## Self-Review

**Coverage vs approved improvements:** cli.py split → Tasks 1–2. Unknown-team surfacing → Task 3 (at the join, not inside `canonical_team`, to avoid warning on every normal name). Grading-script consolidation → Task 4. `_decay_weight` dedup dropped — its duplicate exists only on the retired corners branches, not master.

**Placeholder scan:** none. Task 2 uses a move-recipe with one fully-worked module rather than reproducing 400 lines of handler code — the recipe is deterministic (verbatim moves, explicit import rule, no logic edits).

**Type consistency:** `register(sub)`/`run(args) -> int` uniform across modules; `ALL_COMMANDS`/`register_all` match the test; `cli.main` relies on `set_defaults(func=run)` which every `register` sets; pipeline re-export names match the three test imports (`run_daily`, `run_ingest`, `run_price`).

**Behavior guard:** existing suite + a live `backtest` smoke in Task 2 Step 5; the only intended behavior change is the Task 3 warning.
