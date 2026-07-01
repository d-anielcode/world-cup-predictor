# Corner/Shots/SoT Modeling — Phase 1b (Club leagues) Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extend the Phase 1 count engine to club-league data (football-data.co.uk) and test whether a per-team, recency-weighted corner/shots/SoT model beats the base rate where teams play ~38 games/season.

**Architecture:** Reuse the Phase 1 engine verbatim (`MatchCounts`, `fit_count_ratings`, `price_counts`, `backtest_counts`). Add: a `shots` stat, a football-data CSV → `MatchCounts` loader, and a `backtest-club-counts` CLI. Club runs use a 365-day half-life (recency across all games, not a 5-game window).

**Tech Stack:** Python 3.11, numpy, scipy, httpx, pytest, venv at `./.venv/Scripts/python.exe`. Spec: `docs/superpowers/specs/2026-06-30-corners-sot-phase1b-club-design.md`. Branch off `corners-sot-phase1`.

---

## File Structure

- Modify `touchline/data/statsbomb.py` — add `home_shots`/`away_shots` (defaulted) to `MatchCounts`.
- Modify `touchline/model/count_ratings.py` — `_stat_counts` handles `"shots"`.
- Modify `touchline/backtest/counts.py` — `_realized_total` handles `"shots"`.
- Modify `touchline/data/footballdata.py` — `parse_csv_counts` + `load_club_counts`.
- Modify `touchline/cli.py` — `backtest-club-counts` command.
- Create tests: `tests/test_shots_stat.py`, `tests/test_footballdata_counts.py`, `tests/test_cli_club_counts.py`.

All `pytest` via `./.venv/Scripts/python.exe -m pytest` (prefix `PYTHONIOENCODING=utf-8` if a Unicode console error appears).

---

## Task 1: `shots` stat support across the engine

**Files:**
- Modify: `touchline/data/statsbomb.py`, `touchline/model/count_ratings.py`, `touchline/backtest/counts.py`
- Test: `tests/test_shots_stat.py`

- [ ] **Step 1: Write the failing test** — create `tests/test_shots_stat.py`:

```python
from datetime import date

from touchline.data.statsbomb import MatchCounts
from touchline.model.count_ratings import fit_count_ratings
from touchline.backtest.counts import backtest_counts, CountBacktestResult


def test_matchcounts_shots_default_zero():
    mc = MatchCounts(date(2024, 8, 10), "A", "B", 5, 4, 3, 2, 1, 0, "E0")
    assert mc.home_shots == 0 and mc.away_shots == 0  # defaulted, back-compat


def test_matchcounts_shots_set():
    mc = MatchCounts(date(2024, 8, 10), "A", "B", 5, 4, 3, 2, 1, 0, "E0",
                     home_shots=15, away_shots=9)
    assert mc.home_shots == 15 and mc.away_shots == 9


def _synthetic():
    recs = []
    for i in range(20):
        d = date(2024, 8, 1 + (i % 27))
        recs.append(MatchCounts(d, "HighA", "HighB", 0, 0, 0, 0, 0, 0, "syn",
                                home_shots=16, away_shots=16))
        recs.append(MatchCounts(d, "LowA", "LowB", 0, 0, 0, 0, 0, 0, "syn",
                                home_shots=6, away_shots=6))
    return recs


def test_fit_and_backtest_shots_stat():
    r = fit_count_ratings(_synthetic(), stat="shots", half_life_days=365.0,
                          prior_weight=0.05, as_of=date(2024, 9, 1))
    lam_high, _ = r.expected_counts("HighA", "HighB", apply_home_adv=False)
    lam_low, _ = r.expected_counts("LowA", "LowB", apply_home_adv=False)
    assert lam_high > lam_low
    res = backtest_counts(_synthetic(), stat="shots", eval_start=date(2024, 8, 8),
                          half_life_days=365.0, prior_weight=0.05, total_lines=[24.5])
    assert isinstance(res, CountBacktestResult) and res.stat == "shots" and res.n > 0
```

- [ ] **Step 2: Run and verify it FAILS**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_shots_stat.py -v`
Expected: FAIL — `MatchCounts` has no `home_shots` (unexpected keyword argument).

- [ ] **Step 3: Add the shots field.** In `touchline/data/statsbomb.py`, find:

```python
    home_goals: int
    away_goals: int
    competition: str
```
Replace with:
```python
    home_goals: int
    away_goals: int
    competition: str
    home_shots: int = 0
    away_shots: int = 0
```

- [ ] **Step 4: Handle `shots` in the fitter.** In `touchline/model/count_ratings.py`, find:

```python
    if stat == "sot":
        return [(r.home_sot, r.away_sot) for r in records]
    raise ValueError(f"unknown stat: {stat!r}")
```
Replace with:
```python
    if stat == "sot":
        return [(r.home_sot, r.away_sot) for r in records]
    if stat == "shots":
        return [(r.home_shots, r.away_shots) for r in records]
    raise ValueError(f"unknown stat: {stat!r}")
```

- [ ] **Step 5: Handle `shots` in the backtest.** In `touchline/backtest/counts.py`, find:

```python
def _realized_total(r, stat: str) -> int:
    return (r.home_corners + r.away_corners) if stat == "corners" else (r.home_sot + r.away_sot)
```
Replace with:
```python
def _realized_total(r, stat: str) -> int:
    if stat == "corners":
        return r.home_corners + r.away_corners
    if stat == "shots":
        return r.home_shots + r.away_shots
    return r.home_sot + r.away_sot  # "sot"
```

- [ ] **Step 6: Run tests + full suite**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_shots_stat.py -v` (expect PASS)
Run: `PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m pytest -q -p no:warnings` (expect all green — the existing StatsBomb/count tests still pass because the new fields are defaulted)

- [ ] **Step 7: Commit**

```bash
git add touchline/data/statsbomb.py touchline/model/count_ratings.py touchline/backtest/counts.py tests/test_shots_stat.py
git commit -m "feat(counts): add shots as a modeled stat (defaulted MatchCounts fields)

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 2: football-data club counts loader

**Files:**
- Modify: `touchline/data/footballdata.py`
- Test: `tests/test_footballdata_counts.py`

- [ ] **Step 1: Write the failing test** — create `tests/test_footballdata_counts.py`:

```python
from datetime import date

from touchline.data import footballdata

CSV = (
    "Div,Date,HomeTeam,AwayTeam,FTHG,FTAG,HS,AS,HST,AST,HC,AC\n"
    "E0,10/08/2024,Arsenal,Chelsea,2,1,15,9,6,3,7,4\n"
    "E0,11/08/2024,Spurs,Everton,1,1,12,10,5,4,6,5\n"
    "E0,12/08/2024,Villa,Leeds,0,0,8,7,2,1,,3\n"   # missing HC -> skipped
)


def test_parse_csv_counts():
    recs = footballdata.parse_csv_counts(CSV, "E0 2425")
    assert len(recs) == 2  # third row skipped (missing HC)
    a = recs[0]
    assert a.match_date == date(2024, 8, 10)
    assert (a.home_team, a.away_team) == ("Arsenal", "Chelsea")
    assert (a.home_corners, a.away_corners) == (7, 4)
    assert (a.home_sot, a.away_sot) == (6, 3)
    assert (a.home_shots, a.away_shots) == (15, 9)
    assert (a.home_goals, a.away_goals) == (2, 1)
    assert a.competition == "E0 2425"


def test_load_club_counts_uses_client(tmp_path):
    class FakeResp:
        text = CSV
        def raise_for_status(self): pass
    class FakeClient:
        def get(self, url): return FakeResp()
        def close(self): pass
    recs = footballdata.load_club_counts("E0", ["2425"], cache_dir=tmp_path, client=FakeClient())
    assert len(recs) == 2
    assert recs[0].competition == "E0 2425"
```

- [ ] **Step 2: Run and verify it FAILS**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_footballdata_counts.py -v`
Expected: FAIL — `module 'touchline.data.footballdata' has no attribute 'parse_csv_counts'`.

- [ ] **Step 3: Implement.** In `touchline/data/footballdata.py`, add the import at the top import block (with the existing imports):

```python
import time
from touchline.data.statsbomb import MatchCounts
```

Then append at the END of the file:

```python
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
```

Note: `csv`, `io`, `datetime`, `Path`, `httpx`, and `BASE_URL` are already imported/defined in `footballdata.py`; only `time` and the `MatchCounts` import are new.

- [ ] **Step 4: Run and verify PASSES (2 tests)**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_footballdata_counts.py -v`

- [ ] **Step 5: Commit**

```bash
git add touchline/data/footballdata.py tests/test_footballdata_counts.py
git commit -m "feat(footballdata): club CSV -> MatchCounts (corners/shots/SoT) loader

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 3: `backtest-club-counts` CLI command

**Files:**
- Modify: `touchline/cli.py`
- Test: `tests/test_cli_club_counts.py`

- [ ] **Step 1: Write the failing test** — create `tests/test_cli_club_counts.py`:

```python
from datetime import date

from touchline import cli
from touchline.data.statsbomb import MatchCounts


def test_backtest_club_counts_command(monkeypatch, capsys):
    recs = []
    for i in range(30):
        d = date(2024, 8, 1 + (i % 27))
        recs.append(MatchCounts(d, "HighA", "HighB", 7, 6, 5, 4, 2, 1, "E0 2425",
                                home_shots=16, away_shots=15))
        recs.append(MatchCounts(d, "LowA", "LowB", 3, 2, 2, 1, 1, 0, "E0 2425",
                                home_shots=6, away_shots=5))
    # final "season" to eval on
    for i in range(10):
        d = date(2025, 8, 1 + i)
        recs.append(MatchCounts(d, "HighA", "HighB", 7, 6, 5, 4, 2, 1, "E0 2526",
                                home_shots=16, away_shots=15))
        recs.append(MatchCounts(d, "LowA", "LowB", 3, 2, 2, 1, 1, 0, "E0 2526",
                                home_shots=6, away_shots=5))
    monkeypatch.setattr(cli.footballdata, "load_club_counts", lambda *a, **k: recs)

    rc = cli.main(["backtest-club-counts", "--league", "E0",
                   "--seasons", "2425,2526", "--stat", "sot", "--line", "6.5"])
    assert rc == 0
    out = capsys.readouterr().out.lower()
    assert "sot" in out and "brier" in out
```

- [ ] **Step 2: Run and verify it FAILS**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_cli_club_counts.py -v`
Expected: FAIL — argparse rejects `backtest-club-counts`.

- [ ] **Step 3: Implement.** Read `touchline/cli.py`. `from touchline.data import footballdata`, `config`, `date`, and `backtest_counts` are already imported. Add the subparser immediately after the `backtest-counts` subparser block (the line `bc_p.add_argument("--line", ...)`), before `args = parser.parse_args(argv)`:

```python
    cc_p = sub.add_parser("backtest-club-counts",
                          help="Walk-forward corner/shot/SoT over-under backtest on a club league")
    cc_p.add_argument("--league", default="E0", help="football-data code (E0=EPL, ...)")
    cc_p.add_argument("--seasons", default="2122,2223,2324,2425,2526",
                      help="comma-separated football-data seasons; the LAST is the eval window")
    cc_p.add_argument("--stat", choices=["corners", "sot", "shots", "all"], default="all")
    cc_p.add_argument("--half-life-days", type=float, default=365.0)
    cc_p.add_argument("--prior-weight", type=float, default=0.05)
    cc_p.add_argument("--line", type=float, default=None,
                      help="Total over/under line (default per stat: corners 9.5, sot 7.5, shots 24.5)")
```

Add the handler immediately after the `backtest-counts` handler (find its final `return 0`, before the next `if args.command == ...`):

```python
    if args.command == "backtest-club-counts":
        seasons = [s.strip() for s in args.seasons.split(",") if s.strip()]
        records = footballdata.load_club_counts(args.league, seasons, config.CACHE_DIR)
        if not records:
            print("No club count records loaded.")
            return 1
        last_comp = f"{args.league} {seasons[-1]}"
        last_dates = [r.match_date for r in records if r.competition == last_comp]
        if not last_dates:
            print(f"No matches for the eval season {last_comp}.")
            return 1
        eval_start = min(last_dates)
        default_line = {"corners": 9.5, "sot": 7.5, "shots": 24.5}
        stats = ["corners", "sot", "shots"] if args.stat == "all" else [args.stat]
        print(f"Club count backtest: {args.league} {seasons} "
              f"({len(records)} matches, eval season {seasons[-1]} from {eval_start})")
        print(f"{'stat':8s} {'line':>5s} {'n':>4s} {'brier':>7s} {'base':>7s} {'cal_gap':>8s}")
        for stat in stats:
            line = args.line if args.line is not None else default_line[stat]
            res = backtest_counts(records, stat, eval_start=eval_start,
                                  half_life_days=args.half_life_days,
                                  prior_weight=args.prior_weight, total_lines=[line])
            print(f"{res.stat:8s} {line:5.1f} {res.n:4d} {res.total_brier:7.3f} "
                  f"{res.total_base_brier:7.3f} {res.total_calibration_gap:8.3f}")
        return 0
```

- [ ] **Step 4: Run the new test + full suite**

Run: `./.venv/Scripts/python.exe -m pytest tests/test_cli_club_counts.py -v` (expect PASS)
Run: `PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m pytest -q -p no:warnings` (expect all green)

- [ ] **Step 5: Commit**

```bash
git add touchline/cli.py tests/test_cli_club_counts.py
git commit -m "feat(cli): backtest-club-counts for club corner/shot/SoT over-under

Co-Authored-By: Claude Opus 4.8 <noreply@anthropic.com>"
```

---

## Task 4: Live club backtest (operational, no commit)

**Files:** none (operational verification)

- [ ] **Step 1: Run the real EPL backtest**

Run:
```bash
PYTHONIOENCODING=utf-8 ./.venv/Scripts/python.exe -m touchline.cli backtest-club-counts \
  --league E0 --seasons 2122,2223,2324,2425,2526 --stat all
```
This downloads/【caches】the five EPL season CSVs and prints a per-stat Brier-vs-base table for corners, SoT, and shots (2025/26 evaluated, earlier seasons as history).

- [ ] **Step 2: Record the finding**

For each stat, note whether `brier < base` (model beats the base rate). Expectation per Phase 1: SoT/shots should out-discriminate corners. Add a "Phase 1b Results" section to the spec with the table and the verdict (does a per-team model beat the base rate with 38 games/team?). If yes for SoT/shots → Phase 1c (joint shots→corners model). If no anywhere → corner/shot totals are a noise market; retire the line of work.

---

## Self-Review

**Spec coverage:**
- Extend engine to club data → Tasks 2 (loader) + 3 (CLI). ✅
- Per-team recency-weighted corners/SoT/**shots** → Task 1 (shots stat) + 365-day half-life default in Task 3. ✅
- Walk-forward backtest vs base rate → reuses `backtest_counts`; Task 4 runs it live. ✅
- Answer "beats base rate with rich data?" → Task 4 records the verdict. ✅
- Tests for parser/loader/shots-stat/CLI → Tasks 1–3. ✅
- Non-goals respected: no joint shots→corners model, no market/Kalshi, no 5-game window. ✅

**Placeholder scan:** no TBD/TODO; every code step is complete.

**Type consistency:** `MatchCounts(..., home_shots=0, away_shots=0)` defaults keep every existing positional construction (Phase 1 tests pass 10 positional args) valid — Task 1 Step 6 re-runs the full suite to confirm. `_stat_counts`/`_realized_total` both gain a `"shots"` branch with matching field names. `load_club_counts(league, seasons, cache_dir, client=None)` and `parse_csv_counts(text, competition)` are used identically in Tasks 2–3. CLI uses `cli.footballdata.load_club_counts` matching the existing `from touchline.data import footballdata` import.
