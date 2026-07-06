import json

import numpy as np

from touchline.data.espn_live import LiveMatch
from touchline.edge.quotes import MarketQuoteRow
from touchline.model.inplay import DecayModel, HazardCurve, MAX_MINUTE
from touchline.commands.inplay import poll_once, grade_flags


def _model():
    cum = np.linspace(0.0, 1.0, MAX_MINUTE + 2)
    return DecayModel(curve=HazardCurve(cum_share=cum),
                      margin_mult={0: 1.0, 1: 1.0, 2: 1.0}, mean_total=2.6)


def test_poll_once_logs_snapshots_and_returns_flags(tmp_path):
    log = tmp_path / "log.jsonl"
    lm = LiveMatch("Mexico", "England", 1, 0, 70, 2, False)
    quotes = [MarketQuoteRow("Mexico", "England", "1x2", "home", None, 0.40,
                             ticker="T-HOME", bid=0.38, ask=0.42)]
    lambdas = {("Mexico", "England"): (1.3, 1.1)}
    flags = poll_once(_model(), [lm], quotes, lambdas, threshold=0.10,
                      log_path=log, clear={("Mexico", "England"): True})
    assert len(flags) == 1 and flags[0].direction == "buy_yes"
    lines = [json.loads(x) for x in log.read_text().splitlines()]
    assert len(lines) == 1
    assert lines[0]["snapshot"]["home"] == "Mexico"
    assert lines[0]["flags"][0]["ticker"] == "T-HOME"
    assert lines[0]["flags"][0]["suppressed"] is False


def test_poll_once_marks_suppressed_flags(tmp_path):
    log = tmp_path / "log.jsonl"
    lm = LiveMatch("Mexico", "England", 1, 0, 70, 2, False)
    quotes = [MarketQuoteRow("Mexico", "England", "1x2", "home", None, 0.40,
                             ticker="T-HOME", bid=0.38, ask=0.42)]
    lambdas = {("Mexico", "England"): (1.3, 1.1)}
    flags = poll_once(_model(), [lm], quotes, lambdas, threshold=0.10,
                      log_path=log, clear={("Mexico", "England"): False})
    assert flags == []   # suppressed flags are not returned as actionable
    line = json.loads(log.read_text().splitlines()[0])
    assert line["flags"][0]["suppressed"] is True


def test_poll_once_skips_extra_time_matches(tmp_path):
    log = tmp_path / "log.jsonl"
    lm = LiveMatch("Spain", "Argentina", 1, 1, 97, 3, True)
    flags = poll_once(_model(), [lm], [], {("Spain", "Argentina"): (1.2, 1.2)},
                      threshold=0.10, log_path=log,
                      clear={("Spain", "Argentina"): True})
    assert flags == []
    assert log.exists() is False   # nothing evaluable -> nothing logged


def test_grade_flags_prices_at_executable_side():
    log_lines = [
        {"ts": 1000, "snapshot": {"home": "A", "away": "B"}, "flags": [
            {"ticker": "T1", "market_type": "1x2", "side": "home",
             "direction": "buy_yes", "ask": 0.42, "bid": 0.38, "mid": 0.40,
             "model": 0.55, "suppressed": False},
        ]},
        {"ts": 1030, "snapshot": {"home": "A", "away": "B"}, "flags": [
            # later duplicate of the same ticker+direction: ignored (first flag wins)
            {"ticker": "T1", "market_type": "1x2", "side": "home",
             "direction": "buy_yes", "ask": 0.60, "bid": 0.55, "mid": 0.58,
             "model": 0.70, "suppressed": False},
            {"ticker": "T2", "market_type": "1x2", "side": "draw",
             "direction": "buy_no", "ask": 0.47, "bid": 0.43, "mid": 0.45,
             "model": 0.20, "suppressed": False},
            # suppressed flags never grade
            {"ticker": "T3", "market_type": "btts", "side": "yes",
             "direction": "buy_yes", "ask": 0.50, "bid": 0.45, "mid": 0.475,
             "model": 0.70, "suppressed": True},
        ]},
    ]
    results = {"T1": "yes", "T2": "no"}
    graded = grade_flags(log_lines, results)
    by_ticker = {g["ticker"]: g for g in graded}
    assert by_ticker["T1"]["pnl"] == round(1.0 - 0.42, 4)   # first ask, not 0.60
    assert by_ticker["T2"]["pnl"] == round(1.0 - (1.0 - 0.43), 4)
    assert "T3" not in by_ticker
