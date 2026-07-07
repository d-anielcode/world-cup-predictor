import math

import pytest

from touchline.model.consensus import blend_probs


def test_w_zero_is_model():
    out = blend_probs({"home": 0.5, "draw": 0.3, "away": 0.2},
                      {"home": 0.7, "draw": 0.2, "away": 0.1}, w=0.0)
    assert out == pytest.approx({"home": 0.5, "draw": 0.3, "away": 0.2})


def test_w_one_is_market_normalized():
    # Market prices carry vig / rounding: they need not sum to 1. w=1 must return
    # the market renormalized, not raw.
    out = blend_probs({"home": 0.5, "draw": 0.3, "away": 0.2},
                      {"home": 0.72, "draw": 0.22, "away": 0.12}, w=1.0)
    s = 0.72 + 0.22 + 0.12
    assert out["home"] == pytest.approx(0.72 / s)
    assert sum(out.values()) == pytest.approx(1.0)


def test_interior_w_is_between_and_normalized():
    m = {"home": 0.5, "draw": 0.3, "away": 0.2}
    k = {"home": 0.7, "draw": 0.2, "away": 0.1}
    out = blend_probs(m, k, w=0.5)
    assert sum(out.values()) == pytest.approx(1.0)
    assert m["home"] < out["home"] < 0.7 / (0.7 + 0.2 + 0.1) + 1e-9
    assert 0.1 / 1.0 - 1e-9 < out["away"] < m["away"]


def test_log_linear_pooling_formula():
    # p_i proportional to model_i^(1-w) * market_i^w (geometric pooling).
    m = {"a": 0.6, "b": 0.4}
    k = {"a": 0.3, "b": 0.7}
    w = 0.25
    raw = {s: m[s] ** (1 - w) * k[s] ** w for s in m}
    z = sum(raw.values())
    out = blend_probs(m, k, w=w)
    for s in m:
        assert out[s] == pytest.approx(raw[s] / z)


def test_missing_or_zero_market_falls_back_to_model():
    m = {"home": 0.5, "draw": 0.3, "away": 0.2}
    assert blend_probs(m, None, w=0.8) == pytest.approx(m)
    assert blend_probs(m, {"home": 0.0, "draw": 0.0, "away": 0.0}, w=0.8) == pytest.approx(m)
    # a single zero side (illiquid leg) also falls back rather than zeroing it out
    assert blend_probs(m, {"home": 0.9, "draw": 0.1, "away": 0.0}, w=0.8) == pytest.approx(m)
