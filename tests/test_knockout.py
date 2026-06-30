from types import SimpleNamespace

import pytest

from touchline.model.knockout import to_advance, advance_probs, AdvanceProbs, ADVANCE_SPLIT


def test_even_split_halves_the_draw():
    a = to_advance(0.50, 0.20, 0.30, split=0.5)
    assert a.home == pytest.approx(0.60)   # 0.50 + 0.5*0.20
    assert a.away == pytest.approx(0.40)   # 0.30 + 0.5*0.20


def test_default_split_is_a_coin_flip():
    assert ADVANCE_SPLIT == 0.5
    default = to_advance(0.40, 0.30, 0.30)
    explicit = to_advance(0.40, 0.30, 0.30, split=0.5)
    assert default == explicit


def test_advance_probs_sum_to_input_total():
    # A valid 1X2 distribution must stay a valid distribution after collapsing.
    a = to_advance(0.44, 0.27, 0.29)
    assert a.home + a.away == pytest.approx(1.0)


def test_split_weights_the_favorite():
    # A larger home share moves draw mass toward the home side.
    even = to_advance(0.50, 0.40, 0.10, split=0.5)
    favored = to_advance(0.50, 0.40, 0.10, split=0.7)
    assert favored.home > even.home
    assert favored.away < even.away
    assert favored.home + favored.away == pytest.approx(1.0)


def test_no_draw_mass_is_a_passthrough():
    a = to_advance(0.70, 0.0, 0.30)
    assert a == AdvanceProbs(home=0.70, away=0.30)


def test_advance_probs_reads_home_draw_away():
    # advance_probs is duck-typed on a probs object exposing .home/.draw/.away
    # (e.g. the model's MarketProbs); it ignores the other market fields.
    p = SimpleNamespace(home=0.55, draw=0.25, away=0.20)
    a = advance_probs(p)
    assert a.home == pytest.approx(0.675)
    assert a.away == pytest.approx(0.325)
