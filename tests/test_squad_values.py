import math

from touchline.data.elo import EloTable, _norm
from touchline.data.squad_values import load_squad_values, blend_prior


def test_load_canonicalizes_team_names(tmp_path):
    p = tmp_path / "sv.csv"
    p.write_text("team,value_meur\nUnited States,277.4\nKorea Republic,164.48\n",
                 encoding="utf-8")
    v = load_squad_values(p)
    assert v == {"USA": 277.4, "South Korea": 164.48}


def _elo():
    return EloTable({_norm(t): e for t, e in
                     {"France": 2000, "Brazil": 1980, "Mexico": 1750,
                      "Panama": 1500, "Iceland": 1600}.items()})


VALUES = {"France": 1037.0, "Brazil": 948.0, "Mexico": 101.0, "Panama": 9.7}


def test_beta_zero_is_identity():
    out = blend_prior(_elo(), VALUES, beta=0.0)
    assert out.by_norm == _elo().by_norm


def test_missing_team_keeps_elo():
    out = blend_prior(_elo(), VALUES, beta=1.0)
    assert out.get("Iceland") == 1600  # no value -> untouched


def test_beta_one_orders_by_value_and_matches_variance():
    out = blend_prior(_elo(), VALUES, beta=1.0)
    # ordering follows squad value
    assert out.get("France") > out.get("Brazil") > out.get("Mexico") > out.get("Panama")
    # variance-matched: blended spread comparable to the Elo spread of the same teams
    import statistics
    teams = list(VALUES)
    sd_elo = statistics.pstdev([_elo().get(t) for t in teams])
    sd_out = statistics.pstdev([out.get(t) for t in teams])
    assert abs(sd_out - sd_elo) < 1e-9


def test_beta_half_is_between():
    e, full = _elo(), blend_prior(_elo(), VALUES, beta=1.0)
    half = blend_prior(_elo(), VALUES, beta=0.5)
    for t in VALUES:
        lo, hi = sorted((e.get(t), full.get(t)))
        assert lo <= half.get(t) <= hi
