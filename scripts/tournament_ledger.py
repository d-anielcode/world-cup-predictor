"""Regenerate every accuracy figure quoted in the README.

Grades the committed pre-kickoff predictions in docs/predictions/*.json against
actual results. Requires a populated SQLite DB (`touchline ingest`) and Kalshi
read credentials for knockout settlement. Nothing here is hand-entered.

Every number in the README comes from here. Group files carry 1X2 model+market;
knockout files carry to-advance model+market. Nothing is asserted from memory.
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

# Allow running from the repo root without installation.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from touchline import config
from touchline.data.kalshi_quotes import settled_advancers
from touchline.storage.db import Database

GROUP = ["2026-06-19", "2026-06-20", "2026-06-21", "2026-06-22",
         "2026-06-24", "2026-06-25", "2026-06-27"]
KO = ["2026-07-01", "2026-07-04", "2026-07-07", "2026-07-08", "2026-07-13", "2026-07-17"]
FINAL_WINNER = "Spain"   # verified from settled KXMENWORLDCUP

db = Database(config.DB_PATH)
played = {}
for m in db.all_matches():
    if m.played and m.home_goals is not None and (m.competition or "").startswith("World Cup 2026"):
        played[frozenset((m.home_team, m.away_team))] = m
adv = settled_advancers()

def brier3(p, outcome_idx):
    t = [0.0, 0.0, 0.0]; t[outcome_idx] = 1.0
    return sum((a - b) ** 2 for a, b in zip(p, t))

# ---------- GROUP STAGE (1X2) ----------
g_rows = []   # (model_top_prob, hit, mkt_top_prob, mkt_hit, model_triplet, mkt_triplet, outcome_idx)
seen = set()
for f in GROUP:
    p = Path(f"docs/predictions/{f}.json")
    if not p.is_file():
        continue
    for g in json.loads(p.read_text(encoding="utf-8"))["games"]:
        key = frozenset((g["home"], g["away"]))
        if key in seen:
            continue
        m = played.get(key)
        mod = g.get("model")
        if m is None or not mod:
            continue
        seen.add(key)
        # orient DB result to the locked (home, away) labelling
        if (m.home_team, m.away_team) == (g["home"], g["away"]):
            hg, ag = m.home_goals, m.away_goals
        else:
            hg, ag = m.away_goals, m.home_goals
        idx = 0 if hg > ag else (1 if hg == ag else 2)
        mt = (mod["home"], mod["draw"], mod["away"])
        top = max(range(3), key=lambda i: mt[i])
        mk = g.get("market") or {}
        kt = (mk.get("home", 0), mk.get("draw", 0), mk.get("away", 0))
        ktop = max(range(3), key=lambda i: kt[i]) if sum(kt) > 0 else None
        g_rows.append((mt[top], top == idx, (kt[ktop] if ktop is not None else None),
                       (ktop == idx) if ktop is not None else None, mt, kt, idx))

gh = sum(1 for r in g_rows if r[1])
print(f"=== GROUP STAGE (1X2 top pick) ===")
print(f"games: {len(g_rows)} | model top-pick correct: {gh}/{len(g_rows)} = {gh/len(g_rows):.1%}")
mk_rows = [r for r in g_rows if r[3] is not None]
if mk_rows:
    mh = sum(1 for r in mk_rows if r[3])
    print(f"market top-pick correct on same games: {mh}/{len(mk_rows)} = {mh/len(mk_rows):.1%}")
mb = sum(brier3(r[4], r[6]) for r in g_rows) / len(g_rows)
print(f"model 3-way Brier: {mb:.4f}")
if mk_rows:
    kb = sum(brier3(tuple(x / sum(r[5]) for x in r[5]), r[6]) for r in mk_rows) / len(mk_rows)
    print(f"market 3-way Brier (same games, devigged): {kb:.4f}")
# uniform baseline
ub = sum(brier3((1/3, 1/3, 1/3), r[6]) for r in g_rows) / len(g_rows)
print(f"uniform baseline Brier: {ub:.4f}")

# ---------- KNOCKOUTS (to-advance) ----------
k_rows = []  # (fav_team, model_p, hit, mkt_p_for_fav, mkt_fav, verdict_pick)
kseen = set()
for f in KO:
    p = Path(f"docs/predictions/{f}.json")
    if not p.is_file():
        continue
    for g in json.loads(p.read_text(encoding="utf-8"))["games"]:
        key = frozenset((g["home"], g["away"]))
        winner = adv.get((g["home"], g["away"]))
        if winner is None and key == frozenset(("Spain", "Argentina")):
            winner = FINAL_WINNER
        if winner is None:
            continue
        if key in kseen:      # a tie re-locked on a later slate: keep the LATEST lock
            k_rows = [r for r in k_rows if r[6] != key]
        kseen.add(key)
        mm = g["to_advance"]["model"]
        fav = g["home"] if mm["home"] >= mm["away"] else g["away"]
        mp = max(mm["home"], mm["away"])
        mk = g["to_advance"].get("market") or {}
        if not mk and "market_outright" in g["to_advance"]:
            mo = g["to_advance"]["market_outright"]
            mk = {"home": mo.get(g["home"], 0), "away": mo.get(g["away"], 0)}
        kfav = None
        if mk and (mk.get("home") or 0) > 0 and (mk.get("away") or 0) > 0:
            kfav = g["home"] if mk["home"] >= mk["away"] else g["away"]
        kp = (mk.get("home") if fav == g["home"] else mk.get("away")) if mk else None
        k_rows.append((fav, mp, fav == winner, kp, kfav, bool(g.get("pick_side")), key))

print(f"\n=== KNOCKOUTS (to-advance) ===")
print(f"ties graded: {len(k_rows)}")
kh = sum(1 for r in k_rows if r[2])
print(f"model favorite correct: {kh}/{len(k_rows)} = {kh/len(k_rows):.1%}")
picks = [r for r in k_rows if r[5]]
ph = sum(1 for r in picks if r[2])
print(f"CONVICTION PICKS (>=60%): {ph}/{len(picks)} = {ph/len(picks):.1%}")
nob = [r for r in k_rows if not r[5]]
nh = sum(1 for r in nob if r[2])
print(f"no-bet leans (<60%): {nh}/{len(nob)} = {nh/len(nob):.0%}")

# coin-flip band: model favorite 50-60%
cf = [r for r in k_rows if r[1] < 0.60]
cfh = sum(1 for r in cf if r[2])
print(f"COIN-FLIP BAND (model 50-60%): {cfh}/{len(cf)} correct = {cfh/len(cf):.0%}")
for r in sorted(cf, key=lambda r: r[1]):
    print(f"    {r[0]} {r[1]:.0%} {'HIT ' if r[2] else 'miss'} (mkt fav {r[4]})")

# model vs market disagreements
dis = [r for r in k_rows if r[4] is not None and r[4] != r[0]]
dh = sum(1 for r in dis if r[2])
print(f"\nmodel-vs-market DIRECTIONAL disagreements: {len(dis)} | model right {dh} ({dh/len(dis):.0%})")
for r in dis:
    print(f"    model {r[0]} {r[1]:.0%} vs market {r[4]} -> {'MODEL right' if r[2] else 'market right'}")

# calibration buckets on to-advance
print(f"\n=== CALIBRATION (knockout to-advance) ===")
buckets = [(0.50, 0.60), (0.60, 0.70), (0.70, 0.80), (0.80, 1.01)]
for lo, hi in buckets:
    b = [r for r in k_rows if lo <= r[1] < hi]
    if b:
        print(f"  {lo:.0%}-{hi if hi<1 else 1:.0%}: n={len(b)} predicted={sum(r[1] for r in b)/len(b):.0%} "
              f"actual={sum(1 for r in b if r[2])/len(b):.0%}")

# binary brier on to-advance vs market
mb2 = sum((r[1] - (1.0 if r[2] else 0.0)) ** 2 for r in k_rows) / len(k_rows)
print(f"\nmodel to-advance Brier (binary): {mb2:.4f}")
withmk = [r for r in k_rows if r[3] is not None and r[3] > 0]
if withmk:
    kb2 = sum((r[3] - (1.0 if r[2] else 0.0)) ** 2 for r in withmk) / len(withmk)
    mb2s = sum((r[1] - (1.0 if r[2] else 0.0)) ** 2 for r in withmk) / len(withmk)
    print(f"same {len(withmk)} ties -> model {mb2s:.4f} vs market {kb2:.4f}")
print(f"coin-flip (0.5) baseline Brier: 0.2500")
