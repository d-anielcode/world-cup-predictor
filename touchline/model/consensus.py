from __future__ import annotations

# Consensus probability: log-linear (geometric) pooling of the model's probability
# with the market's price-implied probability. Motivation is evidential, not
# aesthetic: the literature consistently finds market odds better calibrated than
# statistical models, with blends beating either alone; and this project's live
# ledger agrees (picks that AGREE with the market ran ~perfect, model-vs-market
# directional disagreements ran 1-4). The blend turns that informal skip-rule into
# a number. w is the market's weight, chosen by validation on captured pre-kickoff
# prices — see the experiment ledger before changing it.
#
# VALIDATED 2026-07: on 91 WC games with full captured pre-kickoff 1X2 books, the
# blend improves MONOTONICALLY toward w=1.0 (pure market Brier 0.4845 vs model's
# 0.5102); no interior optimum (0.8 -> 1.0 within noise). At Kalshi's close the
# market IS the best probability, so no consensus column is wired — it would
# duplicate the displayed market price. This module stays for softer or earlier
# markets where an interior w may exist; re-validate before using.


def blend_probs(model: dict[str, float], market: dict[str, float] | None,
                w: float) -> dict[str, float]:
    """p_i ∝ model_i^(1-w) · market_i^w, renormalized.

    `market` values are price-implied probabilities and may carry vig (need not sum
    to 1) — pooling renormalizes. If the market is missing, or any leg is
    non-positive (illiquid side), fall back to the model outright: a partial book
    would silently zero a leg, which is a data problem, not evidence."""
    if market is None or any(market.get(s, 0.0) <= 0.0 for s in model):
        return dict(model)
    raw = {s: model[s] ** (1.0 - w) * market[s] ** w for s in model}
    z = sum(raw.values())
    return {s: v / z for s, v in raw.items()}
