from __future__ import annotations

from dataclasses import dataclass

from touchline.model.pricing import MarketProbs

# Share of a 90-minute draw that resolves to the HOME side in extra time/penalties.
# A drawn knockout is decided by ET then a shootout, so the draw mass has to be
# reassigned to the two teams. Calibrated on World Cup 2006-2022 knockout games
# (70 R16/QF/SF games, 16 drawn after 90 min; advancement inferred from the bracket,
# 0 mismatches on 54 decisive games): the model's favorite advanced from a draw ~62%
# of the time, but n=16 can't separate that from a coin flip, and on the full set a
# 0.5 split gave the best Brier (0.221) and smallest calibration gap — raising the
# split only made calibration worse. So we split evenly: penalties are ~a coin flip.
ADVANCE_SPLIT = 0.5


@dataclass
class AdvanceProbs:
    """Probability each side survives a single-elimination tie (advances)."""
    home: float
    away: float


def to_advance(
    home_win: float, draw: float, away_win: float, split: float = ADVANCE_SPLIT
) -> AdvanceProbs:
    """Collapse a 1X2 (home/draw/away) distribution into to-advance probabilities.

    Knockouts can't end level, so the draw probability is reassigned to the two
    teams (extra time + penalties). `split` is the home side's share of the draw;
    the default 0.5 treats the tiebreak as a coin flip (see ADVANCE_SPLIT). The
    output sums to home_win + draw + away_win, so it is a valid distribution
    whenever the inputs are.
    """
    return AdvanceProbs(
        home=home_win + split * draw,
        away=away_win + (1.0 - split) * draw,
    )


def advance_probs(probs: MarketProbs, split: float = ADVANCE_SPLIT) -> AdvanceProbs:
    """to_advance() applied to a model MarketProbs."""
    return to_advance(probs.home, probs.draw, probs.away, split)
