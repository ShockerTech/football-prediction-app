"""Pure value-bet maths: no I/O, no pandas, easy to test."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

OUTCOMES = ("home", "draw", "away")
DEFAULT_EV_THRESHOLD = 0.05


@dataclass(frozen=True)
class OutcomeEval:
    outcome: str
    model_prob: float
    odds: float
    implied_prob: float   # 1 / odds, includes the bookmaker's margin
    fair_prob: float      # implied probability with the margin removed (proportional)
    edge: float           # model_prob - fair_prob
    ev: float             # model_prob * odds - 1
    is_value: bool        # ev > threshold


@dataclass(frozen=True)
class MatchEval:
    outcomes: tuple[OutcomeEval, ...]
    overround: float      # sum of 1/odds; the bookmaker margin is overround - 1

    @property
    def value_outcomes(self) -> tuple[OutcomeEval, ...]:
        return tuple(o for o in self.outcomes if o.is_value)


def expected_value(prob: float, odds: float) -> float:
    """Expected profit per 1 unit staked at decimal odds."""
    return prob * odds - 1.0


def evaluate_match(
    probs: Sequence[float], odds: Sequence[float], ev_threshold: float = DEFAULT_EV_THRESHOLD
) -> MatchEval:
    """probs and odds are ordered (home, draw, away); odds are decimal."""
    if len(probs) != 3 or len(odds) != 3:
        raise ValueError("expected three probabilities and three odds (home, draw, away)")
    if any(o <= 1.0 for o in odds):
        raise ValueError(f"decimal odds must be > 1.0, got {tuple(odds)}")
    if any(not 0.0 <= p <= 1.0 for p in probs) or abs(sum(probs) - 1.0) > 1e-3:
        raise ValueError(f"probabilities must be in [0,1] and sum to 1, got {tuple(probs)}")

    raw = [1.0 / o for o in odds]
    overround = sum(raw)
    outcomes = []
    for name, p, o, r in zip(OUTCOMES, probs, odds, raw):
        fair = r / overround
        ev = expected_value(p, o)
        # round() so float noise (0.3 * 3.5 - 1 = 0.05000000000000004) can't flag an EV of exactly 5%
        outcomes.append(OutcomeEval(name, float(p), float(o), r, fair, p - fair, ev,
                                    round(ev, 6) > ev_threshold))
    return MatchEval(tuple(outcomes), overround)
