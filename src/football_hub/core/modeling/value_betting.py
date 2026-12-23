"""Expected Value (+EV) and Fractional Kelly Criterion analytical calculator."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from football_hub.core.data.normalization import implied_probabilities_from_odds

from .schemas import MatchPrediction


ANALYTICAL_DISCLAIMER = (
    "Análise estritamente matemática e educacional para avaliação de eficiência de mercado. "
    "Não constitui recomendação financeira ou garantia de retorno."
)


@dataclass(frozen=True)
class OutcomeValueAnalysis:
    """+EV and Kelly stake sizing for a single 1X2 outcome."""

    outcome: str
    model_prob: float
    market_odds: float
    fair_odds: float
    implied_market_prob: float | None
    expected_value: float
    edge_vs_fair_market: float | None
    full_kelly_fraction: float
    fractional_kelly_stake: float
    is_positive_ev: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "outcome": self.outcome,
            "model_prob": round(self.model_prob, 5),
            "market_odds": round(self.market_odds, 3),
            "fair_odds": round(self.fair_odds, 3),
            "implied_market_prob": (
                round(self.implied_market_prob, 5) if self.implied_market_prob is not None else None
            ),
            "expected_value": round(self.expected_value, 5),
            "edge_vs_fair_market": (
                round(self.edge_vs_fair_market, 5) if self.edge_vs_fair_market is not None else None
            ),
            "full_kelly_fraction": round(self.full_kelly_fraction, 5),
            "fractional_kelly_stake": round(self.fractional_kelly_stake, 5),
            "is_positive_ev": self.is_positive_ev,
        }


def evaluate_outcome_ev_kelly(
    *,
    outcome: str,
    model_prob: float,
    market_odds: float,
    implied_market_prob: float | None = None,
    kelly_fraction: float = 0.25,
    max_stake_fraction: float = 0.05,
    min_ev_threshold: float = 0.02,
) -> OutcomeValueAnalysis:
    """Compute +EV and risk-capped fractional Kelly stake for one outcome."""
    if not (0.0 < model_prob < 1.0):
        raise ValueError(f"Probabilidade do modelo deve estar em (0, 1), recebido: {model_prob}")
    if market_odds <= 1.0:
        raise ValueError(f"Odd decimal deve ser > 1.0, recebido: {market_odds}")
    if not (0.0 < kelly_fraction <= 1.0):
        raise ValueError("kelly_fraction deve estar em (0, 1].")

    fair_odds = 1.0 / model_prob
    ev = model_prob * market_odds - 1.0
    b = market_odds - 1.0
    raw_kelly = (model_prob * b - (1.0 - model_prob)) / b
    full_kelly = max(0.0, raw_kelly)
    capped_stake = min(max_stake_fraction, full_kelly * kelly_fraction) if ev >= min_ev_threshold else 0.0
    edge = (model_prob - implied_market_prob) if implied_market_prob is not None else None

    return OutcomeValueAnalysis(
        outcome=outcome,
        model_prob=model_prob,
        market_odds=market_odds,
        fair_odds=fair_odds,
        implied_market_prob=implied_market_prob,
        expected_value=ev,
        edge_vs_fair_market=edge,
        full_kelly_fraction=full_kelly,
        fractional_kelly_stake=capped_stake,
        is_positive_ev=(ev >= min_ev_threshold),
    )


def evaluate_match_value(
    prediction: MatchPrediction,
    *,
    odds_home: float,
    odds_draw: float,
    odds_away: float,
    kelly_fraction: float = 0.25,
    max_stake_fraction: float = 0.05,
    min_ev_threshold: float = 0.02,
) -> dict[str, Any]:
    """Evaluate 1X2 Expected Value and Fractional Kelly across all three outcomes."""
    imp_h, imp_d, imp_a = implied_probabilities_from_odds(odds_home, odds_draw, odds_away)
    overround = (1.0 / odds_home + 1.0 / odds_draw + 1.0 / odds_away) - 1.0

    analyses = [
        evaluate_outcome_ev_kelly(
            outcome="H",
            model_prob=prediction.prob_home,
            market_odds=odds_home,
            implied_market_prob=imp_h,
            kelly_fraction=kelly_fraction,
            max_stake_fraction=max_stake_fraction,
            min_ev_threshold=min_ev_threshold,
        ),
        evaluate_outcome_ev_kelly(
            outcome="D",
            model_prob=prediction.prob_draw,
            market_odds=odds_draw,
            implied_market_prob=imp_d,
            kelly_fraction=kelly_fraction,
            max_stake_fraction=max_stake_fraction,
            min_ev_threshold=min_ev_threshold,
        ),
        evaluate_outcome_ev_kelly(
            outcome="A",
            model_prob=prediction.prob_away,
            market_odds=odds_away,
            implied_market_prob=imp_a,
            kelly_fraction=kelly_fraction,
            max_stake_fraction=max_stake_fraction,
            min_ev_threshold=min_ev_threshold,
        ),
    ]
    best = max(analyses, key=lambda item: item.expected_value)
    return {
        "home_team": prediction.home_team,
        "away_team": prediction.away_team,
        "model_name": prediction.model_name,
        "market_overround": round(overround, 5),
        "kelly_fraction_used": kelly_fraction,
        "max_stake_fraction": max_stake_fraction,
        "outcomes": [a.to_dict() for a in analyses],
        "best_value_outcome": best.outcome if best.is_positive_ev else None,
        "disclaimer": ANALYTICAL_DISCLAIMER,
    }
