"""Product 3: Interactive Statistical & Mathematical Playground."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import poisson

from football_hub.core.modeling import (
    evaluate_outcome_ev_kelly,
    prediction_from_score_matrix,
)


def simulate_poisson_sandbox(
    *,
    lambda_home: float,
    lambda_away: float,
    rho: float = -0.05,
    max_goals: int = 8,
) -> dict[str, Any]:
    """Interactive Dixon-Coles / Poisson scoreline explorer for sliders in the UI."""
    lam_h = float(np.clip(lambda_home, 0.1, 5.0))
    lam_a = float(np.clip(lambda_away, 0.1, 5.0))
    rho_c = float(np.clip(rho, -0.20, 0.20))

    goals = np.arange(max_goals + 1)
    p_h = poisson.pmf(goals, lam_h)
    p_a = poisson.pmf(goals, lam_a)
    matrix = np.outer(p_h, p_a)
    matrix[0, 0] *= max(1e-6, 1.0 - lam_h * lam_a * rho_c)
    matrix[0, 1] *= max(1e-6, 1.0 + lam_h * rho_c)
    matrix[1, 0] *= max(1e-6, 1.0 + lam_a * rho_c)
    matrix[1, 1] *= max(1e-6, 1.0 - rho_c)

    pred = prediction_from_score_matrix(
        home_team="Mandante",
        away_team="Visitante",
        lambda_home=lam_h,
        lambda_away=lam_a,
        matrix=matrix,
        model_name="interactive_dixon_coles_sandbox",
    )
    return {
        "prediction": pred.to_dict(include_matrix=True),
        "home_goal_dist": [round(float(v), 5) for v in p_h],
        "away_goal_dist": [round(float(v), 5) for v in p_a],
    }


def simulate_kelly_sandbox(
    *,
    model_prob: float,
    market_odds: float,
    kelly_fraction: float = 0.25,
    bankroll: float = 1000.0,
) -> dict[str, Any]:
    """Interactive +EV and Fractional Kelly sizing sandbox."""
    analysis = evaluate_outcome_ev_kelly(
        outcome="CUSTOM",
        model_prob=float(np.clip(model_prob, 0.01, 0.99)),
        market_odds=max(1.02, float(market_odds)),
        kelly_fraction=float(np.clip(kelly_fraction, 0.05, 1.0)),
        max_stake_fraction=0.10,
        min_ev_threshold=0.0,
    )
    payload = analysis.to_dict()
    payload["bankroll"] = round(max(1.0, float(bankroll)), 2)
    payload["suggested_units"] = round(payload["bankroll"] * analysis.fractional_kelly_stake, 2)
    return payload
