"""Statistical & Mathematical Modeling Engine for Football Intelligence Hub."""

from __future__ import annotations

from .backtest import (
    BacktestReport,
    brier_score_multiclass,
    calibration_summary,
    log_loss_multiclass,
    ranked_probability_score,
    walk_forward_backtest,
)
from .bayesian_state_space import BayesianStateSpaceModel
from .dixon_coles import DixonColesModel, dixon_coles_tau
from .schemas import Fixture, MatchInput, MatchPrediction, prediction_from_score_matrix
from .similarity import DEFAULT_FEATURE_KEYS, TeamSimilarityEngine
from .simulator import (
    ExactPointsDistribution,
    exact_points_distribution,
    simulate_championship,
    simulate_what_if,
)
from .value_betting import (
    ANALYTICAL_DISCLAIMER,
    OutcomeValueAnalysis,
    evaluate_match_value,
    evaluate_outcome_ev_kelly,
)

__all__ = [
    "ANALYTICAL_DISCLAIMER",
    "DEFAULT_FEATURE_KEYS",
    "BacktestReport",
    "BayesianStateSpaceModel",
    "DixonColesModel",
    "ExactPointsDistribution",
    "Fixture",
    "MatchInput",
    "MatchPrediction",
    "OutcomeValueAnalysis",
    "TeamSimilarityEngine",
    "brier_score_multiclass",
    "calibration_summary",
    "dixon_coles_tau",
    "evaluate_match_value",
    "evaluate_outcome_ev_kelly",
    "exact_points_distribution",
    "log_loss_multiclass",
    "prediction_from_score_matrix",
    "ranked_probability_score",
    "simulate_championship",
    "simulate_what_if",
    "walk_forward_backtest",
]
