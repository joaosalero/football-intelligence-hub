"""Canonical contracts for statistical football models, predictions, and simulations."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class MatchInput:
    """Finished match observation used to fit and backtest statistical models."""

    match_date: str
    home_team: str
    away_team: str
    home_goals: int
    away_goals: int
    odds_home: float | None = None
    odds_draw: float | None = None
    odds_away: float | None = None

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> MatchInput:
        if record.get("home_goals") is None or record.get("away_goals") is None:
            raise ValueError("Partida sem placar final não pode ser usada para treino.")
        return cls(
            match_date=str(record["match_date"]),
            home_team=str(record["home_team"]),
            away_team=str(record["away_team"]),
            home_goals=int(record["home_goals"]),
            away_goals=int(record["away_goals"]),
            odds_home=float(record["odds_home"]) if record.get("odds_home") is not None else None,
            odds_draw=float(record["odds_draw"]) if record.get("odds_draw") is not None else None,
            odds_away=float(record["odds_away"]) if record.get("odds_away") is not None else None,
        )

    @property
    def outcome_1x2(self) -> str:
        if self.home_goals > self.away_goals:
            return "H"
        if self.home_goals < self.away_goals:
            return "A"
        return "D"


@dataclass(frozen=True)
class Fixture:
    """Upcoming unplayed match fixture."""

    home_team: str
    away_team: str
    match_date: str = ""


@dataclass(frozen=True)
class MatchPrediction:
    """Probabilistic match forecast derived from a scoreline matrix."""

    home_team: str
    away_team: str
    lambda_home: float
    lambda_away: float
    prob_home: float
    prob_draw: float
    prob_away: float
    prob_over_2_5: float
    prob_btts: float
    most_likely_score: tuple[int, int]
    model_name: str
    score_matrix: tuple[tuple[float, ...], ...] = ()
    uncertainty: dict[str, float] | None = None

    @property
    def expected_goal_diff(self) -> float:
        return round(self.lambda_home - self.lambda_away, 4)

    def to_dict(self, *, include_matrix: bool = False) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "home_team": self.home_team,
            "away_team": self.away_team,
            "lambda_home": round(self.lambda_home, 4),
            "lambda_away": round(self.lambda_away, 4),
            "expected_goal_diff": self.expected_goal_diff,
            "prob_home": round(self.prob_home, 6),
            "prob_draw": round(self.prob_draw, 6),
            "prob_away": round(self.prob_away, 6),
            "prob_over_2_5": round(self.prob_over_2_5, 6),
            "prob_btts": round(self.prob_btts, 6),
            "most_likely_score": f"{self.most_likely_score[0]}-{self.most_likely_score[1]}",
            "model_name": self.model_name,
        }
        if self.uncertainty is not None:
            payload["uncertainty"] = dict(self.uncertainty)
        if include_matrix:
            payload["score_matrix"] = [list(row) for row in self.score_matrix]
        return payload


def prediction_from_score_matrix(
    *,
    home_team: str,
    away_team: str,
    lambda_home: float,
    lambda_away: float,
    matrix: np.ndarray,
    model_name: str,
    uncertainty: dict[str, float] | None = None,
) -> MatchPrediction:
    """Summarize a normalized (max_goals+1, max_goals+1) scoreline probability matrix."""
    total = float(np.sum(matrix))
    if total <= 0:
        raise ValueError("Matriz de placares inválida (soma <= 0).")
    norm = matrix / total

    n = norm.shape[0]
    i_idx, j_idx = np.indices((n, n))
    prob_home = float(np.sum(norm[i_idx > j_idx]))
    prob_draw = float(np.sum(norm[i_idx == j_idx]))
    prob_away = float(np.sum(norm[i_idx < j_idx]))
    prob_over_2_5 = float(np.sum(norm[(i_idx + j_idx) >= 3]))
    prob_btts = float(np.sum(norm[(i_idx >= 1) & (j_idx >= 1)]))

    flat_best = int(np.argmax(norm))
    best_h, best_a = divmod(flat_best, n)

    return MatchPrediction(
        home_team=home_team,
        away_team=away_team,
        lambda_home=float(lambda_home),
        lambda_away=float(lambda_away),
        prob_home=prob_home,
        prob_draw=prob_draw,
        prob_away=prob_away,
        prob_over_2_5=prob_over_2_5,
        prob_btts=prob_btts,
        most_likely_score=(best_h, best_a),
        model_name=model_name,
        score_matrix=tuple(tuple(round(float(v), 6) for v in row) for row in norm),
        uncertainty=uncertainty,
    )
