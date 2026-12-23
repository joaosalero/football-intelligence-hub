"""Chronological Walk-Forward Backtest and probabilistic calibration metrics."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from football_hub.core.data.normalization import implied_probabilities_from_odds

from .schemas import MatchInput, MatchPrediction


OUTCOME_TO_INDEX = {"H": 0, "D": 1, "A": 2}


def ranked_probability_score(probs_hda: tuple[float, float, float], outcome: str) -> float:
    """Compute ordinal Ranked Probability Score (RPS) for a 1X2 football forecast.

    Lower is better (0.0 = perfect forecast; ~0.222 = uniform 1/3 forecast).
    """
    p = np.asarray(probs_hda, dtype=np.float64)
    p = p / max(1e-12, float(np.sum(p)))
    obs = np.zeros(3, dtype=np.float64)
    obs[OUTCOME_TO_INDEX[outcome]] = 1.0

    cdf_p = np.cumsum(p)[:-1]
    cdf_o = np.cumsum(obs)[:-1]
    return float(0.5 * np.sum((cdf_p - cdf_o) ** 2))


def brier_score_multiclass(probs_hda: tuple[float, float, float], outcome: str) -> float:
    """Compute multi-class Brier score for 1X2 probabilities (lower is better)."""
    p = np.asarray(probs_hda, dtype=np.float64)
    p = p / max(1e-12, float(np.sum(p)))
    obs = np.zeros(3, dtype=np.float64)
    obs[OUTCOME_TO_INDEX[outcome]] = 1.0
    return float(np.sum((p - obs) ** 2))


def log_loss_multiclass(probs_hda: tuple[float, float, float], outcome: str) -> float:
    """Compute cross-entropy Log-Loss for 1X2 probabilities (lower is better)."""
    p = np.asarray(probs_hda, dtype=np.float64)
    p = p / max(1e-12, float(np.sum(p)))
    prob_actual = float(np.clip(p[OUTCOME_TO_INDEX[outcome]], 1e-6, 1.0))
    return float(-np.log(prob_actual))


def calibration_summary(
    predicted_probs: list[tuple[float, float, float]],
    outcomes: list[str],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and reliability bins across 1X2 predictions."""
    if not predicted_probs or len(predicted_probs) != len(outcomes):
        return {"ece": 0.0, "bins": []}

    flat_preds: list[float] = []
    flat_obs: list[float] = []
    for probs, outcome in zip(predicted_probs, outcomes, strict=True):
        idx = OUTCOME_TO_INDEX[outcome]
        for k in range(3):
            flat_preds.append(float(probs[k]))
            flat_obs.append(1.0 if k == idx else 0.0)

    preds_arr = np.asarray(flat_preds, dtype=np.float64)
    obs_arr = np.asarray(flat_obs, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)

    bins: list[dict[str, Any]] = []
    ece = 0.0
    total = len(preds_arr)
    for b in range(n_bins):
        low, high = float(edges[b]), float(edges[b + 1])
        mask = (preds_arr >= low) & (preds_arr <= high if b == n_bins - 1 else preds_arr < high)
        count = int(np.sum(mask))
        if count == 0:
            continue
        mean_pred = float(np.mean(preds_arr[mask]))
        mean_obs = float(np.mean(obs_arr[mask]))
        ece += (count / total) * abs(mean_pred - mean_obs)
        bins.append(
            {
                "bin_low": round(low, 2),
                "bin_high": round(high, 2),
                "count": count,
                "mean_predicted": round(mean_pred, 4),
                "empirical_rate": round(mean_obs, 4),
            }
        )

    return {"ece": round(float(ece), 5), "bins": bins}


@dataclass(frozen=True)
class BacktestReport:
    """Aggregated out-of-sample walk-forward evaluation metrics."""

    model_name: str
    evaluated_matches: int
    mean_rps: float
    mean_brier: float
    mean_log_loss: float
    accuracy: float
    calibration_ece: float
    calibration_bins: list[dict[str, Any]]
    market_baseline_rps: float | None = None
    market_baseline_log_loss: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_name": self.model_name,
            "evaluated_matches": self.evaluated_matches,
            "mean_rps": round(self.mean_rps, 5),
            "mean_brier": round(self.mean_brier, 5),
            "mean_log_loss": round(self.mean_log_loss, 5),
            "accuracy": round(self.accuracy, 4),
            "calibration_ece": round(self.calibration_ece, 5),
            "calibration_bins": self.calibration_bins,
            "market_baseline_rps": (
                round(self.market_baseline_rps, 5) if self.market_baseline_rps is not None else None
            ),
            "market_baseline_log_loss": (
                round(self.market_baseline_log_loss, 5)
                if self.market_baseline_log_loss is not None
                else None
            ),
        }


ModelFactory = Callable[[], Any]


def walk_forward_backtest(
    matches: list[MatchInput],
    *,
    model_factory: ModelFactory,
    min_train_matches: int = 20,
    retrain_every: int = 10,
    n_calibration_bins: int = 10,
) -> BacktestReport:
    """Evaluate a model strictly out-of-sample via chronological walk-forward expansion.

    Guarantees zero future data leakage: each match is predicted using a model fitted
    exclusively on matches played strictly before its date/index.
    """
    ordered = sorted(matches, key=lambda m: (m.match_date, m.home_team, m.away_team))
    if len(ordered) <= min_train_matches:
        raise ValueError(
            f"São necessárias mais de {min_train_matches} partidas para walk-forward backtest."
        )

    rps_list: list[float] = []
    brier_list: list[float] = []
    ll_list: list[float] = []
    correct = 0
    preds_all: list[tuple[float, float, float]] = []
    outcomes_all: list[str] = []

    market_rps: list[float] = []
    market_ll: list[float] = []

    model_name = "unknown"
    model: Any = None
    step = max(1, int(retrain_every))

    for idx in range(min_train_matches, len(ordered)):
        if model is None or ((idx - min_train_matches) % step == 0):
            train_slice = ordered[:idx]
            model = model_factory()
            model.fit(train_slice)

        match = ordered[idx]
        pred: MatchPrediction = model.predict(match.home_team, match.away_team)
        model_name = pred.model_name
        probs = (pred.prob_home, pred.prob_draw, pred.prob_away)
        outcome = match.outcome_1x2

        rps_list.append(ranked_probability_score(probs, outcome))
        brier_list.append(brier_score_multiclass(probs, outcome))
        ll_list.append(log_loss_multiclass(probs, outcome))
        preds_all.append(probs)
        outcomes_all.append(outcome)

        predicted_label = ("H", "D", "A")[int(np.argmax(probs))]
        if predicted_label == outcome:
            correct += 1

        # Optional closing-line market baseline comparison
        mh, md, ma = implied_probabilities_from_odds(
            match.odds_home, match.odds_draw, match.odds_away
        )
        if mh is not None and md is not None and ma is not None:
            market_rps.append(ranked_probability_score((mh, md, ma), outcome))
            market_ll.append(log_loss_multiclass((mh, md, ma), outcome))

    cal = calibration_summary(preds_all, outcomes_all, n_bins=n_calibration_bins)
    return BacktestReport(
        model_name=model_name,
        evaluated_matches=len(rps_list),
        mean_rps=float(np.mean(rps_list)),
        mean_brier=float(np.mean(brier_list)),
        mean_log_loss=float(np.mean(ll_list)),
        accuracy=correct / len(rps_list),
        calibration_ece=float(cal["ece"]),
        calibration_bins=list(cal["bins"]),
        market_baseline_rps=float(np.mean(market_rps)) if market_rps else None,
        market_baseline_log_loss=float(np.mean(market_ll)) if market_ll else None,
    )
