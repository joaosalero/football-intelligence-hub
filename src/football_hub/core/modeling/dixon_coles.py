"""Dynamic Dixon-Coles (1997) bivariate Poisson model with exponential time decay."""

from __future__ import annotations

from datetime import date
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.stats import poisson

from .schemas import MatchInput, MatchPrediction, prediction_from_score_matrix


def _parse_iso_day(date_str: str) -> date:
    return date.fromisoformat(date_str[:10])


def dixon_coles_tau(
    home_goals: np.ndarray,
    away_goals: np.ndarray,
    lambda_home: np.ndarray,
    lambda_away: np.ndarray,
    rho: float,
) -> np.ndarray:
    """Compute the Dixon-Coles low-score correlation adjustment factor tau(x, y)."""
    tau = np.ones_like(lambda_home, dtype=np.float64)
    mask_00 = (home_goals == 0) & (away_goals == 0)
    mask_01 = (home_goals == 0) & (away_goals == 1)
    mask_10 = (home_goals == 1) & (away_goals == 0)
    mask_11 = (home_goals == 1) & (away_goals == 1)

    tau[mask_00] = 1.0 - lambda_home[mask_00] * lambda_away[mask_00] * rho
    tau[mask_01] = 1.0 + lambda_home[mask_01] * rho
    tau[mask_10] = 1.0 + lambda_away[mask_10] * rho
    tau[mask_11] = 1.0 - rho
    return np.clip(tau, 1e-6, None)


class DixonColesModel:
    """Time-decayed Dixon-Coles MLE model for football match prediction.

    Parameters
    ----------
    xi : float
        Daily exponential time-decay rate (e.g. 0.0018 ~ half-life of ~385 days).
    l2_reg : float
        Light L2 ridge penalty on attack/defense log-strengths for small-sample stability.
    max_goals : int
        Truncation bound for the scoreline probability matrix.
    """

    def __init__(
        self,
        *,
        xi: float = 0.0018,
        l2_reg: float = 0.05,
        max_goals: int = 10,
    ) -> None:
        self.xi = max(0.0, float(xi))
        self.l2_reg = max(0.0, float(l2_reg))
        self.max_goals = max(5, int(max_goals))

        self.teams_: list[str] = []
        self.attack_: dict[str, float] = {}
        self.defense_: dict[str, float] = {}
        self.home_advantage_: float = 0.25
        self.intercept_: float = 0.20
        self.rho_: float = -0.05
        self.fitted_: bool = False

    def fit(
        self,
        matches: list[MatchInput],
        *,
        reference_date: str | None = None,
    ) -> DixonColesModel:
        """Fit attack, defense, home advantage, intercept, and rho via regularized MLE."""
        if len(matches) < 2:
            raise ValueError("São necessárias pelo menos 2 partidas finalizadas para ajustar o modelo.")

        teams = sorted({m.home_team for m in matches} | {m.away_team for m in matches})
        team_to_idx = {team: idx for idx, team in enumerate(teams)}
        n_teams = len(teams)

        home_idx = np.array([team_to_idx[m.home_team] for m in matches], dtype=np.int64)
        away_idx = np.array([team_to_idx[m.away_team] for m in matches], dtype=np.int64)
        hg = np.array([m.home_goals for m in matches], dtype=np.int64)
        ag = np.array([m.away_goals for m in matches], dtype=np.int64)

        parsed_dates = [_parse_iso_day(m.match_date) for m in matches]
        ref_day = _parse_iso_day(reference_date) if reference_date else max(parsed_dates)
        days_ago = np.array([max(0, (ref_day - d).days) for d in parsed_dates], dtype=np.float64)
        weights = np.exp(-self.xi * days_ago)

        # Parameter vector: [attack(0..N-1), defense(0..N-1), home_adv, intercept, rho]
        x0 = np.zeros(2 * n_teams + 3, dtype=np.float64)
        mean_goals = max(0.2, float(np.mean(np.concatenate([hg, ag]))))
        x0[2 * n_teams] = 0.22
        x0[2 * n_teams + 1] = float(np.log(mean_goals))
        x0[2 * n_teams + 2] = -0.05

        bounds: list[tuple[float | None, float | None]] = [(-2.5, 2.5)] * (2 * n_teams)
        bounds.append((-0.5, 1.5))   # home_advantage
        bounds.append((-2.0, 2.0))   # intercept
        bounds.append((-0.25, 0.25))  # rho

        def neg_log_likelihood(params: np.ndarray) -> float:
            atk = params[:n_teams]
            dfn = params[n_teams : 2 * n_teams]
            # Soft centering for identifiability
            atk_centered = atk - np.mean(atk)
            dfn_centered = dfn - np.mean(dfn)
            home_adv = params[2 * n_teams]
            intercept = params[2 * n_teams + 1]
            rho = params[2 * n_teams + 2]

            log_lam_h = np.clip(intercept + home_adv + atk_centered[home_idx] - dfn_centered[away_idx], -4.0, 3.0)
            log_lam_a = np.clip(intercept + atk_centered[away_idx] - dfn_centered[home_idx], -4.0, 3.0)
            lam_h = np.exp(log_lam_h)
            lam_a = np.exp(log_lam_a)

            tau = dixon_coles_tau(hg, ag, lam_h, lam_a, float(rho))
            ll = (
                hg * log_lam_h
                - lam_h
                + ag * log_lam_a
                - lam_a
                + np.log(tau)
            )
            penalty = self.l2_reg * (
                float(np.sum(atk_centered**2))
                + float(np.sum(dfn_centered**2))
                + float(np.mean(atk) ** 2 + np.mean(dfn) ** 2)
                + 2.0 * float(rho**2)
            )
            return -float(np.sum(weights * ll)) + penalty

        result = minimize(
            neg_log_likelihood,
            x0,
            method="L-BFGS-B",
            bounds=bounds,
            options={"maxiter": 400, "ftol": 1e-8},
        )

        best = result.x
        atk_final = best[:n_teams] - np.mean(best[:n_teams])
        dfn_final = best[n_teams : 2 * n_teams] - np.mean(best[n_teams : 2 * n_teams])

        self.teams_ = teams
        self.attack_ = {team: float(atk_final[i]) for i, team in enumerate(teams)}
        self.defense_ = {team: float(dfn_final[i]) for i, team in enumerate(teams)}
        self.home_advantage_ = float(best[2 * n_teams])
        self.intercept_ = float(best[2 * n_teams + 1])
        self.rho_ = float(best[2 * n_teams + 2])
        self.fitted_ = True
        return self

    def predict(
        self,
        home_team: str,
        away_team: str,
        *,
        home_attack_multiplier: float = 1.0,
        away_attack_multiplier: float = 1.0,
    ) -> MatchPrediction:
        """Predict 1X2 probabilities and full scoreline matrix for a match."""
        if not self.fitted_:
            raise RuntimeError("Modelo Dixon-Coles ainda não foi ajustado (chame fit()).")

        atk_h = self.attack_.get(home_team, 0.0)
        dfn_h = self.defense_.get(home_team, 0.0)
        atk_a = self.attack_.get(away_team, 0.0)
        dfn_a = self.defense_.get(away_team, 0.0)

        lam_h = float(np.exp(self.intercept_ + self.home_advantage_ + atk_h - dfn_a)) * max(0.2, home_attack_multiplier)
        lam_a = float(np.exp(self.intercept_ + atk_a - dfn_h)) * max(0.2, away_attack_multiplier)

        goals = np.arange(self.max_goals + 1)
        p_h = poisson.pmf(goals, lam_h)
        p_a = poisson.pmf(goals, lam_a)
        matrix = np.outer(p_h, p_a)

        # Apply Dixon-Coles low-score correlation adjustment
        matrix[0, 0] *= max(1e-6, 1.0 - lam_h * lam_a * self.rho_)
        matrix[0, 1] *= max(1e-6, 1.0 + lam_h * self.rho_)
        matrix[1, 0] *= max(1e-6, 1.0 + lam_a * self.rho_)
        matrix[1, 1] *= max(1e-6, 1.0 - self.rho_)

        return prediction_from_score_matrix(
            home_team=home_team,
            away_team=away_team,
            lambda_home=lam_h,
            lambda_away=lam_a,
            matrix=matrix,
            model_name="dixon_coles_dynamic",
        )

    def team_ratings(self) -> list[dict[str, Any]]:
        """Return sorted team attack, defense, and overall strength ratings."""
        rows = [
            {
                "team": team,
                "attack": round(self.attack_[team], 4),
                "defense": round(self.defense_[team], 4),
                "overall": round(self.attack_[team] + self.defense_[team], 4),
            }
            for team in self.teams_
        ]
        return sorted(rows, key=lambda item: item["overall"], reverse=True)
