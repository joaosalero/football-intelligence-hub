"""Hierarchical Bayesian State-Space Poisson model with posterior uncertainty."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.polynomial.hermite import hermgauss
from scipy.stats import poisson

from .schemas import MatchInput, MatchPrediction, prediction_from_score_matrix


@dataclass
class _TeamState:
    attack_mean: float
    attack_var: float
    defense_mean: float
    defense_var: float


class BayesianStateSpaceModel:
    """Sequential Hierarchical Bayesian State-Space model for evolving team strengths.

    Each team maintains a Gaussian posterior over latent log-attack and log-defense:
    - Hierarchical shrinkage pulls states gently toward the league prior N(0, prior_var).
    - State-space random walk adds `process_noise` variance before each match so recent
      form adapts smoothly over time.
    - Exact Poisson Laplace/Fisher update incorporates each observed scoreline.
    - Posterior predictive match forecasts integrate out parameter uncertainty via
      Gauss-Hermite quadrature and report 95% credible intervals.
    """

    def __init__(
        self,
        *,
        prior_var: float = 0.25,
        process_noise: float = 0.015,
        shrinkage: float = 0.02,
        home_advantage: float = 0.24,
        max_goals: int = 10,
    ) -> None:
        self.prior_var = float(prior_var)
        self.process_noise = float(process_noise)
        self.shrinkage = float(shrinkage)
        self.home_advantage = float(home_advantage)
        self.max_goals = max(5, int(max_goals))

        self.baseline_log_goals_: float = float(np.log(1.30))
        self.states_: dict[str, _TeamState] = {}
        self.fitted_: bool = False

    def _get_or_init(self, team: str) -> _TeamState:
        if team not in self.states_:
            self.states_[team] = _TeamState(
                attack_mean=0.0,
                attack_var=self.prior_var,
                defense_mean=0.0,
                defense_var=self.prior_var,
            )
        return self.states_[team]

    def fit(self, matches: list[MatchInput]) -> BayesianStateSpaceModel:
        """Run chronological Bayesian State-Space filtering over finished matches."""
        if not matches:
            raise ValueError("Lista de partidas vazia para o modelo Bayesiano.")

        ordered = sorted(matches, key=lambda m: (m.match_date, m.home_team, m.away_team))
        all_goals = [m.home_goals for m in ordered] + [m.away_goals for m in ordered]
        mean_goals = max(0.25, float(np.mean(all_goals)))
        self.baseline_log_goals_ = float(np.log(mean_goals))
        self.states_ = {}

        for match in ordered:
            home = self._get_or_init(match.home_team)
            away = self._get_or_init(match.away_team)

            # 1. State-space transition (hierarchical mean reversion + process noise)
            for st in (home, away):
                st.attack_mean *= (1.0 - self.shrinkage)
                st.defense_mean *= (1.0 - self.shrinkage)
                st.attack_var = min(self.prior_var * 2.0, st.attack_var + self.process_noise)
                st.defense_var = min(self.prior_var * 2.0, st.defense_var + self.process_noise)

            # 2. Laplace / Kalman-Poisson measurement update
            eta_h = float(np.clip(self.baseline_log_goals_ + self.home_advantage + home.attack_mean - away.defense_mean, -3.5, 2.5))
            eta_a = float(np.clip(self.baseline_log_goals_ + away.attack_mean - home.defense_mean, -3.5, 2.5))
            lam_h = float(np.exp(eta_h))
            lam_a = float(np.exp(eta_a))

            # Home goals update: home.attack (+) and away.defense (-)
            resid_h = match.home_goals - lam_h
            prec_ha = 1.0 / home.attack_var + lam_h
            prec_ad = 1.0 / away.defense_var + lam_h
            home.attack_mean = float(np.clip(home.attack_mean + resid_h / prec_ha, -2.0, 2.0))
            home.attack_var = float(max(0.02, 1.0 / prec_ha))
            away.defense_mean = float(np.clip(away.defense_mean - resid_h / prec_ad, -2.0, 2.0))
            away.defense_var = float(max(0.02, 1.0 / prec_ad))

            # Away goals update: away.attack (+) and home.defense (-)
            resid_a = match.away_goals - lam_a
            prec_aa = 1.0 / away.attack_var + lam_a
            prec_hd = 1.0 / home.defense_var + lam_a
            away.attack_mean = float(np.clip(away.attack_mean + resid_a / prec_aa, -2.0, 2.0))
            away.attack_var = float(max(0.02, 1.0 / prec_aa))
            home.defense_mean = float(np.clip(home.defense_mean - resid_a / prec_hd, -2.0, 2.0))
            home.defense_var = float(max(0.02, 1.0 / prec_hd))

        self.fitted_ = True
        return self

    def predict(self, home_team: str, away_team: str) -> MatchPrediction:
        """Compute posterior predictive scoreline matrix integrating parameter uncertainty."""
        if not self.fitted_:
            raise RuntimeError("Modelo Bayesiano ainda não foi ajustado (chame fit()).")

        home = self.states_.get(
            home_team,
            _TeamState(0.0, self.prior_var, 0.0, self.prior_var),
        )
        away = self.states_.get(
            away_team,
            _TeamState(0.0, self.prior_var, 0.0, self.prior_var),
        )

        mu_h = self.baseline_log_goals_ + self.home_advantage + home.attack_mean - away.defense_mean
        sd_h = float(np.sqrt(home.attack_var + away.defense_var))

        mu_a = self.baseline_log_goals_ + away.attack_mean - home.defense_mean
        sd_a = float(np.sqrt(away.attack_var + home.defense_var))

        # 7-point Gauss-Hermite quadrature over log-intensity posterior
        nodes, weights = hermgauss(7)
        norm_w = weights / np.sqrt(np.pi)
        goals = np.arange(self.max_goals + 1)

        p_h = np.zeros(self.max_goals + 1, dtype=np.float64)
        p_a = np.zeros(self.max_goals + 1, dtype=np.float64)
        for z, w in zip(nodes, norm_w, strict=True):
            lam_h_z = float(np.exp(np.clip(mu_h + np.sqrt(2.0) * sd_h * z, -4.0, 3.0)))
            lam_a_z = float(np.exp(np.clip(mu_a + np.sqrt(2.0) * sd_a * z, -4.0, 3.0)))
            p_h += w * poisson.pmf(goals, lam_h_z)
            p_a += w * poisson.pmf(goals, lam_a_z)

        matrix = np.outer(p_h, p_a)
        expected_lam_h = float(np.exp(mu_h + 0.5 * sd_h**2))
        expected_lam_a = float(np.exp(mu_a + 0.5 * sd_a**2))

        uncertainty = {
            "lambda_home_ci95_low": round(float(np.exp(mu_h - 1.96 * sd_h)), 4),
            "lambda_home_ci95_high": round(float(np.exp(mu_h + 1.96 * sd_h)), 4),
            "lambda_away_ci95_low": round(float(np.exp(mu_a - 1.96 * sd_a)), 4),
            "lambda_away_ci95_high": round(float(np.exp(mu_a + 1.96 * sd_a)), 4),
            "home_log_sd": round(sd_h, 4),
            "away_log_sd": round(sd_a, 4),
        }

        return prediction_from_score_matrix(
            home_team=home_team,
            away_team=away_team,
            lambda_home=expected_lam_h,
            lambda_away=expected_lam_a,
            matrix=matrix,
            model_name="bayesian_state_space",
            uncertainty=uncertainty,
        )

    def team_posteriors(self) -> list[dict[str, Any]]:
        """Return posterior means and 95% credible intervals for all teams."""
        rows = []
        for team, st in self.states_.items():
            atk_sd = float(np.sqrt(st.attack_var))
            dfn_sd = float(np.sqrt(st.defense_var))
            rows.append(
                {
                    "team": team,
                    "attack_mean": round(st.attack_mean, 4),
                    "attack_ci95": [round(st.attack_mean - 1.96 * atk_sd, 4), round(st.attack_mean + 1.96 * atk_sd, 4)],
                    "defense_mean": round(st.defense_mean, 4),
                    "defense_ci95": [round(st.defense_mean - 1.96 * dfn_sd, 4), round(st.defense_mean + 1.96 * dfn_sd, 4)],
                    "overall_mean": round(st.attack_mean + st.defense_mean, 4),
                }
            )
        return sorted(rows, key=lambda item: item["overall_mean"], reverse=True)
