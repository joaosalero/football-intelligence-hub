"""Championship simulator using Quasi-Monte Carlo (Sobol), antithetic variates, and exact convolution."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
from scipy.stats import qmc

from .schemas import Fixture, MatchPrediction


class MatchPredictor(Protocol):
    def predict(self, home_team: str, away_team: str) -> MatchPrediction: ...


@dataclass(frozen=True)
class ExactPointsDistribution:
    """Exact discrete probability mass function of a team's final points via convolution."""

    team: str
    min_points: int
    pmf: tuple[float, ...]
    expected_points: float
    points_std: float

    def prob_at_least(self, target_points: int) -> float:
        offset = target_points - self.min_points
        if offset <= 0:
            return 1.0
        if offset >= len(self.pmf):
            return 0.0
        return float(sum(self.pmf[offset:]))

    def to_dict(self) -> dict[str, Any]:
        return {
            "team": self.team,
            "min_points": self.min_points,
            "expected_points": round(self.expected_points, 4),
            "points_std": round(self.points_std, 4),
            "distribution": {
                str(self.min_points + idx): round(prob, 6)
                for idx, prob in enumerate(self.pmf)
                if prob >= 1e-6
            },
        }


def exact_points_distribution(
    team: str,
    current_points: int,
    remaining_wdl_probs: list[tuple[float, float, float]],
) -> ExactPointsDistribution:
    """Compute exact final-points PMF using discrete polynomial convolution."""
    pmf = np.array([1.0], dtype=np.float64)
    for p_win, p_draw, p_loss in remaining_wdl_probs:
        kernel = np.array([p_loss, p_draw, 0.0, p_win], dtype=np.float64)
        total = float(np.sum(kernel))
        if total > 0:
            kernel /= total
        pmf = np.convolve(pmf, kernel)

    points_axis = np.arange(len(pmf), dtype=np.float64) + current_points
    expected = float(np.sum(points_axis * pmf))
    variance = float(np.sum(((points_axis - expected) ** 2) * pmf))
    return ExactPointsDistribution(
        team=team,
        min_points=current_points,
        pmf=tuple(float(v) for v in pmf),
        expected_points=expected,
        points_std=float(np.sqrt(max(0.0, variance))),
    )


def _next_power_of_two(n: int) -> int:
    value = max(2, int(n))
    return 1 << (value - 1).bit_length()


def _sample_uniforms_qmc(
    n_sims: int,
    n_dims: int,
    *,
    seed: int,
    use_antithetic: bool,
) -> np.ndarray:
    """Generate low-discrepancy Sobol uniforms with optional antithetic pairing."""
    if n_dims == 0:
        return np.empty((n_sims, 0), dtype=np.float64)

    if use_antithetic and n_sims >= 4:
        half = _next_power_of_two(max(2, n_sims // 2))
        sampler = qmc.Sobol(d=n_dims, scramble=True, seed=seed)
        u_half = sampler.random(half)
        u_anti = 1.0 - u_half
        combined = np.vstack([u_half, u_anti])
        return combined[:n_sims]

    n_pow2 = _next_power_of_two(n_sims)
    sampler = qmc.Sobol(d=n_dims, scramble=True, seed=seed)
    return sampler.random(n_pow2)[:n_sims]


def simulate_championship(
    *,
    current_table: dict[str, dict[str, int]],
    remaining_fixtures: list[Fixture],
    predictor: MatchPredictor,
    n_simulations: int = 2048,
    top_k: int = 4,
    relegation_spots: int = 4,
    seed: int = 42,
    use_antithetic: bool = True,
    fixture_overrides: dict[tuple[str, str], str] | None = None,
) -> dict[str, Any]:
    """Simulate remaining league fixtures with Quasi-Monte Carlo (Sobol) + antithetic variance reduction.

    Also cross-validates every team's simulated expected points against exact discrete convolution.
    """
    teams = sorted(
        set(current_table.keys())
        | {f.home_team for f in remaining_fixtures}
        | {f.away_team for f in remaining_fixtures}
    )
    if not teams:
        raise ValueError("Nenhum time informado para simulação de campeonato.")

    n_teams = len(teams)
    team_to_idx = {team: idx for idx, team in enumerate(teams)}
    overrides = fixture_overrides or {}

    base_points = np.array([int(current_table.get(t, {}).get("points", 0)) for t in teams], dtype=np.float64)
    base_gd = np.array([int(current_table.get(t, {}).get("goal_diff", 0)) for t in teams], dtype=np.float64)

    # Pre-compute match probabilities and exact convolution inputs
    fixture_probs: list[tuple[int, int, float, float, float, float]] = []
    team_exact_inputs: dict[str, list[tuple[float, float, float]]] = {t: [] for t in teams}

    for fix in remaining_fixtures:
        h_idx = team_to_idx[fix.home_team]
        a_idx = team_to_idx[fix.away_team]
        forced = overrides.get((fix.home_team, fix.away_team))
        if forced is not None:
            code = forced.strip().upper()
            if code == "H":
                ph, pd, pa, egd = 1.0, 0.0, 0.0, 1.5
            elif code == "D":
                ph, pd, pa, egd = 0.0, 1.0, 0.0, 0.0
            elif code == "A":
                ph, pd, pa, egd = 0.0, 0.0, 1.0, -1.5
            else:
                raise ValueError(f"Override inválido para {fix.home_team} x {fix.away_team}: {forced!r}")
        else:
            pred = predictor.predict(fix.home_team, fix.away_team)
            ph, pd, pa = pred.prob_home, pred.prob_draw, pred.prob_away
            egd = pred.expected_goal_diff

        fixture_probs.append((h_idx, a_idx, ph, pd, pa, egd))
        team_exact_inputs[fix.home_team].append((ph, pd, pa))
        team_exact_inputs[fix.away_team].append((pa, pd, ph))

    n_sims = _next_power_of_two(max(64, n_simulations))
    uniforms = _sample_uniforms_qmc(
        n_sims,
        len(fixture_probs),
        seed=seed,
        use_antithetic=use_antithetic,
    )

    sim_points = np.broadcast_to(base_points, (n_sims, n_teams)).copy()
    sim_gd = np.broadcast_to(base_gd, (n_sims, n_teams)).copy()

    for m_idx, (h_idx, a_idx, ph, pd, _pa, egd) in enumerate(fixture_probs):
        u = uniforms[:, m_idx]
        home_win = u < ph
        draw = (u >= ph) & (u < (ph + pd))
        away_win = ~(home_win | draw)

        sim_points[home_win, h_idx] += 3.0
        sim_points[draw, h_idx] += 1.0
        sim_points[draw, a_idx] += 1.0
        sim_points[away_win, a_idx] += 3.0

        # Deterministic GD tiebreak shift correlated with outcome & strength edge
        gd_win_h = max(1.0, 1.2 + 0.3 * max(0.0, egd))
        gd_win_a = max(1.0, 1.2 + 0.3 * max(0.0, -egd))
        sim_gd[home_win, h_idx] += gd_win_h
        sim_gd[home_win, a_idx] -= gd_win_h
        sim_gd[away_win, a_idx] += gd_win_a
        sim_gd[away_win, h_idx] -= gd_win_a

    # Rank teams in each simulation: primary points DESC, secondary GD DESC
    composite_score = sim_points * 1000.0 + sim_gd
    order = np.argsort(-composite_score, axis=1)
    ranks = np.empty_like(order)
    row_indices = np.arange(n_sims)[:, None]
    ranks[row_indices, order] = np.arange(1, n_teams + 1)[None, :]

    relegation_cutoff = max(1, n_teams - relegation_spots + 1)
    effective_top_k = min(top_k, n_teams)

    team_rows: list[dict[str, Any]] = []
    max_conv_error = 0.0
    for idx, team in enumerate(teams):
        pts_col = sim_points[:, idx]
        rank_col = ranks[:, idx]
        exact = exact_points_distribution(
            team=team,
            current_points=int(base_points[idx]),
            remaining_wdl_probs=team_exact_inputs[team],
        )
        sim_exp_pts = float(np.mean(pts_col))
        conv_err = abs(sim_exp_pts - exact.expected_points)
        max_conv_error = max(max_conv_error, conv_err)

        title_prob = float(np.mean(rank_col == 1))
        top_k_prob = float(np.mean(rank_col <= effective_top_k))
        releg_prob = float(np.mean(rank_col >= relegation_cutoff)) if relegation_spots > 0 else 0.0

        team_rows.append(
            {
                "team": team,
                "current_points": int(base_points[idx]),
                "expected_points": round(sim_exp_pts, 3),
                "exact_expected_points": round(exact.expected_points, 3),
                "points_std": round(float(np.std(pts_col)), 3),
                "title_prob": round(title_prob, 5),
                "top_k_prob": round(top_k_prob, 5),
                "relegation_prob": round(releg_prob, 5),
                "expected_position": round(float(np.mean(rank_col)), 3),
            }
        )

    team_rows.sort(key=lambda r: (-r["expected_points"], r["expected_position"], r["team"]))
    return {
        "n_simulations": n_sims,
        "method": "sobol_qmc_antithetic" if use_antithetic else "sobol_qmc",
        "remaining_fixtures": len(remaining_fixtures),
        "max_exact_convolution_error": round(max_conv_error, 5),
        "standings_forecast": team_rows,
    }


def simulate_what_if(
    *,
    current_table: dict[str, dict[str, int]],
    remaining_fixtures: list[Fixture],
    predictor: MatchPredictor,
    fixture_overrides: dict[tuple[str, str], str],
    n_simulations: int = 2048,
    top_k: int = 4,
    relegation_spots: int = 4,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare a hypothetical What-If scenario against the baseline championship forecast."""
    baseline = simulate_championship(
        current_table=current_table,
        remaining_fixtures=remaining_fixtures,
        predictor=predictor,
        n_simulations=n_simulations,
        top_k=top_k,
        relegation_spots=relegation_spots,
        seed=seed,
    )
    scenario = simulate_championship(
        current_table=current_table,
        remaining_fixtures=remaining_fixtures,
        predictor=predictor,
        n_simulations=n_simulations,
        top_k=top_k,
        relegation_spots=relegation_spots,
        seed=seed,
        fixture_overrides=fixture_overrides,
    )

    base_map = {row["team"]: row for row in baseline["standings_forecast"]}
    deltas: list[dict[str, Any]] = []
    for row in scenario["standings_forecast"]:
        ref = base_map[row["team"]]
        deltas.append(
            {
                "team": row["team"],
                "expected_points_delta": round(row["expected_points"] - ref["expected_points"], 3),
                "title_prob_delta": round(row["title_prob"] - ref["title_prob"], 5),
                "top_k_prob_delta": round(row["top_k_prob"] - ref["top_k_prob"], 5),
                "relegation_prob_delta": round(row["relegation_prob"] - ref["relegation_prob"], 5),
                "scenario_title_prob": row["title_prob"],
                "baseline_title_prob": ref["title_prob"],
            }
        )

    deltas.sort(key=lambda d: abs(d["title_prob_delta"]) + abs(d["expected_points_delta"]) * 0.05, reverse=True)
    return {
        "overrides": {f"{h} vs {a}": out for (h, a), out in fixture_overrides.items()},
        "baseline": baseline,
        "scenario": scenario,
        "deltas": deltas,
    }
