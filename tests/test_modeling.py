from __future__ import annotations

from datetime import date, timedelta

import numpy as np
import pytest

from football_hub.core.modeling import (
    BayesianStateSpaceModel,
    DixonColesModel,
    Fixture,
    MatchInput,
    TeamSimilarityEngine,
    brier_score_multiclass,
    evaluate_match_value,
    exact_points_distribution,
    log_loss_multiclass,
    ranked_probability_score,
    simulate_championship,
    simulate_what_if,
    walk_forward_backtest,
)


def _synthetic_league_matches(n_cycles: int = 3, seed: int = 123) -> list[MatchInput]:
    """Generate a deterministic 6-team league with known true attack/defense strengths."""
    rng = np.random.default_rng(seed)
    teams = ["Titan FC", "Alpha Utd", "MidCity", "Balanced FC", "Underdog", "Bottom FC"]
    true_atk = {"Titan FC": 0.65, "Alpha Utd": 0.35, "MidCity": 0.05, "Balanced FC": -0.05, "Underdog": -0.40, "Bottom FC": -0.60}
    true_def = {"Titan FC": 0.55, "Alpha Utd": 0.30, "MidCity": 0.05, "Balanced FC": -0.05, "Underdog": -0.35, "Bottom FC": -0.50}

    matches: list[MatchInput] = []
    start = date(2024, 8, 1)
    day_offset = 0
    for _ in range(n_cycles):
        for h in teams:
            for a in teams:
                if h == a:
                    continue
                lam_h = float(np.exp(0.20 + 0.25 + true_atk[h] - true_def[a]))
                lam_a = float(np.exp(0.20 + true_atk[a] - true_def[h]))
                hg = int(rng.poisson(lam_h))
                ag = int(rng.poisson(lam_a))
                matches.append(
                    MatchInput(
                        match_date=(start + timedelta(days=day_offset)).isoformat(),
                        home_team=h,
                        away_team=a,
                        home_goals=hg,
                        away_goals=ag,
                        odds_home=2.10,
                        odds_draw=3.40,
                        odds_away=3.60,
                    )
                )
                day_offset += 1
    return matches


def test_dixon_coles_and_bayesian_state_space_fit_and_predict() -> None:
    matches = _synthetic_league_matches(n_cycles=3, seed=7)

    dc = DixonColesModel(xi=0.001, l2_reg=0.05).fit(matches)
    ratings = dc.team_ratings()
    assert ratings[0]["team"] == "Titan FC"
    assert ratings[-1]["team"] == "Bottom FC"

    pred_dc = dc.predict("Titan FC", "Bottom FC")
    assert abs((pred_dc.prob_home + pred_dc.prob_draw + pred_dc.prob_away) - 1.0) < 1e-6
    assert pred_dc.prob_home > 0.70
    assert pred_dc.lambda_home > pred_dc.lambda_away

    bss = BayesianStateSpaceModel().fit(matches)
    posteriors = bss.team_posteriors()
    assert posteriors[0]["team"] in {"Titan FC", "Alpha Utd"}

    pred_bss = bss.predict("Titan FC", "Bottom FC")
    assert abs((pred_bss.prob_home + pred_bss.prob_draw + pred_bss.prob_away) - 1.0) < 1e-6
    assert pred_bss.prob_home > 0.65
    assert pred_bss.uncertainty is not None
    assert pred_bss.uncertainty["lambda_home_ci95_low"] < pred_bss.lambda_home < pred_bss.uncertainty["lambda_home_ci95_high"]

    # Unseen team should carry higher posterior uncertainty than an observed team
    pred_unseen = bss.predict("Brand New FC", "Bottom FC")
    assert pred_unseen.uncertainty is not None
    assert pred_unseen.uncertainty["home_log_sd"] > pred_bss.uncertainty["home_log_sd"]


def test_exact_convolution_qmc_simulator_and_what_if() -> None:
    # Exact convolution analytical sanity check
    dist = exact_points_distribution(
        team="Titan FC",
        current_points=50,
        remaining_wdl_probs=[(0.6, 0.2, 0.2), (0.5, 0.3, 0.2)],
    )
    assert abs(sum(dist.pmf) - 1.0) < 1e-9
    expected_analytical = 50 + (3 * 0.6 + 1 * 0.2) + (3 * 0.5 + 1 * 0.3)
    assert abs(dist.expected_points - expected_analytical) < 1e-9

    matches = _synthetic_league_matches(n_cycles=2, seed=42)
    dc = DixonColesModel().fit(matches)

    current_table = {
        "Titan FC": {"points": 40, "goal_diff": 20},
        "Alpha Utd": {"points": 38, "goal_diff": 14},
        "MidCity": {"points": 28, "goal_diff": 2},
        "Bottom FC": {"points": 15, "goal_diff": -18},
    }
    fixtures = [
        Fixture(home_team="Alpha Utd", away_team="Titan FC", match_date="2025-05-01"),
        Fixture(home_team="MidCity", away_team="Bottom FC", match_date="2025-05-01"),
        Fixture(home_team="Titan FC", away_team="MidCity", match_date="2025-05-08"),
        Fixture(home_team="Bottom FC", away_team="Alpha Utd", match_date="2025-05-08"),
    ]

    sim = simulate_championship(
        current_table=current_table,
        remaining_fixtures=fixtures,
        predictor=dc,
        n_simulations=2048,
        top_k=2,
        relegation_spots=1,
        seed=42,
    )
    assert sim["method"] == "sobol_qmc_antithetic"
    # QMC Sobol + antithetic variates should match exact convolution within tiny tolerance
    assert sim["max_exact_convolution_error"] < 0.05
    title_sum = sum(row["title_prob"] for row in sim["standings_forecast"])
    assert abs(title_sum - 1.0) < 1e-4

    # What-If: force Alpha Utd to beat Titan FC
    what_if = simulate_what_if(
        current_table=current_table,
        remaining_fixtures=fixtures,
        predictor=dc,
        fixture_overrides={("Alpha Utd", "Titan FC"): "H"},
        n_simulations=2048,
        top_k=2,
        relegation_spots=1,
        seed=42,
    )
    deltas = {row["team"]: row for row in what_if["deltas"]}
    assert deltas["Alpha Utd"]["title_prob_delta"] > 0.0
    assert deltas["Titan FC"]["title_prob_delta"] < 0.0
    assert deltas["Alpha Utd"]["expected_points_delta"] > 0.0


def test_walk_forward_backtest_metrics_and_calibration() -> None:
    # Scoring rules sanity checks
    assert ranked_probability_score((1.0, 0.0, 0.0), "H") == pytest.approx(0.0)
    assert ranked_probability_score((0.0, 0.0, 1.0), "H") == pytest.approx(1.0)
    assert brier_score_multiclass((1.0, 0.0, 0.0), "H") == pytest.approx(0.0)
    assert log_loss_multiclass((0.5, 0.25, 0.25), "H") == pytest.approx(np.log(2.0))

    matches = _synthetic_league_matches(n_cycles=3, seed=99)
    report_bss = walk_forward_backtest(
        matches,
        model_factory=BayesianStateSpaceModel,
        min_train_matches=30,
        retrain_every=10,
    )
    assert report_bss.evaluated_matches == len(matches) - 30
    assert 0.0 < report_bss.mean_rps < 0.222  # Beats uniform 1/3 baseline!
    assert 0.0 <= report_bss.calibration_ece <= 1.0
    assert report_bss.market_baseline_rps is not None


def test_value_betting_ev_and_fractional_kelly() -> None:
    matches = _synthetic_league_matches(n_cycles=2, seed=11)
    dc = DixonColesModel().fit(matches)
    pred = dc.predict("Titan FC", "Bottom FC")

    # Generous home odd -> clear +EV with capped quarter-Kelly
    result = evaluate_match_value(
        pred,
        odds_home=2.50,
        odds_draw=4.00,
        odds_away=6.00,
        kelly_fraction=0.25,
        max_stake_fraction=0.05,
    )
    home_val = next(o for o in result["outcomes"] if o["outcome"] == "H")
    away_val = next(o for o in result["outcomes"] if o["outcome"] == "A")
    assert home_val["is_positive_ev"] is True
    assert 0.0 < home_val["fractional_kelly_stake"] <= 0.05
    assert away_val["is_positive_ev"] is False
    assert away_val["fractional_kelly_stake"] == 0.0
    assert result["best_value_outcome"] == "H"


def test_team_similarity_pca_and_cosine() -> None:
    rows = [
        {"team": "Attack A", "home_gf_per_match": 2.4, "home_ga_per_match": 0.8, "away_gf_per_match": 1.9, "away_ga_per_match": 1.0, "gf_per_match": 2.15, "ga_per_match": 0.9, "win_rate": 0.75},
        {"team": "Attack B", "home_gf_per_match": 2.3, "home_ga_per_match": 0.9, "away_gf_per_match": 1.8, "away_ga_per_match": 1.0, "gf_per_match": 2.05, "ga_per_match": 0.95, "win_rate": 0.72},
        {"team": "Defense C", "home_gf_per_match": 0.9, "home_ga_per_match": 1.7, "away_gf_per_match": 0.7, "away_ga_per_match": 2.0, "gf_per_match": 0.80, "ga_per_match": 1.85, "win_rate": 0.22},
        {"team": "Defense D", "home_gf_per_match": 1.0, "home_ga_per_match": 1.6, "away_gf_per_match": 0.8, "away_ga_per_match": 1.9, "gf_per_match": 0.90, "ga_per_match": 1.75, "win_rate": 0.25},
    ]
    engine = TeamSimilarityEngine().fit(rows, n_components=2)
    similar = engine.find_similar("Attack A", top_k=2)
    assert similar[0]["team"] == "Attack B"
    assert similar[0]["cosine_similarity"] > 0.95

    proj = engine.pca_projection()
    assert len(proj["points"]) == 4
    assert sum(proj["explained_variance_ratio"]) <= 1.0001
