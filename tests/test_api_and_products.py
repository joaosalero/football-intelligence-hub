from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from football_hub.api import create_app
from football_hub.core.security import DEFAULT_TOKEN_HEADER, LocalTokenManager, PrivacyGate, SecretVault


def _build_client(tmp_path: Path) -> tuple[TestClient, str]:
    tokens = LocalTokenManager()
    vault = SecretVault(auto_detect_keyring=False)
    gate = PrivacyGate()
    app = create_app(
        token_manager=tokens,
        vault=vault,
        privacy_gate=gate,
        spa_dir=tmp_path,
    )
    return TestClient(app, base_url="http://127.0.0.1:8765"), tokens.token


def test_api_csrf_protection_and_health(tmp_path: Path) -> None:
    client, token = _build_client(tmp_path)

    # Health is reachable without token
    assert client.get("/api/health").json()["local_only"] is True

    # Protected route rejects missing token or bad origin
    assert client.get("/api/bi/leagues").status_code == 403
    assert client.get(
        "/api/bi/leagues",
        headers={DEFAULT_TOKEN_HEADER: token, "Origin": "https://evil.example"},
    ).status_code == 403

    # Valid token + loopback origin succeeds
    resp = client.get(
        "/api/bi/leagues",
        headers={DEFAULT_TOKEN_HEADER: token, "Origin": "http://127.0.0.1:8765"},
    )
    assert resp.status_code == 200
    assert len(resp.json()["leagues"]) == 3


def test_api_quant_bi_playground_vault_and_tactical(tmp_path: Path) -> None:
    client, token = _build_client(tmp_path)
    headers = {DEFAULT_TOKEN_HEADER: token}

    # Standings & ratings
    standings = client.get("/api/bi/standings/BRA", headers=headers)
    assert standings.status_code == 200
    teams = standings.json()["standings"]
    assert len(teams) == 16

    # Match prediction
    pred = client.post(
        "/api/bi/predict",
        headers=headers,
        json={"league": "BRA", "home_team": teams[0]["team"], "away_team": teams[1]["team"]},
    )
    assert pred.status_code == 200
    assert "dixon_coles" in pred.json()
    assert "bayesian_state_space" in pred.json()

    # QMC Championship Simulation
    sim = client.post(
        "/api/bi/simulate",
        headers=headers,
        json={"league": "BRA", "n_simulations": 256},
    )
    assert sim.status_code == 200
    assert sim.json()["method"] == "sobol_qmc_antithetic"

    # Team similarity PCA
    sim_pca = client.get("/api/bi/similarity/BRA", headers=headers)
    assert sim_pca.status_code == 200
    assert len(sim_pca.json()["pca"]["points"]) == 16

    # Walk-Forward Backtest
    bt = client.get("/api/bi/backtest/BRA", headers=headers)
    assert bt.status_code == 200
    assert bt.json()["evaluated_matches"] > 0

    # Playground Poisson & Kelly
    p_sb = client.post("/api/playground/poisson", headers=headers, json={"lambda_home": 1.8, "lambda_away": 1.0, "rho": -0.05})
    assert p_sb.status_code == 200
    assert len(p_sb.json()["home_goal_dist"]) == 9

    k_sb = client.post("/api/playground/kelly", headers=headers, json={"model_prob": 0.55, "market_odds": 2.1, "kelly_fraction": 0.25, "bankroll": 1000})
    assert k_sb.status_code == 200
    assert k_sb.json()["is_positive_ev"] is True

    # Vault set & forget
    v_set = client.post("/api/security/vault", headers=headers, json={"provider": "gemini", "api_key": "test-placeholder-0000"})
    assert v_set.status_code == 200
    assert "gemini" in v_set.json()["configured_providers"]

    # Tactical endpoint triggers HTTP 428 Privacy Gate for unconfirmed cloud egress
    t_428 = client.post(
        "/api/tactical/analyze",
        headers=headers,
        json={
            "question": "Analise as chances criadas na partida.",
            "provider": "gemini",
            "user_confirmed_egress": False,
        },
    )
    assert t_428.status_code == 428
    assert t_428.json()["detail"]["code"] == "privacy_gate_confirmation_required"

    # Deterministic Layer 2 runs offline with HTTP 200
    t_ok = client.post(
        "/api/tactical/analyze",
        headers=headers,
        json={
            "question": "Analise as chances criadas na partida.",
            "provider": "deterministic",
            "shot_events": [
                {"event_id": "1", "team": "Flamengo", "player": "Pedro", "minute": 10, "x": 110.0, "y": 40.0, "statsbomb_xg": 0.4, "is_goal": True, "outcome": "Goal"}
            ],
        },
    )
    assert t_ok.status_code == 200
    assert t_ok.json()["human_review_required"] is True

    v_del = client.delete("/api/security/vault/gemini", headers=headers)
    assert v_del.status_code == 200
    assert v_del.json()["removed"] is True
