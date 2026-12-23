from __future__ import annotations

import io
import json
from typing import Any

import pytest

from football_hub.core.security import PrivacyGate, PrivacyGateError, SecretVault
from football_hub.products.tactical_video import (
    HybridTacticalAnalyst,
    analyze_cv_tracks,
    analyze_shot_events,
    create_ai_provider,
)


class _FakeHTTP:
    def __init__(self, payload: dict[str, Any]) -> None:
        self._buf = io.BytesIO(json.dumps(payload).encode("utf-8"))

    def read(self) -> bytes:
        return self._buf.read()

    def __enter__(self) -> _FakeHTTP:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._buf.close()


SAMPLE_SHOTS = [
    {"event_id": "s1", "team": "Flamengo", "player": "Pedro", "minute": 15, "x": 110.0, "y": 40.0, "statsbomb_xg": 0.42, "is_goal": True, "outcome": "Goal"},
    {"event_id": "s2", "team": "Flamengo", "player": "Gerson", "minute": 40, "x": 96.0, "y": 30.0, "statsbomb_xg": 0.08, "is_goal": False, "outcome": "Off T"},
    {"event_id": "s3", "team": "Palmeiras", "player": "Estevao", "minute": 68, "x": 108.0, "y": 45.0, "statsbomb_xg": 0.35, "is_goal": False, "outcome": "Saved"},
]

SAMPLE_TRACKS = [
    {
        "frame_index": 0,
        "timestamp_s": 0.0,
        "players": [
            {"track_id": 1, "team_cluster": "team_a", "pitch_x": 75.0, "pitch_y": 25.0},
            {"track_id": 2, "team_cluster": "team_a", "pitch_x": 85.0, "pitch_y": 45.0},
            {"track_id": 3, "team_cluster": "team_b", "pitch_x": 30.0, "pitch_y": 30.0},
        ],
    }
]


def test_layer2_deterministic_analytics() -> None:
    xg = analyze_shot_events(SAMPLE_SHOTS)
    assert xg["total_shots"] == 3
    assert xg["teams"]["Flamengo"]["goals"] == 1
    assert xg["teams"]["Flamengo"]["total_xg"] == 0.5
    assert xg["teams"]["Flamengo"]["big_chances_xg_ge_030"] == 1
    assert xg["top_danger_events"][0]["event_id"] == "s1"

    spatial = analyze_cv_tracks(SAMPLE_TRACKS)
    assert spatial["frames_analyzed"] == 1
    assert spatial["teams"]["team_a"]["avg_line_height_m"] == 80.0
    assert spatial["teams"]["team_a"]["final_third_presence_pct"] == 100.0


def test_layer3_ollama_tool_use_loop() -> None:
    call_count = 0

    def fake_ollama(request: Any, timeout: float = 90.0) -> _FakeHTTP:
        nonlocal call_count
        call_count += 1
        if call_count == 1:
            return _FakeHTTP(
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"function": {"name": "get_xg_and_shot_summary", "arguments": {}}}],
                    }
                }
            )
        return _FakeHTTP(
            {
                "message": {
                    "role": "assistant",
                    "content": "Com base nas métricas validadas, o Flamengo somou 0.50 xG com 1 gol.",
                }
            }
        )

    vault = SecretVault(auto_detect_keyring=False)
    gate = PrivacyGate()
    provider = create_ai_provider("ollama", vault=vault, privacy_gate=gate, opener=fake_ollama)
    analyst = HybridTacticalAnalyst(provider=provider)

    result = analyst.analyze(
        question="Compare a qualidade das chances criadas pelas equipes.",
        shot_events=SAMPLE_SHOTS,
        cv_tracks=SAMPLE_TRACKS,
    )
    assert result.is_local is True
    assert result.human_review_required is True
    assert "get_xg_and_shot_summary" in result.tool_calls_executed
    assert "0.50 xG" in result.narrative


def test_gemini_and_openai_enforce_privacy_gate() -> None:
    vault = SecretVault(auto_detect_keyring=False)
    vault.set_key("gemini", "test-placeholder-0001")
    vault.set_key("openai", "test-placeholder-0002")
    gate = PrivacyGate()

    gemini = create_ai_provider(
        "gemini",
        vault=vault,
        privacy_gate=gate,
        opener=lambda req, timeout=60.0: _FakeHTTP(
            {"candidates": [{"content": {"parts": [{"text": "Resumo validado Gemini."}]}}]}
        ),
    )
    analyst_gem = HybridTacticalAnalyst(provider=gemini)

    # Without user confirmation -> PrivacyGateError
    with pytest.raises(PrivacyGateError):
        analyst_gem.analyze(
            question="Analise as grandes chances criadas na partida.",
            shot_events=SAMPLE_SHOTS,
            user_confirmed_egress=False,
        )

    # With explicit user confirmation -> succeeds with disclosure
    ok_gem = analyst_gem.analyze(
        question="Analise as grandes chances criadas na partida.",
        shot_events=SAMPLE_SHOTS,
        user_confirmed_egress=True,
    )
    assert ok_gem.is_local is False
    assert ok_gem.privacy_disclosure is not None
    assert ok_gem.privacy_disclosure["raw_video_leaves_machine"] is False

    # OpenAI with confirmation
    openai_prov = create_ai_provider(
        "openai",
        vault=vault,
        privacy_gate=gate,
        opener=lambda req, timeout=60.0: _FakeHTTP(
            {"choices": [{"message": {"content": "Resumo validado OpenAI."}}]}
        ),
    )
    ok_oai = HybridTacticalAnalyst(provider=openai_prov).analyze(
        question="Analise as grandes chances criadas na partida.",
        shot_events=SAMPLE_SHOTS,
        user_confirmed_egress=True,
    )
    assert "OpenAI" in ok_oai.narrative
