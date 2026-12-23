from __future__ import annotations

import io
import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from football_hub.cli import main as cli_main
from football_hub.core.hardware import GPUInfo, HardwareProfile, HardwareTier
from football_hub.core.models import ModelCatalog
from football_hub.core.onboarding import LocalOllamaClient, OnboardingOrchestrator, PullProgress
from football_hub.core.security import SecurityValidationError


class _FakeHTTPResponse:
    def __init__(self, payload: bytes) -> None:
        self._buf = io.BytesIO(payload)

    def read(self) -> bytes:
        return self._buf.read()

    def __iter__(self):
        return iter(self._buf)

    def __enter__(self) -> _FakeHTTPResponse:
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._buf.close()


def _tier2_profile() -> HardwareProfile:
    return HardwareProfile(
        os_name="Linux",
        os_version="6.8",
        architecture="x86_64",
        cpu_model="Ryzen 7",
        cpu_cores_logical=12,
        ram_total_gb=16.0,
        ram_available_gb=12.0,
        disk_free_gb=40.0,
        gpus=(GPUInfo(name="RTX 4070", vendor="NVIDIA", vram_gb=12.0),),
    )


def _tier0_profile() -> HardwareProfile:
    return HardwareProfile(
        os_name="Windows",
        os_version="11",
        architecture="AMD64",
        cpu_model="i5",
        cpu_cores_logical=4,
        ram_total_gb=8.0,
        ram_available_gb=4.0,
        disk_free_gb=30.0,
        gpus=(),
    )


def test_model_catalog_loads_and_recommends_by_tier(tmp_path: Path) -> None:
    catalog = ModelCatalog.load()
    assert catalog.schema_version == "football_hub_model_catalog_v1"
    assert catalog.recommend_for_tier(HardwareTier.TIER_0) is None
    assert catalog.recommend_for_tier(HardwareTier.TIER_1) is not None
    assert catalog.recommend_for_tier(HardwareTier.TIER_2) is not None
    assert catalog.recommend_for_tier(HardwareTier.TIER_3) is not None

    empty_file = tmp_path / "empty.bin"
    empty_file.write_bytes(b"")
    spec = catalog.recommend_for_tier(HardwareTier.TIER_1)
    assert spec is not None
    assert ModelCatalog.verify_downloaded_artifact(empty_file, spec) is True


def test_ollama_client_rejects_remote_urls() -> None:
    with pytest.raises(SecurityValidationError):
        LocalOllamaClient("http://192.168.1.50:11434")


def test_onboarding_tier0_and_offline_graceful_degradation() -> None:
    def offline_opener(request: Any, timeout: float = 3.0) -> Any:
        raise urllib.error.URLError("connection refused")

    client = LocalOllamaClient(opener=offline_opener)
    orchestrator = OnboardingOrchestrator(ollama_client=client)

    plan_t0 = orchestrator.build_plan(profile=_tier0_profile())
    assert plan_t0.action_required == "configure_byok_or_bi_only"
    assert plan_t0.recommended_model is None
    assert len(plan_t0.cloud_fallbacks) >= 2

    plan_t2_offline = orchestrator.build_plan(profile=_tier2_profile())
    assert plan_t2_offline.action_required == "install_ollama"
    assert plan_t2_offline.ollama.reachable is False

    outcome = orchestrator.provision_local_model(profile=_tier2_profile())
    assert outcome.ready_for_local_ai is False
    assert outcome.fallback_mode == "byok_cloud_with_privacy_gate"


def test_onboarding_pull_progress_and_smoke_test() -> None:
    installed: list[str] = []

    def fake_opener(request: Any, timeout: float = 10.0) -> _FakeHTTPResponse:
        url = request.full_url
        if url.endswith("/api/version"):
            return _FakeHTTPResponse(json.dumps({"version": "0.6.1"}).encode("utf-8"))
        if url.endswith("/api/tags"):
            payload = {"models": [{"name": name} for name in installed]}
            return _FakeHTTPResponse(json.dumps(payload).encode("utf-8"))
        if url.endswith("/api/pull"):
            body = json.loads(request.data.decode("utf-8"))
            installed.append(body["name"])
            ndjson = "\n".join(
                [
                    json.dumps({"status": "pulling manifest"}),
                    json.dumps({"status": "downloading", "completed": 50, "total": 100}),
                    json.dumps({"status": "success", "completed": 100, "total": 100}),
                ]
            ).encode("utf-8")
            return _FakeHTTPResponse(ndjson)
        if url.endswith("/api/generate"):
            return _FakeHTTPResponse(json.dumps({"response": "OK"}).encode("utf-8"))
        raise AssertionError(f"Unexpected URL: {url}")

    client = LocalOllamaClient(opener=fake_opener)
    orchestrator = OnboardingOrchestrator(ollama_client=client)

    plan_before = orchestrator.build_plan(profile=_tier2_profile())
    assert plan_before.action_required == "pull_recommended_model"

    progress_events: list[PullProgress] = []
    outcome = orchestrator.provision_local_model(
        profile=_tier2_profile(),
        on_progress=progress_events.append,
    )
    assert outcome.ready_for_local_ai is True
    assert outcome.pulled is True
    assert outcome.smoke_test is not None
    assert outcome.smoke_test.ok is True
    assert progress_events[-1].percent == 100.0

    plan_after = orchestrator.build_plan(profile=_tier2_profile())
    assert plan_after.action_required == "ready"
    assert plan_after.recommended_mode == "local_ollama"


def test_cli_json_output(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = cli_main(["--json"])
    assert exit_code == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert "hardware" in parsed
    assert "assessment" in parsed
    assert "ollama" in parsed
