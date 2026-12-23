from __future__ import annotations

import os
import stat
import time
from pathlib import Path

import pytest

from football_hub.core.security import (
    LocalTokenManager,
    PrivacyDisclosure,
    PrivacyGate,
    PrivacyGateError,
    RetentionPolicy,
    SecretVault,
    SecurityValidationError,
    compute_sha256,
    ensure_private_dir,
    purge_expired_media,
    safe_video_name,
    sanitize_path,
    set_private_file_permissions,
    valid_job_id,
    validate_localhost_url,
    validated_prompt,
    verify_sha256,
)


class _FakeKeyring:
    def __init__(self, *, fail_on_write: bool = False) -> None:
        self._store: dict[tuple[str, str], str] = {}
        self.fail_on_write = fail_on_write

    def get_password(self, service_name: str, username: str) -> str | None:
        return self._store.get((service_name, username))

    def set_password(self, service_name: str, username: str, password: str) -> None:
        if self.fail_on_write:
            raise RuntimeError("keyring locked")
        self._store[(service_name, username)] = password

    def delete_password(self, service_name: str, username: str) -> None:
        self._store.pop((service_name, username), None)


def test_local_token_manager_lifecycle_and_origin_checks() -> None:
    mgr = LocalTokenManager()
    original = mgr.token
    assert len(original) >= 32
    assert mgr.verify(original)
    assert not mgr.verify("wrong-token")
    assert mgr.verify_request(token=original, origin="http://127.0.0.1:8000")
    assert mgr.verify_request(token=original, origin="http://localhost:5173")
    assert not mgr.verify_request(token=original, origin="https://evil.example")
    assert original not in repr(mgr)

    rotated = mgr.rotate()
    assert rotated != original
    assert not mgr.verify(original)
    assert mgr.verify(rotated)

    with pytest.raises(SecurityValidationError):
        mgr.require("invalid")


def test_validators_path_sanitization_and_sha256(tmp_path: Path) -> None:
    assert safe_video_name("../../match final (1).MP4") == "match_final_1_.MP4"
    with pytest.raises(SecurityValidationError):
        safe_video_name("malware.exe")

    assert validated_prompt("Analise a linha defensiva no segundo tempo") == (
        "Analise a linha defensiva no segundo tempo"
    )
    with pytest.raises(SecurityValidationError):
        validated_prompt("curto")
    with pytest.raises(SecurityValidationError):
        validated_prompt("texto com\x00nulo aqui dentro")

    base = ensure_private_dir(tmp_path / "workspace")
    inside = base / "clip.mp4"
    inside.write_bytes(b"football-video-bytes")
    set_private_file_permissions(inside)

    if os.name == "posix":
        assert stat.S_IMODE(base.stat().st_mode) == 0o700
        assert stat.S_IMODE(inside.stat().st_mode) == 0o600

    assert sanitize_path("clip.mp4", base_dir=base, must_exist=True) == inside.resolve()
    with pytest.raises(SecurityValidationError):
        sanitize_path("../outside.mp4", base_dir=base)

    digest = compute_sha256(inside)
    assert verify_sha256(inside, digest)
    assert not verify_sha256(inside, "0" * 64)
    with pytest.raises(SecurityValidationError):
        verify_sha256(inside, "not-a-sha256")

    assert validate_localhost_url("http://127.0.0.1:11434") == "http://127.0.0.1:11434"
    assert validate_localhost_url("http://localhost:8000") == "http://localhost:8000"
    with pytest.raises(SecurityValidationError):
        validate_localhost_url("https://example.com/api")


def test_secret_vault_os_keyring_and_memory_fallback() -> None:
    fake = _FakeKeyring()
    vault = SecretVault(keyring_backend=fake)
    assert vault.uses_os_keyring

    status = vault.set_key("gemini", "AIzaSyExampleKey123456")
    assert status.backend == "os_keyring"
    assert status.persistent is True
    assert "gemini" in status.configured_providers
    assert vault.get_key("gemini") == "AIzaSyExampleKey123456"
    assert "AIzaSyExampleKey123456" not in repr(vault)

    assert vault.forget_key("gemini") is True
    assert vault.get_key("gemini") is None

    # Fallback to memory-only when keyring fails on write
    failing = _FakeKeyring(fail_on_write=True)
    mem_vault = SecretVault(keyring_backend=failing)
    fallback_status = mem_vault.set_key("openai", "sk-test-1234567890")
    assert fallback_status.backend == "memory_only"
    assert fallback_status.persistent is False
    assert mem_vault.has_key("openai")
    assert mem_vault.forget_all() >= 1
    assert not mem_vault.has_key("openai")

    with pytest.raises(SecurityValidationError):
        mem_vault.set_key("bad provider!", "sk-test-1234567890")
    with pytest.raises(SecurityValidationError):
        mem_vault.set_key("openai", "short")


def test_privacy_gate_consent_and_raw_video_block() -> None:
    gate = PrivacyGate()
    disclosure = PrivacyDisclosure(
        destination="Google Gemini API",
        endpoint_host="generativelanguage.googleapis.com",
        data_categories=("aggregated_tactical_metrics", "user_prompt"),
        estimated_bytes=4096,
        raw_video_leaves_machine=False,
    )

    # Blocked without confirmation
    with pytest.raises(PrivacyGateError) as exc_info:
        gate.require_authorization(disclosure, user_confirmed=False)
    assert exc_info.value.decision.requires_user_confirmation is True

    # Allowed when explicitly confirmed
    allowed = gate.require_authorization(disclosure, user_confirmed=True)
    assert allowed.allowed is True

    # Session consent allows repeated matching calls
    gate.grant_session_consent(disclosure)
    assert gate.evaluate(disclosure, user_confirmed=False).allowed is True

    # Raw video egress is ALWAYS forbidden
    raw_video = PrivacyDisclosure(
        destination="External API",
        endpoint_host="api.example.com",
        data_categories=("raw_video",),
        estimated_bytes=500_000_000,
        raw_video_leaves_machine=True,
    )
    assert gate.evaluate(raw_video, user_confirmed=True).allowed is False
    with pytest.raises(PrivacyGateError):
        gate.grant_session_consent(raw_video)

    assert len(gate.audit_log()) >= 3


def test_retention_purge_only_removes_expired_valid_jobs(tmp_path: Path) -> None:
    uploads = tmp_path / "uploads"
    jobs = tmp_path / "jobs"
    uploads.mkdir()
    jobs.mkdir()

    expired_id = "a" * 32
    active_id = "b" * 32
    recent_id = "c" * 32
    assert valid_job_id(expired_id)

    for jid in (expired_id, active_id, recent_id):
        (uploads / jid).mkdir()
        (jobs / f"{jid}.json").write_text("{}", encoding="utf-8")

    # Non-job folder must never be deleted
    unrelated = uploads / "keep_me"
    unrelated.mkdir()

    now = time.time()
    old_ts = now - (48 * 3600)
    os.utime(uploads / expired_id, (old_ts, old_ts))
    os.utime(uploads / active_id, (old_ts, old_ts))
    os.utime(unrelated, (old_ts, old_ts))
    os.utime(jobs / f"{expired_id}.json", (old_ts, old_ts))

    policy = RetentionPolicy(upload_retention_hours=24, job_retention_hours=24)
    report = purge_expired_media(
        upload_root=uploads,
        job_root=jobs,
        policy=policy,
        active_job_ids={active_id},
        now=now,
    )

    assert report.uploads_removed == 1
    assert report.jobs_removed == 1
    assert not (uploads / expired_id).exists()
    assert (uploads / active_id).exists()
    assert (uploads / recent_id).exists()
    assert unrelated.exists()
