"""Security & Privacy by Design primitives for Football Intelligence Hub."""

from __future__ import annotations

from .privacy_gate import EgressDecision, PrivacyDisclosure, PrivacyGate, PrivacyGateError
from .retention import RetentionPolicy, RetentionReport, purge_expired_media
from .tokens import DEFAULT_TOKEN_HEADER, LEGACY_TOKEN_HEADER, LocalTokenManager
from .validators import (
    ALLOWED_VIDEO_EXTENSIONS,
    LOCALHOST_HOSTS,
    SecurityValidationError,
    authorized_upload,
    compute_sha256,
    ensure_private_dir,
    safe_video_name,
    sanitize_path,
    set_private_file_permissions,
    valid_job_id,
    validate_localhost_url,
    validated_max_bytes,
    validated_prompt,
    validated_retention_hours,
    validated_upload_token,
    verify_sha256,
)
from .vault import KNOWN_PROVIDERS, SERVICE_NAME, SecretVault, VaultStatus

__all__ = [
    "ALLOWED_VIDEO_EXTENSIONS",
    "DEFAULT_TOKEN_HEADER",
    "KNOWN_PROVIDERS",
    "LEGACY_TOKEN_HEADER",
    "LOCALHOST_HOSTS",
    "SERVICE_NAME",
    "EgressDecision",
    "LocalTokenManager",
    "PrivacyDisclosure",
    "PrivacyGate",
    "PrivacyGateError",
    "RetentionPolicy",
    "RetentionReport",
    "SecretVault",
    "SecurityValidationError",
    "VaultStatus",
    "authorized_upload",
    "compute_sha256",
    "ensure_private_dir",
    "purge_expired_media",
    "safe_video_name",
    "sanitize_path",
    "set_private_file_permissions",
    "valid_job_id",
    "validate_localhost_url",
    "validated_max_bytes",
    "validated_prompt",
    "validated_retention_hours",
    "validated_upload_token",
    "verify_sha256",
]
