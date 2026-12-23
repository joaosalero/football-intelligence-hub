"""Input validation, path sanitization, SHA-256 verification, and file permissions."""

from __future__ import annotations

import hashlib
import hmac
import os
import re
from pathlib import Path
from urllib.parse import urlparse


ALLOWED_VIDEO_EXTENSIONS: frozenset[str] = frozenset({".mp4", ".mkv", ".mov", ".webm", ".avi", ".m4v"})
SAFE_FILENAME_RE = re.compile(r"[^A-Za-z0-9._-]+")
JOB_ID_RE = re.compile(r"^[a-f0-9]{32}$")
UPLOAD_TOKEN_RE = re.compile(r"^[A-Za-z0-9_-]{32,128}$")
SHA256_HEX_RE = re.compile(r"^[a-fA-F0-9]{64}$")
LOCALHOST_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
HASH_CHUNK_BYTES = 1024 * 1024


class SecurityValidationError(ValueError):
    """Raised when untrusted input fails security validation."""


def safe_video_name(filename: str) -> str:
    """Sanitize a video filename and enforce allowed video extensions."""
    name = Path(filename or "").name
    cleaned = SAFE_FILENAME_RE.sub("_", name).strip("._")
    if not cleaned:
        raise SecurityValidationError("Nome de arquivo inválido.")
    extension = Path(cleaned).suffix.lower()
    if extension not in ALLOWED_VIDEO_EXTENSIONS:
        raise SecurityValidationError(f"Formato não permitido: {extension or 'sem extensão'}.")
    return cleaned[:180]


def validated_prompt(prompt: str, max_chars: int = 4000) -> str:
    """Normalize and validate user prompt text."""
    raw = prompt or ""
    if any(ord(ch) < 32 and ch not in ("\n", "\r", "\t") for ch in raw):
        raise SecurityValidationError("O pedido contém caracteres de controle.")
    cleaned = " ".join(raw.split())
    if len(cleaned) < 10:
        raise SecurityValidationError("Descreva com mais detalhes o que deve ser analisado.")
    if len(cleaned) > max_chars:
        raise SecurityValidationError(f"O pedido deve ter no máximo {max_chars} caracteres.")
    return cleaned


def validated_max_bytes(value: str | int, default: int = 20 * 1024**3) -> int:
    """Parse and clamp a byte limit between 1 MiB and 100 GiB."""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if 1024**2 <= parsed <= 100 * 1024**3 else default


def validated_retention_hours(value: str | int, default: int, *, maximum: int = 24 * 365) -> int:
    """Parse and clamp retention TTL in hours."""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if 1 <= parsed <= maximum else default


def authorized_upload(supplied: str, expected: str) -> bool:
    """Constant-time token comparison."""
    return bool(supplied and expected) and hmac.compare_digest(supplied, expected)


def valid_job_id(value: str) -> bool:
    """Return True if value is a strict 32-char lowercase hex job identifier."""
    return bool(JOB_ID_RE.fullmatch(value or ""))


def validated_upload_token(value: str) -> str:
    """Validate an externally supplied local access token."""
    token = (value or "").strip()
    if not UPLOAD_TOKEN_RE.fullmatch(token):
        raise SecurityValidationError(
            "FOOTBALL_UPLOAD_TOKEN must contain 32-128 URL-safe characters."
        )
    return token


def sanitize_path(
    target: str | Path,
    *,
    base_dir: str | Path,
    must_exist: bool = False,
) -> Path:
    """Resolve a path and guarantee it remains strictly inside base_dir.

    Prevents path traversal (..) and symlink escapes outside the workspace root.
    """
    if not target or "\x00" in str(target):
        raise SecurityValidationError("Caminho inválido.")

    resolved_base = Path(base_dir).expanduser().resolve()
    candidate = Path(target)
    if not candidate.is_absolute():
        candidate = resolved_base / candidate
    resolved_target = candidate.expanduser().resolve()

    if not resolved_target.is_relative_to(resolved_base):
        raise SecurityValidationError("Acesso negado: caminho fora do diretório autorizado.")
    if must_exist and not resolved_target.exists():
        raise SecurityValidationError(f"Arquivo ou diretório não encontrado: {resolved_target.name}")
    return resolved_target


def compute_sha256(file_path: str | Path) -> str:
    """Compute SHA-256 hex digest of a file using bounded memory chunks."""
    path = Path(file_path)
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(HASH_CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(file_path: str | Path, expected_sha256: str) -> bool:
    """Verify file integrity against an expected SHA-256 hex digest."""
    expected = (expected_sha256 or "").strip().lower()
    if not SHA256_HEX_RE.fullmatch(expected):
        raise SecurityValidationError("Hash SHA-256 esperado é inválido.")
    actual = compute_sha256(file_path).lower()
    return hmac.compare_digest(actual, expected)


def validate_localhost_url(url: str) -> str:
    """Validate that a local service URL targets loopback only (anti-SSRF)."""
    cleaned = (url or "").strip()
    parsed = urlparse(cleaned)
    if parsed.scheme not in {"http", "https"}:
        raise SecurityValidationError("URL local deve usar esquema http ou https.")
    host = (parsed.hostname or "").lower()
    if host not in LOCALHOST_HOSTS:
        raise SecurityValidationError(
            f"Host não permitido para serviço local: {host or 'vazio'}. Apenas loopback (127.0.0.1/localhost)."
        )
    return cleaned


def ensure_private_dir(path: str | Path) -> Path:
    """Create a directory with owner-only permissions (0700 on POSIX)."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    if os.name == "posix":
        try:
            target.chmod(0o700)
        except OSError:
            pass
    return target


def set_private_file_permissions(path: str | Path) -> Path:
    """Restrict a file to owner read/write only (0600 on POSIX)."""
    target = Path(path)
    if os.name == "posix" and target.exists():
        try:
            target.chmod(0o600)
        except OSError:
            pass
    return target
