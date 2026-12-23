"""Ephemeral local anti-CSRF token manager for FastAPI routes."""

from __future__ import annotations

import hmac
import os
import secrets
import threading
from urllib.parse import urlparse

from .validators import LOCALHOST_HOSTS, SecurityValidationError, validated_upload_token


DEFAULT_TOKEN_HEADER = "X-Football-Hub-Token"
LEGACY_TOKEN_HEADER = "X-Upload-Token"


class LocalTokenManager:
    """Manages an ephemeral per-process local token and loopback origin checks.

    Prevents cross-site request forgery (CSRF) against 127.0.0.1 FastAPI endpoints.
    """

    def __init__(self, initial_token: str | None = None) -> None:
        self._lock = threading.Lock()
        if initial_token is not None:
            self._token = validated_upload_token(initial_token)
        else:
            env_token = (
                os.getenv("FOOTBALL_HUB_TOKEN", "").strip()
                or os.getenv("FOOTBALL_UPLOAD_TOKEN", "").strip()
            )
            self._token = (
                validated_upload_token(env_token)
                if env_token
                else secrets.token_urlsafe(32)
            )

    @property
    def token(self) -> str:
        with self._lock:
            return self._token

    def verify(self, supplied: str | None) -> bool:
        """Constant-time verification of a supplied request token."""
        if not supplied:
            return False
        with self._lock:
            expected = self._token
        return hmac.compare_digest(supplied.strip(), expected)

    def require(self, supplied: str | None) -> None:
        """Raise SecurityValidationError if token is missing or invalid."""
        if not self.verify(supplied):
            raise SecurityValidationError("Acesso local não autorizado: token anti-CSRF inválido.")

    def rotate(self) -> str:
        """Rotate to a fresh cryptographically random ephemeral token."""
        fresh = secrets.token_urlsafe(32)
        with self._lock:
            self._token = fresh
        return fresh

    @staticmethod
    def is_allowed_origin(origin: str | None) -> bool:
        """Verify that an HTTP Origin header (if present) points strictly to loopback."""
        if not origin:
            return True
        parsed = urlparse(origin.strip())
        if parsed.scheme not in {"http", "https"}:
            return False
        return (parsed.hostname or "").lower() in LOCALHOST_HOSTS

    def verify_request(
        self,
        *,
        token: str | None,
        origin: str | None = None,
    ) -> bool:
        """Verify both loopback Origin and ephemeral anti-CSRF token."""
        return self.is_allowed_origin(origin) and self.verify(token)

    def __repr__(self) -> str:
        return "LocalTokenManager(token=<redacted>)"
