"""BYOK secret vault backed by native OS keyring with memory-only fallback."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import Any, Protocol

from .validators import SecurityValidationError


SERVICE_NAME = "football-intelligence-hub"
PROVIDER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,31}$")
KNOWN_PROVIDERS: frozenset[str] = frozenset({"gemini", "openai", "football_data_org"})


class KeyringBackend(Protocol):
    """Minimal protocol compatible with the `keyring` package."""

    def get_password(self, service_name: str, username: str) -> str | None: ...
    def set_password(self, service_name: str, username: str, password: str) -> None: ...
    def delete_password(self, service_name: str, username: str) -> None: ...


@dataclass(frozen=True)
class VaultStatus:
    """Non-sensitive status snapshot of the secret vault."""

    backend: str
    persistent: bool
    configured_providers: tuple[str, ...]
    warning: str = ""


def _load_os_keyring() -> KeyringBackend | None:
    """Attempt to import and probe a functional OS keyring backend."""
    try:
        import keyring  # type: ignore[import-not-found]
        from keyring.backends.fail import Keyring as FailKeyring  # type: ignore[import-not-found]
    except ImportError:
        return None

    try:
        backend = keyring.get_keyring()
        if isinstance(backend, FailKeyring):
            return None
        return keyring
    except Exception:
        return None


def _validate_provider(provider: str) -> str:
    cleaned = (provider or "").strip().lower()
    if not PROVIDER_RE.fullmatch(cleaned):
        raise SecurityValidationError(f"Nome de provedor inválido: {provider!r}.")
    return cleaned


def _validate_api_key(api_key: str) -> str:
    cleaned = (api_key or "").strip()
    if len(cleaned) < 8:
        raise SecurityValidationError("Chave de API muito curta.")
    if len(cleaned) > 512:
        raise SecurityValidationError("Chave de API excede o limite permitido.")
    if any(ord(ch) <= 32 for ch in cleaned):
        raise SecurityValidationError("Chave de API não pode conter espaços ou caracteres de controle.")
    return cleaned


class SecretVault:
    """Stores BYOK API keys securely without ever writing plaintext keys to disk.

    Primary storage: native OS keyring (Windows Credential Locker, macOS Keychain,
    Linux Secret Service).
    Fallback storage: process-local volatile memory only (cleared on exit or forget).
    """

    def __init__(
        self,
        *,
        service_name: str = SERVICE_NAME,
        keyring_backend: KeyringBackend | None = None,
        auto_detect_keyring: bool = True,
    ) -> None:
        self._service_name = service_name
        self._lock = threading.Lock()
        self._memory_store: dict[str, str] = {}
        self._known_keys: set[str] = set()
        if keyring_backend is not None:
            self._keyring: KeyringBackend | None = keyring_backend
        elif auto_detect_keyring:
            self._keyring = _load_os_keyring()
        else:
            self._keyring = None

    @property
    def uses_os_keyring(self) -> bool:
        return self._keyring is not None

    def set_key(self, provider: str, api_key: str) -> VaultStatus:
        """Store an API key in OS keyring or volatile memory fallback."""
        normalized = _validate_provider(provider)
        validated = _validate_api_key(api_key)
        with self._lock:
            if self._keyring is not None:
                try:
                    self._keyring.set_password(self._service_name, normalized, validated)
                    self._memory_store.pop(normalized, None)
                    self._known_keys.add(normalized)
                    return self._status_locked()
                except Exception:
                    # Graceful downgrade to memory-only session storage; never write plaintext to disk.
                    self._keyring = None
            self._memory_store[normalized] = validated
            self._known_keys.add(normalized)
            return self._status_locked()

    def get_key(self, provider: str) -> str | None:
        """Retrieve an API key without logging or caching plaintext to disk."""
        normalized = _validate_provider(provider)
        with self._lock:
            if self._keyring is not None:
                try:
                    value = self._keyring.get_password(self._service_name, normalized)
                    if value:
                        self._known_keys.add(normalized)
                        return value
                except Exception:
                    self._keyring = None
            return self._memory_store.get(normalized)

    def has_key(self, provider: str) -> bool:
        """Return True if a non-empty key is configured for the provider."""
        return bool(self.get_key(provider))

    def forget_key(self, provider: str) -> bool:
        """Remove a provider key from OS keyring and volatile memory."""
        normalized = _validate_provider(provider)
        removed = False
        with self._lock:
            if normalized in self._memory_store:
                del self._memory_store[normalized]
                removed = True
            if self._keyring is not None:
                try:
                    existing = self._keyring.get_password(self._service_name, normalized)
                    if existing is not None:
                        self._keyring.delete_password(self._service_name, normalized)
                        removed = True
                except Exception:
                    pass
            self._known_keys.discard(normalized)
        return removed

    def forget_all(self) -> int:
        """Forget all keys known to this vault instance."""
        with self._lock:
            targets = sorted(self._known_keys | KNOWN_PROVIDERS)
        removed_count = 0
        for provider in targets:
            if self.forget_key(provider):
                removed_count += 1
        return removed_count

    def status(self) -> VaultStatus:
        """Return non-sensitive vault metadata suitable for UI display."""
        with self._lock:
            return self._status_locked()

    def _status_locked(self) -> VaultStatus:
        configured: list[str] = []
        candidates = sorted(self._known_keys | KNOWN_PROVIDERS)
        for provider in candidates:
            present = False
            if self._keyring is not None:
                try:
                    present = bool(self._keyring.get_password(self._service_name, provider))
                except Exception:
                    self._keyring = None
            if not present:
                present = provider in self._memory_store
            if present:
                configured.append(provider)

        if self._keyring is not None:
            return VaultStatus(
                backend="os_keyring",
                persistent=True,
                configured_providers=tuple(configured),
            )
        return VaultStatus(
            backend="memory_only",
            persistent=False,
            configured_providers=tuple(configured),
            warning=(
                "Cofre do sistema operacional indisponível; chaves ficam apenas em memória "
                "nesta sessão e são apagadas ao encerrar."
            ),
        )

    def to_public_dict(self) -> dict[str, Any]:
        snap = self.status()
        return {
            "backend": snap.backend,
            "persistent": snap.persistent,
            "configured_providers": list(snap.configured_providers),
            "warning": snap.warning,
        }

    def __repr__(self) -> str:
        backend = "os_keyring" if self._keyring is not None else "memory_only"
        return f"SecretVault(backend={backend!r}, keys=<redacted>)"
