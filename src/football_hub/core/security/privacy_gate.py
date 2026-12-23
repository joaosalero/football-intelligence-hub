"""Explicit Privacy Gate governing any external API egress."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


@dataclass(frozen=True)
class PrivacyDisclosure:
    """Transparent disclosure shown to the user before data leaves 127.0.0.1."""

    destination: str
    endpoint_host: str
    data_categories: tuple[str, ...]
    estimated_bytes: int
    raw_video_leaves_machine: bool = False
    human_summary: str = ""
    local_alternative: str = "Ollama local (100% offline em 127.0.0.1)"

    def to_dict(self) -> dict[str, Any]:
        return {
            "destination": self.destination,
            "endpoint_host": self.endpoint_host,
            "data_categories": list(self.data_categories),
            "estimated_bytes": self.estimated_bytes,
            "raw_video_leaves_machine": self.raw_video_leaves_machine,
            "human_summary": self.human_summary or self.default_summary(),
            "local_alternative": self.local_alternative,
        }

    def default_summary(self) -> str:
        categories = ", ".join(self.data_categories)
        size_kb = max(1, round(self.estimated_bytes / 1024))
        video_note = (
            "Atenção: o vídeo bruto sairia da máquina."
            if self.raw_video_leaves_machine
            else "Seu arquivo de vídeo completo NÃO sai da sua máquina."
        )
        return (
            f"Serão enviados ~{size_kb} KB ({categories}) para {self.destination} "
            f"({self.endpoint_host}). {video_note}"
        )


@dataclass(frozen=True)
class EgressDecision:
    """Result of evaluating an external egress request against the Privacy Gate."""

    allowed: bool
    reason: str
    disclosure: PrivacyDisclosure
    requires_user_confirmation: bool = False
    timestamp_utc: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "allowed": self.allowed,
            "reason": self.reason,
            "requires_user_confirmation": self.requires_user_confirmation,
            "timestamp_utc": self.timestamp_utc,
            "disclosure": self.disclosure.to_dict(),
        }


class PrivacyGateError(PermissionError):
    """Raised when external egress is attempted without explicit user consent."""

    def __init__(self, decision: EgressDecision) -> None:
        super().__init__(decision.reason)
        self.decision = decision


class PrivacyGate:
    """Enforces explicit user consent before any data leaves localhost.

    Never allows raw video files to be uploaded to external APIs.
    Maintains an in-memory, non-sensitive audit log of all egress decisions.
    """

    def __init__(self, *, max_audit_entries: int = 200) -> None:
        self._lock = threading.Lock()
        self._session_grants: set[tuple[str, tuple[str, ...]]] = set()
        self._audit_log: list[dict[str, Any]] = []
        self._max_audit_entries = max(10, max_audit_entries)

    @staticmethod
    def _grant_key(disclosure: PrivacyDisclosure) -> tuple[str, tuple[str, ...]]:
        return (disclosure.endpoint_host.lower(), tuple(sorted(disclosure.data_categories)))

    def grant_session_consent(self, disclosure: PrivacyDisclosure) -> None:
        """Grant session-scoped consent for a specific host and data categories."""
        if disclosure.raw_video_leaves_machine:
            raise PrivacyGateError(
                EgressDecision(
                    allowed=False,
                    reason="Política de privacidade bloqueia o envio de vídeo bruto para APIs externas.",
                    disclosure=disclosure,
                    requires_user_confirmation=False,
                )
            )
        with self._lock:
            self._session_grants.add(self._grant_key(disclosure))

    def revoke_session_consents(self) -> None:
        """Revoke all session-level external egress approvals."""
        with self._lock:
            self._session_grants.clear()

    def evaluate(
        self,
        disclosure: PrivacyDisclosure,
        *,
        user_confirmed: bool = False,
    ) -> EgressDecision:
        """Evaluate whether an external transmission is authorized."""
        if disclosure.raw_video_leaves_machine:
            decision = EgressDecision(
                allowed=False,
                reason="Envio de vídeo bruto para API externa é proibido pela política local-first.",
                disclosure=disclosure,
                requires_user_confirmation=False,
            )
            self._record(decision)
            return decision

        key = self._grant_key(disclosure)
        with self._lock:
            has_session_grant = key in self._session_grants

        if user_confirmed or has_session_grant:
            decision = EgressDecision(
                allowed=True,
                reason="Autorizado explicitamente pelo usuário via Privacy Gate.",
                disclosure=disclosure,
                requires_user_confirmation=False,
            )
        else:
            decision = EgressDecision(
                allowed=False,
                reason=(
                    "Confirmação explícita obrigatória antes de enviar dados para "
                    f"{disclosure.destination} ({disclosure.endpoint_host})."
                ),
                disclosure=disclosure,
                requires_user_confirmation=True,
            )

        self._record(decision)
        return decision

    def require_authorization(
        self,
        disclosure: PrivacyDisclosure,
        *,
        user_confirmed: bool = False,
    ) -> EgressDecision:
        """Authorize egress or raise PrivacyGateError with full disclosure."""
        decision = self.evaluate(disclosure, user_confirmed=user_confirmed)
        if not decision.allowed:
            raise PrivacyGateError(decision)
        return decision

    def audit_log(self) -> list[dict[str, Any]]:
        """Return a copy of the non-sensitive egress audit trail."""
        with self._lock:
            return list(self._audit_log)

    def _record(self, decision: EgressDecision) -> None:
        with self._lock:
            self._audit_log.append(decision.to_dict())
            if len(self._audit_log) > self._max_audit_entries:
                self._audit_log = self._audit_log[-self._max_audit_entries :]
