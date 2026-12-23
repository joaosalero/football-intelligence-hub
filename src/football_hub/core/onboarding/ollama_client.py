"""Local-only Ollama API client for health checks, model pulls, and smoke tests."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from football_hub.core.security.validators import validate_localhost_url


DEFAULT_OLLAMA_BASE_URL = "http://127.0.0.1:11434"


@dataclass(frozen=True)
class OllamaStatus:
    """Health snapshot of the local Ollama daemon."""

    reachable: bool
    base_url: str
    version: str = ""
    installed_models: tuple[str, ...] = ()
    error: str = ""

    def has_model(self, model_tag: str) -> bool:
        target = model_tag.strip().lower()
        for installed in self.installed_models:
            normalized = installed.strip().lower()
            if normalized == target or normalized.split(":")[0] == target and ":" not in target:
                return True
        return False

    def to_dict(self) -> dict[str, Any]:
        return {
            "reachable": self.reachable,
            "base_url": self.base_url,
            "version": self.version,
            "installed_models": list(self.installed_models),
            "error": self.error,
        }


@dataclass(frozen=True)
class PullProgress:
    """Streaming download progress update from Ollama /api/pull."""

    status: str
    completed_bytes: int = 0
    total_bytes: int = 0
    percent: float = 0.0


@dataclass(frozen=True)
class SmokeTestResult:
    """Outcome of a lightweight deterministic model smoke test."""

    ok: bool
    model_tag: str
    latency_ms: float
    response_preview: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "model_tag": self.model_tag,
            "latency_ms": round(self.latency_ms, 1),
            "response_preview": self.response_preview,
            "error": self.error,
        }


ProgressCallback = Callable[[PullProgress], None]
UrlOpener = Callable[..., Any]


class _LocalNoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Blocks redirects from local Ollama endpoint to prevent loopback-to-remote SSRF."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise urllib.error.URLError(f"HTTP redirect ({code}) blocked on local Ollama client.")


def _ollama_safe_urlopen(request: urllib.request.Request, timeout: float = 30.0) -> Any:
    opener = urllib.request.build_opener(_LocalNoRedirectHandler)
    return opener.open(request, timeout=timeout)


class LocalOllamaClient:
    """Interacts strictly with a loopback Ollama instance (127.0.0.1/localhost)."""

    def __init__(
        self,
        base_url: str = DEFAULT_OLLAMA_BASE_URL,
        *,
        opener: UrlOpener | None = None,
    ) -> None:
        validated = validate_localhost_url(base_url).rstrip("/")
        self.base_url = validated
        self._opener = opener or _ollama_safe_urlopen

    def check_health(self, *, timeout_seconds: float = 3.0) -> OllamaStatus:
        """Check if Ollama is running locally and list installed models."""
        try:
            version_payload = self._get_json("/api/version", timeout_seconds=timeout_seconds)
            tags_payload = self._get_json("/api/tags", timeout_seconds=timeout_seconds)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            return OllamaStatus(
                reachable=False,
                base_url=self.base_url,
                error=f"Ollama local não detectado em {self.base_url}: {exc}",
            )

        version = str(version_payload.get("version", ""))
        models_raw = tags_payload.get("models", [])
        installed = tuple(
            str(item.get("name"))
            for item in models_raw
            if isinstance(item, dict) and item.get("name")
        )
        return OllamaStatus(
            reachable=True,
            base_url=self.base_url,
            version=version,
            installed_models=installed,
        )

    def pull_model(
        self,
        model_tag: str,
        *,
        on_progress: ProgressCallback | None = None,
        timeout_seconds: float = 600.0,
    ) -> bool:
        """Pull a model via local Ollama /api/pull with streaming progress."""
        cleaned_tag = (model_tag or "").strip()
        if not cleaned_tag:
            raise ValueError("Tag do modelo não pode ser vazia.")

        body = json.dumps({"name": cleaned_tag, "stream": True}).encode("utf-8")
        request = urllib.request.Request(
            f"{self.base_url}/api/pull",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener(request, timeout=timeout_seconds) as response:
                for raw_line in response:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    event = json.loads(line)
                    if "error" in event:
                        return False
                    status = str(event.get("status", ""))
                    completed = int(event.get("completed", 0) or 0)
                    total = int(event.get("total", 0) or 0)
                    percent = (completed / total * 100.0) if total > 0 else (100.0 if status == "success" else 0.0)
                    if on_progress is not None:
                        on_progress(
                            PullProgress(
                                status=status,
                                completed_bytes=completed,
                                total_bytes=total,
                                percent=round(min(100.0, max(0.0, percent)), 1),
                            )
                        )
            return True
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            return False

    def smoke_test(
        self,
        model_tag: str,
        *,
        timeout_seconds: float = 45.0,
    ) -> SmokeTestResult:
        """Verify that an installed local model responds deterministically."""
        started = time.perf_counter()
        payload = {
            "model": model_tag,
            "prompt": "Responda exatamente com a palavra OK.",
            "stream": False,
            "options": {"temperature": 0.0, "num_predict": 16},
        }
        request = urllib.request.Request(
            f"{self.base_url}/api/generate",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener(request, timeout=timeout_seconds) as response:
                parsed = json.loads(response.read().decode("utf-8"))
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            text = str(parsed.get("response", "")).strip()
            if not text:
                return SmokeTestResult(
                    ok=False,
                    model_tag=model_tag,
                    latency_ms=elapsed_ms,
                    error="Modelo respondeu vazio durante o smoke test.",
                )
            return SmokeTestResult(
                ok=True,
                model_tag=model_tag,
                latency_ms=elapsed_ms,
                response_preview=text[:80],
            )
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            elapsed_ms = (time.perf_counter() - started) * 1000.0
            return SmokeTestResult(
                ok=False,
                model_tag=model_tag,
                latency_ms=elapsed_ms,
                error=f"Falha no smoke test do modelo {model_tag}: {exc}",
            )

    def _get_json(self, path: str, *, timeout_seconds: float) -> dict[str, Any]:
        request = urllib.request.Request(f"{self.base_url}{path}", method="GET")
        with self._opener(request, timeout=timeout_seconds) as response:
            data = json.loads(response.read().decode("utf-8"))
            return data if isinstance(data, dict) else {}
