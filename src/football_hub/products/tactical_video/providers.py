"""Unified AIProvider adapters for Ollama (local), Google Gemini (BYOK), and OpenAI (BYOK)."""

from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from football_hub.core.security import (
    PrivacyDisclosure,
    PrivacyGate,
    SecretVault,
    SecurityValidationError,
    validate_localhost_url,
)


UrlOpener = Callable[..., Any]
MODEL_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:/-]{0,127}$")


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Blocks HTTP redirects on sensitive API calls to prevent SSRF and key leakage."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        raise SecurityValidationError(
            f"Redirecionamento HTTP ({code}) bloqueado em chamada de API por política de segurança."
        )


def _no_redirect_urlopen(request: urllib.request.Request, timeout: float = 60.0) -> Any:
    opener = urllib.request.build_opener(_NoRedirectHandler)
    return opener.open(request, timeout=timeout)


def validate_model_name(model: str) -> str:
    """Validate an AI model identifier against URL/path injection."""
    cleaned = (model or "").strip()
    if not cleaned or ".." in cleaned or not MODEL_NAME_RE.fullmatch(cleaned):
        raise SecurityValidationError(f"Identificador de modelo inválido: {model!r}.")
    return cleaned


@dataclass(frozen=True)
class ToolDefinition:
    """JSON-schema tool definition exposed to the LLM in Layer 3."""

    name: str
    description: str
    parameters: dict[str, Any]

    def to_openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


@dataclass(frozen=True)
class ToolCall:
    """Structured tool invocation requested by an LLM."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class AIResponse:
    """Normalized response returned by any AIProvider."""

    provider: str
    model: str
    content: str
    tool_calls: tuple[ToolCall, ...] = ()
    is_local: bool = True
    privacy_disclosure: dict[str, Any] | None = None


class AIProvider(Protocol):
    provider_name: str
    model_name: str
    is_local: bool

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[ToolDefinition] | None = None,
        user_confirmed_egress: bool = False,
    ) -> AIResponse: ...


class OllamaProvider:
    """100% local Ollama chat adapter with native tool-use support."""

    provider_name = "ollama"
    is_local = True

    def __init__(
        self,
        *,
        model: str = "qwen2.5vl:7b",
        base_url: str = "http://127.0.0.1:11434",
        timeout_seconds: float = 90.0,
        opener: UrlOpener | None = None,
    ) -> None:
        self.model_name = validate_model_name(model)
        self.base_url = validate_localhost_url(base_url).rstrip("/")
        self._timeout = timeout_seconds
        self._opener = opener or _no_redirect_urlopen

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[ToolDefinition] | None = None,
        user_confirmed_egress: bool = False,
    ) -> AIResponse:
        del user_confirmed_egress  # Local loopback only; no external egress
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "stream": False,
            "options": {"temperature": 0.1},
        }
        if tools:
            payload["tools"] = [t.to_openai_schema() for t in tools]

        req = urllib.request.Request(
            f"{self.base_url}/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with self._opener(req, timeout=self._timeout) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))

        msg = parsed.get("message") or {}
        raw_calls = msg.get("tool_calls") or []
        calls: list[ToolCall] = []
        for idx, call in enumerate(raw_calls):
            fn = call.get("function") or {}
            args = fn.get("arguments") or {}
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    args = {}
            calls.append(ToolCall(id=f"ollama-call-{idx}", name=str(fn.get("name") or ""), arguments=args))

        return AIResponse(
            provider=self.provider_name,
            model=self.model_name,
            content=str(msg.get("content") or "").strip(),
            tool_calls=tuple(calls),
            is_local=True,
        )


class GeminiProvider:
    """Google Gemini API (BYOK) adapter strictly gated by PrivacyGate + SecretVault."""

    provider_name = "gemini"
    is_local = False
    endpoint_host = "generativelanguage.googleapis.com"

    def __init__(
        self,
        *,
        vault: SecretVault,
        privacy_gate: PrivacyGate,
        model: str = "gemini-2.5-flash",
        timeout_seconds: float = 60.0,
        opener: UrlOpener | None = None,
    ) -> None:
        self._vault = vault
        self._privacy_gate = privacy_gate
        self.model_name = validate_model_name(model)
        self._timeout = timeout_seconds
        self._opener = opener or _no_redirect_urlopen

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[ToolDefinition] | None = None,
        user_confirmed_egress: bool = False,
    ) -> AIResponse:
        api_key = self._vault.get_key("gemini")
        if not api_key:
            raise SecurityValidationError(
                "Chave da API Gemini não configurada no cofre seguro (SecretVault)."
            )

        contents = [
            {
                "role": "model" if m.get("role") == "assistant" else "user",
                "parts": [{"text": str(m.get("content") or "")}],
            }
            for m in messages
            if m.get("role") != "system"
        ]
        system_texts = [str(m.get("content") or "") for m in messages if m.get("role") == "system"]
        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"temperature": 0.1},
        }
        if system_texts:
            payload["systemInstruction"] = {"parts": [{"text": "\n".join(system_texts)}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                        for t in tools
                    ]
                }
            ]

        encoded = json.dumps(payload).encode("utf-8")
        disclosure = PrivacyDisclosure(
            destination="Google Gemini API",
            endpoint_host=self.endpoint_host,
            data_categories=("validated_tactical_metrics", "user_prompt"),
            estimated_bytes=len(encoded),
            raw_video_leaves_machine=False,
        )
        decision = self._privacy_gate.require_authorization(
            disclosure,
            user_confirmed=user_confirmed_egress,
        )

        url = f"https://{self.endpoint_host}/v1beta/models/{self.model_name}:generateContent"
        req = urllib.request.Request(
            url,
            data=encoded,
            headers={
                "Content-Type": "application/json",
                "x-goog-api-key": api_key,
            },
            method="POST",
        )
        with self._opener(req, timeout=self._timeout) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))

        candidates = parsed.get("candidates") or []
        parts = ((candidates[0].get("content") or {}).get("parts") or []) if candidates else []
        text_chunks: list[str] = []
        calls: list[ToolCall] = []
        for idx, part in enumerate(parts):
            if "text" in part:
                text_chunks.append(str(part["text"]))
            if "functionCall" in part:
                fc = part["functionCall"]
                calls.append(
                    ToolCall(
                        id=f"gemini-call-{idx}",
                        name=str(fc.get("name") or ""),
                        arguments=dict(fc.get("args") or {}),
                    )
                )

        return AIResponse(
            provider=self.provider_name,
            model=self.model_name,
            content="\n".join(text_chunks).strip(),
            tool_calls=tuple(calls),
            is_local=False,
            privacy_disclosure=decision.disclosure.to_dict(),
        )


class OpenAIProvider:
    """OpenAI API (BYOK) adapter strictly gated by PrivacyGate + SecretVault."""

    provider_name = "openai"
    is_local = False
    endpoint_host = "api.openai.com"

    def __init__(
        self,
        *,
        vault: SecretVault,
        privacy_gate: PrivacyGate,
        model: str = "gpt-4o-mini",
        timeout_seconds: float = 60.0,
        opener: UrlOpener | None = None,
    ) -> None:
        self._vault = vault
        self._privacy_gate = privacy_gate
        self.model_name = validate_model_name(model)
        self._timeout = timeout_seconds
        self._opener = opener or _no_redirect_urlopen

    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[ToolDefinition] | None = None,
        user_confirmed_egress: bool = False,
    ) -> AIResponse:
        api_key = self._vault.get_key("openai")
        if not api_key:
            raise SecurityValidationError(
                "Chave da API OpenAI não configurada no cofre seguro (SecretVault)."
            )

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "temperature": 0.1,
        }
        if tools:
            payload["tools"] = [t.to_openai_schema() for t in tools]

        encoded = json.dumps(payload).encode("utf-8")
        disclosure = PrivacyDisclosure(
            destination="OpenAI API",
            endpoint_host=self.endpoint_host,
            data_categories=("validated_tactical_metrics", "user_prompt"),
            estimated_bytes=len(encoded),
            raw_video_leaves_machine=False,
        )
        decision = self._privacy_gate.require_authorization(
            disclosure,
            user_confirmed=user_confirmed_egress,
        )

        req = urllib.request.Request(
            f"https://{self.endpoint_host}/v1/chat/completions",
            data=encoded,
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {api_key}",
            },
            method="POST",
        )
        with self._opener(req, timeout=self._timeout) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))

        choices = parsed.get("choices") or []
        msg = (choices[0].get("message") or {}) if choices else {}
        calls: list[ToolCall] = []
        for call in msg.get("tool_calls") or []:
            fn = call.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                args = {}
            calls.append(
                ToolCall(
                    id=str(call.get("id") or ""),
                    name=str(fn.get("name") or ""),
                    arguments=args,
                )
            )

        return AIResponse(
            provider=self.provider_name,
            model=self.model_name,
            content=str(msg.get("content") or "").strip(),
            tool_calls=tuple(calls),
            is_local=False,
            privacy_disclosure=decision.disclosure.to_dict(),
        )


def create_ai_provider(
    provider_name: str,
    *,
    vault: SecretVault,
    privacy_gate: PrivacyGate,
    model: str | None = None,
    ollama_base_url: str = "http://127.0.0.1:11434",
    opener: UrlOpener | None = None,
) -> AIProvider:
    """Instantiate an AIProvider by canonical name ('ollama', 'gemini', 'openai')."""
    name = (provider_name or "ollama").strip().lower()
    if name == "ollama":
        return OllamaProvider(
            model=model or "qwen2.5vl:7b",
            base_url=ollama_base_url,
            opener=opener,
        )
    if name == "gemini":
        return GeminiProvider(
            vault=vault,
            privacy_gate=privacy_gate,
            model=model or "gemini-2.5-flash",
            opener=opener,
        )
    if name == "openai":
        return OpenAIProvider(
            vault=vault,
            privacy_gate=privacy_gate,
            model=model or "gpt-4o-mini",
            opener=opener,
        )
    raise ValueError(f"Provedor de IA não suportado: {provider_name!r}. Use ollama, gemini ou openai.")
