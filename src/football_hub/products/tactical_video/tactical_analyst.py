"""Layer 3: Anti-hallucination Hybrid Tactical Analyst using Tool Use over Layer 2 metrics."""

from __future__ import annotations

import json
import urllib.error
from dataclasses import dataclass
from typing import Any

from football_hub.core.security.privacy_gate import PrivacyGateError
from football_hub.core.security.validators import validated_prompt

from .deterministic_analytics import analyze_cv_tracks, analyze_shot_events
from .providers import AIProvider, ToolDefinition


SYSTEM_PROMPT = (
    "Você é um analista tático de futebol assistivo. "
    "REGRAS OBRIGATÓRIAS ANTI-ALUCINAÇÃO: "
    "1) Nunca invente estatísticas, placares, nomes de jogadores ou valores de xG. "
    "2) Use exclusivamente as ferramentas determinísticas fornecidas para obter números validados. "
    "3) Cite os valores exatos retornados pelas ferramentas e apresente suas observações como "
    "evidências para revisão humana obrigatória, nunca como verdade absoluta."
)


@dataclass(frozen=True)
class TacticalAnalysisResult:
    """Grounded tactical report combining Layer 2 numbers and Layer 3 synthesis."""

    question: str
    provider: str
    model: str
    is_local: bool
    narrative: str
    grounded_metrics: dict[str, Any]
    tool_calls_executed: tuple[str, ...]
    human_review_required: bool = True
    fallback_used: bool = False
    privacy_disclosure: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "question": self.question,
            "provider": self.provider,
            "model": self.model,
            "is_local": self.is_local,
            "narrative": self.narrative,
            "grounded_metrics": self.grounded_metrics,
            "tool_calls_executed": list(self.tool_calls_executed),
            "human_review_required": self.human_review_required,
            "fallback_used": self.fallback_used,
            "privacy_disclosure": self.privacy_disclosure,
        }


class HybridTacticalAnalyst:
    """Orchestrates Layer 2 deterministic analytics + Layer 3 Tool-Use LLM synthesis."""

    def __init__(self, provider: AIProvider | None = None) -> None:
        self._provider = provider

    def analyze(
        self,
        *,
        question: str,
        shot_events: list[dict[str, Any]] | None = None,
        cv_tracks: list[dict[str, Any]] | None = None,
        user_confirmed_egress: bool = False,
        max_tool_rounds: int = 3,
    ) -> TacticalAnalysisResult:
        """Run 3-layer grounded analysis with deterministic fallback when LLM is offline."""
        clean_question = validated_prompt(question)
        shot_summary = analyze_shot_events(shot_events or [])
        spatial_summary = analyze_cv_tracks(cv_tracks or [])

        grounded = {
            "shot_analytics": shot_summary,
            "spatial_cv_analytics": spatial_summary,
        }

        tool_registry = {
            "get_xg_and_shot_summary": lambda _args: shot_summary,
            "get_spatial_compactness_metrics": lambda _args: spatial_summary,
        }
        tool_defs = [
            ToolDefinition(
                name="get_xg_and_shot_summary",
                description="Retorna resumo determinístico de finalizações, gols, xG, grandes chances e top lances.",
                parameters={"type": "object", "properties": {}},
            ),
            ToolDefinition(
                name="get_spatial_compactness_metrics",
                description="Retorna métricas espaciais determinísticas (altura da linha, compactação e presença no terço final).",
                parameters={"type": "object", "properties": {}},
            ),
        ]

        if self._provider is None:
            return TacticalAnalysisResult(
                question=clean_question,
                provider="deterministic_only",
                model="layer2_python",
                is_local=True,
                narrative=_deterministic_narrative(clean_question, shot_summary, spatial_summary),
                grounded_metrics=grounded,
                tool_calls_executed=("get_xg_and_shot_summary", "get_spatial_compactness_metrics"),
                human_review_required=True,
                fallback_used=True,
            )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": clean_question},
        ]
        executed_tools: list[str] = []
        last_disclosure: dict[str, Any] | None = None

        try:
            for _ in range(max(1, max_tool_rounds)):
                response = self._provider.chat(
                    messages,
                    tools=tool_defs,
                    user_confirmed_egress=user_confirmed_egress,
                )
                if response.privacy_disclosure is not None:
                    last_disclosure = response.privacy_disclosure

                if not response.tool_calls:
                    narrative = response.content or _deterministic_narrative(
                        clean_question, shot_summary, spatial_summary
                    )
                    return TacticalAnalysisResult(
                        question=clean_question,
                        provider=response.provider,
                        model=response.model,
                        is_local=response.is_local,
                        narrative=narrative,
                        grounded_metrics=grounded,
                        tool_calls_executed=tuple(executed_tools),
                        human_review_required=True,
                        fallback_used=False,
                        privacy_disclosure=last_disclosure,
                    )

                messages.append({"role": "assistant", "content": response.content or ""})
                for call in response.tool_calls:
                    handler = tool_registry.get(call.name)
                    result_payload = handler(call.arguments) if handler else {"error": f"Tool desconhecida: {call.name}"}
                    executed_tools.append(call.name)
                    messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": call.id,
                            "name": call.name,
                            "content": json.dumps(result_payload, ensure_ascii=False),
                        }
                    )

            # Final synthesis pass after exhausting tool rounds
            final_resp = self._provider.chat(
                messages,
                tools=None,
                user_confirmed_egress=user_confirmed_egress,
            )
            return TacticalAnalysisResult(
                question=clean_question,
                provider=final_resp.provider,
                model=final_resp.model,
                is_local=final_resp.is_local,
                narrative=final_resp.content or _deterministic_narrative(clean_question, shot_summary, spatial_summary),
                grounded_metrics=grounded,
                tool_calls_executed=tuple(executed_tools),
                human_review_required=True,
                fallback_used=False,
                privacy_disclosure=final_resp.privacy_disclosure or last_disclosure,
            )
        except PrivacyGateError:
            raise
        except (urllib.error.URLError, TimeoutError, OSError):
            return TacticalAnalysisResult(
                question=clean_question,
                provider=self._provider.provider_name,
                model=self._provider.model_name,
                is_local=self._provider.is_local,
                narrative=_deterministic_narrative(clean_question, shot_summary, spatial_summary),
                grounded_metrics=grounded,
                tool_calls_executed=tuple(executed_tools),
                human_review_required=True,
                fallback_used=True,
                privacy_disclosure=last_disclosure,
            )


def _deterministic_narrative(
    question: str,
    shot_summary: dict[str, Any],
    spatial_summary: dict[str, Any],
) -> str:
    lines = [
        f"Síntese Determinística (Camada 2) para: \"{question}\"",
        "",
    ]
    teams_xg = shot_summary.get("teams") or {}
    if teams_xg:
        lines.append("Resumo de Finalizações & xG:")
        for team, stats in teams_xg.items():
            lines.append(
                f"- {team}: {stats['shots']} finalizações, {stats['goals']} gols, "
                f"xG total {stats['total_xg']:.2f} ({stats['xg_per_shot']:.2f} xG/chute), "
                f"{stats['big_chances_xg_ge_030']} grande(s) chance(s)."
            )
    teams_cv = spatial_summary.get("teams") or {}
    if teams_cv:
        lines.append("")
        lines.append("Resumo Espacial 2D (Visão Computacional):")
        for cluster, stats in teams_cv.items():
            lines.append(
                f"- {cluster}: altura média {stats['avg_line_height_m']:.1f}m, "
                f"compactação {stats['avg_compactness_length_m']:.1f}m x {stats['avg_compactness_width_m']:.1f}m, "
                f"presença no terço final {stats['final_third_presence_pct']:.1f}%."
            )
    if not teams_xg and not teams_cv:
        lines.append("Nenhum evento estruturado (StatsBomb ou CV) foi fornecido para esta consulta.")
    lines.append("")
    lines.append("[Revisão humana obrigatória antes de qualquer conclusão tática.]")
    return "\n".join(lines)
