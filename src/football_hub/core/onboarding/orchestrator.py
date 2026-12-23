"""Autonomous onboarding orchestrator: hardware -> tier -> model -> smoke test."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from football_hub.core.hardware.profiler import detect_hardware
from football_hub.core.hardware.schemas import HardwareProfile, HardwareTier, TierAssessment
from football_hub.core.hardware.tiers import classify_hardware
from football_hub.core.models.catalog import CloudFallbackSpec, ModelCatalog, ModelSpec

from .ollama_client import LocalOllamaClient, OllamaStatus, ProgressCallback, SmokeTestResult


@dataclass(frozen=True)
class OnboardingPlan:
    """Complete onboarding diagnosis and actionable setup plan."""

    hardware: HardwareProfile
    assessment: TierAssessment
    ollama: OllamaStatus
    recommended_model: ModelSpec | None
    cloud_fallbacks: tuple[CloudFallbackSpec, ...]
    recommended_mode: str
    action_required: str
    human_next_steps: tuple[str, ...]
    graceful_degradation_note: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "hardware": self.hardware.to_dict(),
            "assessment": self.assessment.to_dict(),
            "ollama": self.ollama.to_dict(),
            "recommended_model": (
                self.recommended_model.to_dict() if self.recommended_model is not None else None
            ),
            "cloud_fallbacks": [item.to_dict() for item in self.cloud_fallbacks],
            "recommended_mode": self.recommended_mode,
            "action_required": self.action_required,
            "human_next_steps": list(self.human_next_steps),
            "graceful_degradation_note": self.graceful_degradation_note,
        }


@dataclass(frozen=True)
class SetupOutcome:
    """Result of provisioning and smoke-testing the recommended local model."""

    ready_for_local_ai: bool
    model_tag: str
    pulled: bool
    smoke_test: SmokeTestResult | None
    fallback_mode: str
    human_message: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "ready_for_local_ai": self.ready_for_local_ai,
            "model_tag": self.model_tag,
            "pulled": self.pulled,
            "smoke_test": self.smoke_test.to_dict() if self.smoke_test is not None else None,
            "fallback_mode": self.fallback_mode,
            "human_message": self.human_message,
        }


class OnboardingOrchestrator:
    """Coordinates automatic hardware detection, model selection, and graceful fallback."""

    def __init__(
        self,
        *,
        catalog: ModelCatalog | None = None,
        ollama_client: LocalOllamaClient | None = None,
    ) -> None:
        self._catalog = catalog or ModelCatalog.load()
        self._ollama = ollama_client or LocalOllamaClient()

    def build_plan(self, profile: HardwareProfile | None = None) -> OnboardingPlan:
        """Inspect hardware and local Ollama state to build a deterministic onboarding plan."""
        hw = profile or detect_hardware()
        assessment = classify_hardware(hw)
        recommended_model = self._catalog.recommend_for_tier(assessment.tier)
        ollama_status = self._ollama.check_health()

        always_local_note = (
            "Mesmo sem IA local instalada, todo o BI Quantitativo, probabilidades, "
            "simulador de campeonatos e análise de dados funcionam 100% no seu computador."
        )

        if assessment.tier == HardwareTier.TIER_0 or recommended_model is None:
            return OnboardingPlan(
                hardware=hw,
                assessment=assessment,
                ollama=ollama_status,
                recommended_model=None,
                cloud_fallbacks=self._catalog.cloud_fallbacks,
                recommended_mode="byok_cloud_with_privacy_gate",
                action_required="configure_byok_or_bi_only",
                human_next_steps=(
                    "Você já pode usar o BI Quantitativo e o Simulador de Campeonatos imediatamente.",
                    "Para análise de vídeo com IA, adicione opcionalmente sua chave Gemini ou OpenAI nas Configurações (protegida pelo Privacy Gate).",
                ),
                graceful_degradation_note=always_local_note,
            )

        if not ollama_status.reachable:
            return OnboardingPlan(
                hardware=hw,
                assessment=assessment,
                ollama=ollama_status,
                recommended_model=recommended_model,
                cloud_fallbacks=self._catalog.cloud_fallbacks,
                recommended_mode="local_ollama_pending_install",
                action_required="install_ollama",
                human_next_steps=(
                    "Instale ou inicie o Ollama (ollama.com) para rodar a IA 100% privada no seu computador.",
                    f"Depois, clique em 'Baixar Modelo Recomendado' ({recommended_model.human_name}, ~{recommended_model.size_gb:.1f} GB).",
                    "Se preferir não instalar nada agora, use o BI Quantitativo local ou conecte sua chave Gemini/OpenAI.",
                ),
                graceful_degradation_note=always_local_note,
            )

        if not ollama_status.has_model(recommended_model.model_tag):
            return OnboardingPlan(
                hardware=hw,
                assessment=assessment,
                ollama=ollama_status,
                recommended_model=recommended_model,
                cloud_fallbacks=self._catalog.cloud_fallbacks,
                recommended_mode="local_ollama_pending_pull",
                action_required="pull_recommended_model",
                human_next_steps=(
                    f"Ollama detectado! Clique em 'Baixar Modelo Recomendado' para preparar {recommended_model.human_name} (~{recommended_model.size_gb:.1f} GB).",
                    "Após o download, faremos um teste rápido automático para confirmar que tudo está pronto.",
                ),
                graceful_degradation_note=always_local_note,
            )

        return OnboardingPlan(
            hardware=hw,
            assessment=assessment,
            ollama=ollama_status,
            recommended_model=recommended_model,
            cloud_fallbacks=self._catalog.cloud_fallbacks,
            recommended_mode="local_ollama",
            action_required="ready",
            human_next_steps=(
                f"Tudo pronto! {recommended_model.human_name} já está instalado e pronto para análises locais.",
            ),
            graceful_degradation_note=always_local_note,
        )

    def provision_local_model(
        self,
        *,
        profile: HardwareProfile | None = None,
        model_tag: str | None = None,
        on_progress: ProgressCallback | None = None,
    ) -> SetupOutcome:
        """Pull (if needed) and smoke-test the recommended local model with graceful fallback."""
        plan = self.build_plan(profile=profile)
        target_tag = model_tag or (plan.recommended_model.model_tag if plan.recommended_model else "")

        if not target_tag:
            return SetupOutcome(
                ready_for_local_ai=False,
                model_tag="",
                pulled=False,
                smoke_test=None,
                fallback_mode="byok_cloud_with_privacy_gate",
                human_message=(
                    "Seu computador foi classificado no Modo Leve (Tier 0). "
                    "O BI Quantitativo funciona 100% local e você pode usar Gemini/OpenAI (BYOK) para vídeo."
                ),
            )

        if not plan.ollama.reachable:
            return SetupOutcome(
                ready_for_local_ai=False,
                model_tag=target_tag,
                pulled=False,
                smoke_test=None,
                fallback_mode="byok_cloud_with_privacy_gate",
                human_message=(
                    "O Ollama não está em execução neste momento. "
                    "Inicie o Ollama para IA local ou continue com o BI local / chave BYOK."
                ),
            )

        pulled = False
        if not plan.ollama.has_model(target_tag):
            ok_pull = self._ollama.pull_model(target_tag, on_progress=on_progress)
            if not ok_pull:
                return SetupOutcome(
                    ready_for_local_ai=False,
                    model_tag=target_tag,
                    pulled=False,
                    smoke_test=None,
                    fallback_mode="byok_cloud_with_privacy_gate",
                    human_message=(
                        f"Não foi possível baixar o modelo {target_tag} agora. "
                        "Verifique sua conexão/espaço em disco ou use o modo BI local / chave BYOK."
                    ),
                )
            pulled = True

        smoke = self._ollama.smoke_test(target_tag)
        if not smoke.ok:
            return SetupOutcome(
                ready_for_local_ai=False,
                model_tag=target_tag,
                pulled=pulled,
                smoke_test=smoke,
                fallback_mode="byok_cloud_with_privacy_gate",
                human_message=(
                    f"O modelo {target_tag} falhou no teste rápido de verificação. "
                    "Você pode tentar novamente ou alternar para o modo BI local / chave BYOK."
                ),
            )

        return SetupOutcome(
            ready_for_local_ai=True,
            model_tag=target_tag,
            pulled=pulled,
            smoke_test=smoke,
            fallback_mode="none",
            human_message=(
                f"Modelo local {target_tag} verificado com sucesso "
                f"({smoke.latency_ms:.0f} ms). IA tática 100% local ativada!"
            ),
        )
