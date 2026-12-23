"""Deterministic hardware tier classifier with human & technical diagnostics."""

from __future__ import annotations

from .schemas import HardwareProfile, HardwareTier, TierAssessment


MIN_DISK_TIER_1_GB = 8.0
MIN_DISK_TIER_2_GB = 15.0
MIN_DISK_TIER_3_GB = 25.0


def classify_hardware(profile: HardwareProfile) -> TierAssessment:
    """Classify a HardwareProfile into deterministic Tiers 0..3.

    Translates hardware metrics into plain Portuguese for non-technical football fans
    while keeping full engineering diagnostics available for technical reviewers.
    """
    effective_accel_gb = _effective_accelerator_gb(profile)
    disk_ok = profile.disk_free_gb >= MIN_DISK_TIER_1_GB
    downgrade_reason = ""

    # Determine raw tier from compute/memory capacity
    if effective_accel_gb >= 16.0 and profile.ram_total_gb >= 16.0:
        raw_tier = HardwareTier.TIER_3
    elif effective_accel_gb >= 8.0 and profile.ram_total_gb >= 12.0:
        raw_tier = HardwareTier.TIER_2
    elif effective_accel_gb >= 4.0 and profile.ram_total_gb >= 8.0:
        raw_tier = HardwareTier.TIER_1
    elif profile.ram_total_gb >= 16.0 and profile.cpu_cores_logical >= 6:
        raw_tier = HardwareTier.TIER_1
    else:
        raw_tier = HardwareTier.TIER_0

    # Enforce disk budget deterministically with graceful downgrade
    tier = raw_tier
    if tier == HardwareTier.TIER_3 and profile.disk_free_gb < MIN_DISK_TIER_3_GB:
        tier = HardwareTier.TIER_2
        downgrade_reason = (
            f"Espaço livre em disco ({profile.disk_free_gb:.1f} GB) abaixo de "
            f"{MIN_DISK_TIER_3_GB:.0f} GB para modelos avançados; ajustado para Tier 2."
        )
    if tier == HardwareTier.TIER_2 and profile.disk_free_gb < MIN_DISK_TIER_2_GB:
        tier = HardwareTier.TIER_1
        downgrade_reason = (
            f"Espaço livre em disco ({profile.disk_free_gb:.1f} GB) abaixo de "
            f"{MIN_DISK_TIER_2_GB:.0f} GB para modelos equilibrados; ajustado para Tier 1."
        )
    if tier == HardwareTier.TIER_1 and profile.disk_free_gb < MIN_DISK_TIER_1_GB:
        tier = HardwareTier.TIER_0
        downgrade_reason = (
            f"Espaço livre em disco ({profile.disk_free_gb:.1f} GB) abaixo de "
            f"{MIN_DISK_TIER_1_GB:.0f} GB para baixar modelos locais; usando Modo Leve (Tier 0)."
        )

    technical = {
        "os": f"{profile.os_name} {profile.os_version}".strip(),
        "architecture": profile.architecture,
        "cpu_cores_logical": profile.cpu_cores_logical,
        "ram_total_gb": round(profile.ram_total_gb, 2),
        "ram_available_gb": round(profile.ram_available_gb, 2),
        "disk_free_gb": round(profile.disk_free_gb, 2),
        "effective_accelerator_gb": round(effective_accel_gb, 2),
        "gpus": [gpu.to_dict() for gpu in profile.gpus],
        "raw_tier_before_disk_check": int(raw_tier),
        "notes": list(profile.detection_notes),
    }

    if tier == HardwareTier.TIER_3:
        return TierAssessment(
            tier=tier,
            label_human="Modo Avançado (Máximo Desempenho Local)",
            summary_human=(
                "Seu computador tem excelente capacidade gráfica e de memória. "
                "Você pode rodar análises táticas de vídeo, rastreamento visual e "
                "estatísticas avançadas 100% offline, sem custos de API."
            ),
            capabilities_human=(
                "Estatísticas, probabilidades e simulador de campeonatos 100% locais",
                "IA tática local de alta precisão (100% privada no seu computador)",
                "Visão computacional avançada em vídeos (jogadores, zonas e mapa 2D)",
            ),
            local_video_cv_mode="full_cv_tracking_2d",
            effective_accelerator_gb=effective_accel_gb,
            disk_sufficient_for_local_ai=disk_ok,
            downgrade_reason=downgrade_reason,
            technical_details=technical,
        )

    if tier == HardwareTier.TIER_2:
        return TierAssessment(
            tier=tier,
            label_human="Modo Equilibrado (IA Local Recomendada)",
            summary_human=(
                "Seu computador roda muito bem a IA local equilibrada para analisar lances, "
                "explicar estatísticas e simular campeonatos com privacidade total."
            ),
            capabilities_human=(
                "Estatísticas, probabilidades e simulador de campeonatos 100% locais",
                "IA tática local equilibrada (rápida e privada em 127.0.0.1)",
                "Detecção visual em vídeos com bom equilíbrio entre velocidade e precisão",
            ),
            local_video_cv_mode="standard_cv_tracking",
            effective_accelerator_gb=effective_accel_gb,
            disk_sufficient_for_local_ai=disk_ok,
            downgrade_reason=downgrade_reason,
            technical_details=technical,
        )

    if tier == HardwareTier.TIER_1:
        return TierAssessment(
            tier=tier,
            label_human="Modo Compacto (IA Local Leve)",
            summary_human=(
                "Seu computador comporta modelos locais compactos para consultas táticas "
                "e análises leves, mantendo todas as estatísticas e simulações super rápidas."
            ),
            capabilities_human=(
                "Estatísticas, probabilidades e simulador de campeonatos 100% locais",
                "IA local leve para perguntas táticas e resumo de métricas",
                "Análise de vídeo por amostragem leve (ou API externa opcional via Privacy Gate)",
            ),
            local_video_cv_mode="lightweight_cv_sampling",
            effective_accelerator_gb=effective_accel_gb,
            disk_sufficient_for_local_ai=disk_ok,
            downgrade_reason=downgrade_reason,
            technical_details=technical,
        )

    return TierAssessment(
        tier=HardwareTier.TIER_0,
        label_human="Modo Leve (Sem GPU Dedicada para Vídeo)",
        summary_human=(
            "Todas as estatísticas, gráficos, modelos de probabilidade e o simulador de "
            "campeonatos funcionam 100% no seu computador. Para análise de vídeo com IA, "
            "recomendamos conectar sua própria chave Gemini ou OpenAI (com controle total de privacidade)."
        ),
        capabilities_human=(
            "Estatísticas, probabilidades e simulador de campeonatos 100% locais e rápidos",
            "Análise qualitativa de quadros de vídeo sem travar o computador",
            "Conexão opcional com Gemini ou OpenAI usando sua própria chave (Privacy Gate explícito)",
        ),
        local_video_cv_mode="qualitative_frame_sampling",
        effective_accelerator_gb=effective_accel_gb,
        disk_sufficient_for_local_ai=disk_ok,
        downgrade_reason=downgrade_reason,
        technical_details=technical,
    )


def _effective_accelerator_gb(profile: HardwareProfile) -> float:
    if profile.gpus:
        return max(gpu.vram_gb for gpu in profile.gpus)
    if profile.is_apple_silicon and profile.ram_total_gb > 0:
        return round(profile.ram_total_gb * 0.70, 2)
    return 0.0
