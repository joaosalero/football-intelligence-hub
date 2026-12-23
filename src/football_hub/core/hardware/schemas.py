"""Data contracts for cross-platform hardware profiling and tier classification."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Any


class HardwareTier(IntEnum):
    """Deterministic hardware tiers governing local AI and CV capabilities."""

    TIER_0 = 0  # API-only for video LLM / qualitative sampling; 100% local BI & math
    TIER_1 = 1  # Lightweight local AI (small models + light CV)
    TIER_2 = 2  # Balanced local AI (mid-size vision/LLM + standard CV)
    TIER_3 = 3  # Advanced local AI (high-capacity vision/LLM + full CV tracking)


@dataclass(frozen=True)
class GPUInfo:
    """Detected GPU or unified-memory accelerator metadata."""

    name: str
    vendor: str
    vram_gb: float
    unified_memory: bool = False
    driver_version: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "vendor": self.vendor,
            "vram_gb": round(self.vram_gb, 2),
            "unified_memory": self.unified_memory,
            "driver_version": self.driver_version,
        }


@dataclass(frozen=True)
class HardwareProfile:
    """Snapshot of host hardware resources (CPU, RAM, GPU/VRAM, disk)."""

    os_name: str
    os_version: str
    architecture: str
    cpu_model: str
    cpu_cores_logical: int
    ram_total_gb: float
    ram_available_gb: float
    disk_free_gb: float
    gpus: tuple[GPUInfo, ...] = ()
    is_apple_silicon: bool = False
    detection_notes: tuple[str, ...] = ()

    @property
    def has_dedicated_gpu(self) -> bool:
        return any(not gpu.unified_memory and gpu.vram_gb > 0 for gpu in self.gpus)

    @property
    def max_vram_gb(self) -> float:
        return max((gpu.vram_gb for gpu in self.gpus), default=0.0)

    def to_dict(self) -> dict[str, Any]:
        return {
            "os_name": self.os_name,
            "os_version": self.os_version,
            "architecture": self.architecture,
            "cpu_model": self.cpu_model,
            "cpu_cores_logical": self.cpu_cores_logical,
            "ram_total_gb": round(self.ram_total_gb, 2),
            "ram_available_gb": round(self.ram_available_gb, 2),
            "disk_free_gb": round(self.disk_free_gb, 2),
            "gpus": [gpu.to_dict() for gpu in self.gpus],
            "is_apple_silicon": self.is_apple_silicon,
            "has_dedicated_gpu": self.has_dedicated_gpu,
            "max_vram_gb": round(self.max_vram_gb, 2),
            "detection_notes": list(self.detection_notes),
        }


@dataclass(frozen=True)
class TierAssessment:
    """Deterministic tier classification with human-friendly and technical views."""

    tier: HardwareTier
    label_human: str
    summary_human: str
    capabilities_human: tuple[str, ...]
    local_video_cv_mode: str
    effective_accelerator_gb: float
    disk_sufficient_for_local_ai: bool
    downgrade_reason: str = ""
    technical_details: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": int(self.tier),
            "tier_name": self.tier.name,
            "label_human": self.label_human,
            "summary_human": self.summary_human,
            "capabilities_human": list(self.capabilities_human),
            "local_video_cv_mode": self.local_video_cv_mode,
            "effective_accelerator_gb": round(self.effective_accelerator_gb, 2),
            "disk_sufficient_for_local_ai": self.disk_sufficient_for_local_ai,
            "downgrade_reason": self.downgrade_reason,
            "technical_details": dict(self.technical_details or {}),
        }
