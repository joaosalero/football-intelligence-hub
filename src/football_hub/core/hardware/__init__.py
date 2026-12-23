"""Cross-platform hardware profiling and deterministic tier classification."""

from __future__ import annotations

from .profiler import detect_hardware
from .schemas import GPUInfo, HardwareProfile, HardwareTier, TierAssessment
from .tiers import (
    MIN_DISK_TIER_1_GB,
    MIN_DISK_TIER_2_GB,
    MIN_DISK_TIER_3_GB,
    classify_hardware,
)

__all__ = [
    "MIN_DISK_TIER_1_GB",
    "MIN_DISK_TIER_2_GB",
    "MIN_DISK_TIER_3_GB",
    "GPUInfo",
    "HardwareProfile",
    "HardwareTier",
    "TierAssessment",
    "classify_hardware",
    "detect_hardware",
]
