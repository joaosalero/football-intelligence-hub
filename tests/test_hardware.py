from __future__ import annotations

import json
from pathlib import Path

from football_hub.core.hardware import (
    GPUInfo,
    HardwareProfile,
    HardwareTier,
    classify_hardware,
    detect_hardware,
)


def test_detect_hardware_nvidia_mock(tmp_path: Path) -> None:
    def fake_runner(args: list[str], timeout: float) -> tuple[int, str]:
        if args[0] == "nvidia-smi":
            return 0, "NVIDIA GeForce RTX 4090, 24564, 560.35"
        return 1, ""

    def fake_which(cmd: str) -> str | None:
        return "/usr/bin/nvidia-smi" if cmd == "nvidia-smi" else None

    profile = detect_hardware(
        disk_path=tmp_path,
        run_command=fake_runner,
        which=fake_which,
        os_name_override="Linux",
        arch_override="x86_64",
    )
    assert profile.has_dedicated_gpu
    assert profile.gpus[0].vendor == "NVIDIA"
    assert profile.gpus[0].vram_gb >= 23.9


def test_detect_hardware_rocm_mock(tmp_path: Path) -> None:
    rocm_json = json.dumps(
        {"card0": {"Card series": "AMD Radeon RX 7900 XTX", "VRAM Total Memory (B)": str(24 * 1024**3)}}
    )

    def fake_runner(args: list[str], timeout: float) -> tuple[int, str]:
        if args[0] == "rocm-smi":
            return 0, rocm_json
        return 1, ""

    def fake_which(cmd: str) -> str | None:
        return "/usr/bin/rocm-smi" if cmd == "rocm-smi" else None

    profile = detect_hardware(
        disk_path=tmp_path,
        run_command=fake_runner,
        which=fake_which,
        os_name_override="Linux",
        arch_override="x86_64",
    )
    assert profile.gpus[0].vendor == "AMD"
    assert profile.gpus[0].vram_gb == 24.0


def test_detect_hardware_apple_silicon_mock(tmp_path: Path) -> None:
    def fake_runner(args: list[str], timeout: float) -> tuple[int, str]:
        if args[:2] == ["sysctl", "-n"]:
            return 0, str(32 * 1024**3)
        return 1, ""

    profile = detect_hardware(
        disk_path=tmp_path,
        run_command=fake_runner,
        which=lambda _: None,
        os_name_override="Darwin",
        arch_override="arm64",
    )
    assert profile.is_apple_silicon is True
    assert len(profile.gpus) == 1
    assert profile.gpus[0].unified_memory is True
    assert profile.gpus[0].vendor == "Apple"


def test_classify_hardware_tiers_and_disk_downgrade() -> None:
    tier3_profile = HardwareProfile(
        os_name="Linux",
        os_version="6.8",
        architecture="x86_64",
        cpu_model="Ryzen 9",
        cpu_cores_logical=16,
        ram_total_gb=32.0,
        ram_available_gb=24.0,
        disk_free_gb=80.0,
        gpus=(GPUInfo(name="RTX 4090", vendor="NVIDIA", vram_gb=24.0),),
    )
    t3 = classify_hardware(tier3_profile)
    assert t3.tier == HardwareTier.TIER_3
    assert t3.local_video_cv_mode == "full_cv_tracking_2d"
    assert t3.downgrade_reason == ""

    tier2_profile = HardwareProfile(
        os_name="Windows",
        os_version="11",
        architecture="AMD64",
        cpu_model="i7",
        cpu_cores_logical=12,
        ram_total_gb=16.0,
        ram_available_gb=10.0,
        disk_free_gb=30.0,
        gpus=(GPUInfo(name="RTX 3060", vendor="NVIDIA", vram_gb=12.0),),
    )
    t2 = classify_hardware(tier2_profile)
    assert t2.tier == HardwareTier.TIER_2
    assert t2.local_video_cv_mode == "standard_cv_tracking"

    tier1_cpu_profile = HardwareProfile(
        os_name="Linux",
        os_version="6.8",
        architecture="x86_64",
        cpu_model="i7",
        cpu_cores_logical=8,
        ram_total_gb=16.0,
        ram_available_gb=11.0,
        disk_free_gb=20.0,
        gpus=(),
    )
    t1 = classify_hardware(tier1_cpu_profile)
    assert t1.tier == HardwareTier.TIER_1
    assert t1.local_video_cv_mode == "lightweight_cv_sampling"

    tier0_profile = HardwareProfile(
        os_name="Windows",
        os_version="10",
        architecture="AMD64",
        cpu_model="i5",
        cpu_cores_logical=4,
        ram_total_gb=8.0,
        ram_available_gb=4.0,
        disk_free_gb=50.0,
        gpus=(),
    )
    t0 = classify_hardware(tier0_profile)
    assert t0.tier == HardwareTier.TIER_0
    assert t0.local_video_cv_mode == "qualitative_frame_sampling"

    # Low disk forces graceful downgrade from Tier 3 to Tier 0
    low_disk = HardwareProfile(
        os_name="Linux",
        os_version="6.8",
        architecture="x86_64",
        cpu_model="Ryzen 9",
        cpu_cores_logical=16,
        ram_total_gb=32.0,
        ram_available_gb=24.0,
        disk_free_gb=4.0,
        gpus=(GPUInfo(name="RTX 4090", vendor="NVIDIA", vram_gb=24.0),),
    )
    downgraded = classify_hardware(low_disk)
    assert downgraded.tier == HardwareTier.TIER_0
    assert downgraded.disk_sufficient_for_local_ai is False
    assert "Espaço livre em disco" in downgraded.downgrade_reason
