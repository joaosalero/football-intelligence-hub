"""Cross-platform hardware profiler (Windows, Linux, macOS) using safe probes."""

from __future__ import annotations

import ctypes
import json
import os
import platform
import shutil
import subprocess
from collections.abc import Callable
from pathlib import Path

from .schemas import GPUInfo, HardwareProfile


CommandRunner = Callable[[list[str], float], tuple[int, str]]
WhichLookup = Callable[[str], str | None]


def _default_run_command(args: list[str], timeout_seconds: float = 5.0) -> tuple[int, str]:
    """Execute a fixed argument list safely without shell=True."""
    try:
        completed = subprocess.run(
            args,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
            check=False,
            shell=False,
        )
        return completed.returncode, completed.stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return 1, ""


def _detect_ram_gb(
    os_name: str,
    run_command: CommandRunner,
) -> tuple[float, float, str | None]:
    """Detect total and available RAM in GiB across OSes."""
    try:
        import psutil  # type: ignore[import-not-found]

        mem = psutil.virtual_memory()
        return mem.total / (1024**3), mem.available / (1024**3), None
    except ImportError:
        pass

    lowered = os_name.lower()
    if lowered == "linux":
        meminfo = Path("/proc/meminfo")
        if meminfo.is_file():
            try:
                values: dict[str, int] = {}
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    parts = line.split(":")
                    if len(parts) == 2:
                        num = parts[1].strip().split()[0]
                        if num.isdigit():
                            values[parts[0].strip()] = int(num)
                total_kb = values.get("MemTotal", 0)
                avail_kb = values.get("MemAvailable", values.get("MemFree", 0))
                if total_kb > 0:
                    return total_kb / (1024**2), avail_kb / (1024**2), None
            except OSError:
                pass

    if lowered == "darwin":
        code, out = run_command(["sysctl", "-n", "hw.memsize"], 3.0)
        if code == 0 and out.isdigit():
            total_gb = int(out) / (1024**3)
            return total_gb, total_gb * 0.5, "Memória disponível estimada no macOS."

    if lowered == "windows":
        try:
            class _MemoryStatusEx(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MemoryStatusEx()
            stat.dwLength = ctypes.sizeof(_MemoryStatusEx)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return stat.ullTotalPhys / (1024**3), stat.ullAvailPhys / (1024**3), None
        except (AttributeError, OSError):
            pass

    return 0.0, 0.0, "Não foi possível detectar a memória RAM automaticamente."


def _detect_nvidia_gpus(
    run_command: CommandRunner,
    which: WhichLookup,
) -> list[GPUInfo]:
    if not which("nvidia-smi"):
        return []
    code, out = run_command(
        [
            "nvidia-smi",
            "--query-gpu=name,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ],
        5.0,
    )
    if code != 0 or not out:
        return []
    gpus: list[GPUInfo] = []
    for line in out.splitlines():
        parts = [item.strip() for item in line.split(",")]
        if len(parts) < 2:
            continue
        name = parts[0]
        try:
            vram_mb = float(parts[1])
        except ValueError:
            vram_mb = 0.0
        driver = parts[2] if len(parts) >= 3 else ""
        gpus.append(
            GPUInfo(
                name=name,
                vendor="NVIDIA",
                vram_gb=round(vram_mb / 1024.0, 2),
                unified_memory=False,
                driver_version=driver,
            )
        )
    return gpus


def _detect_rocm_gpus(
    run_command: CommandRunner,
    which: WhichLookup,
) -> list[GPUInfo]:
    if not which("rocm-smi"):
        return []
    code, out = run_command(
        ["rocm-smi", "--showproductname", "--showmeminfo", "vram", "--json"],
        5.0,
    )
    if code != 0 or not out:
        return []
    try:
        payload = json.loads(out)
    except json.JSONDecodeError:
        return []
    if not isinstance(payload, dict):
        return []

    gpus: list[GPUInfo] = []
    for card_data in payload.values():
        if not isinstance(card_data, dict):
            continue
        name = str(card_data.get("Card series") or card_data.get("Card model") or "AMD ROCm GPU")
        raw_bytes = card_data.get("VRAM Total Memory (B)", 0)
        try:
            vram_gb = float(raw_bytes) / (1024**3)
        except (TypeError, ValueError):
            vram_gb = 0.0
        gpus.append(
            GPUInfo(
                name=name,
                vendor="AMD",
                vram_gb=round(vram_gb, 2),
                unified_memory=False,
            )
        )
    return gpus


def detect_hardware(
    *,
    disk_path: str | Path = ".",
    run_command: CommandRunner | None = None,
    which: WhichLookup | None = None,
    os_name_override: str | None = None,
    arch_override: str | None = None,
) -> HardwareProfile:
    """Profile host CPU, RAM, GPU/VRAM, and free disk space deterministically."""
    runner = run_command or _default_run_command
    locator = which or shutil.which

    os_name = os_name_override or platform.system() or "Unknown"
    os_version = platform.release() or ""
    architecture = arch_override or platform.machine() or "unknown"
    cpu_model = platform.processor() or architecture
    cpu_cores_logical = os.cpu_count() or 1
    is_apple_silicon = os_name.lower() == "darwin" and architecture.lower() in {"arm64", "aarch64"}

    notes: list[str] = []
    ram_total_gb, ram_available_gb, ram_note = _detect_ram_gb(os_name, runner)
    if ram_note:
        notes.append(ram_note)

    try:
        usage = shutil.disk_usage(Path(disk_path).expanduser().resolve())
        disk_free_gb = usage.free / (1024**3)
    except OSError:
        disk_free_gb = 0.0
        notes.append("Não foi possível medir o espaço livre em disco.")

    gpus: list[GPUInfo] = []
    gpus.extend(_detect_nvidia_gpus(runner, locator))
    if not gpus:
        gpus.extend(_detect_rocm_gpus(runner, locator))

    if is_apple_silicon and not gpus and ram_total_gb > 0:
        # Apple Silicon shares unified memory with Metal GPU (~70% conservative budget).
        gpus.append(
            GPUInfo(
                name="Apple Silicon (Metal Unified Memory)",
                vendor="Apple",
                vram_gb=round(ram_total_gb * 0.70, 2),
                unified_memory=True,
            )
        )
        notes.append("Apple Silicon detectado: usando memória unificada compartilhada (Metal).")

    if not gpus:
        notes.append("Nenhuma GPU dedicada NVIDIA/AMD/Apple Silicon detectada; modo CPU/API.")

    return HardwareProfile(
        os_name=os_name,
        os_version=os_version,
        architecture=architecture,
        cpu_model=cpu_model,
        cpu_cores_logical=cpu_cores_logical,
        ram_total_gb=round(ram_total_gb, 2),
        ram_available_gb=round(ram_available_gb, 2),
        disk_free_gb=round(disk_free_gb, 2),
        gpus=tuple(gpus),
        is_apple_silicon=is_apple_silicon,
        detection_notes=tuple(notes),
    )
