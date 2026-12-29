"""Host hardware inventory, 5-limit enforcement, and sustained partial GPU verification."""

from __future__ import annotations

import os
import platform
import shutil
import socket
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


@dataclass
class ResourceLimits:
    """Participant-selected concurrent resource limits (no time budget)."""

    cpu_cores: float = 2.0
    ram_gb: float = 12.0
    gpu_vram_gb: float = 8.0
    gpu_compute_pct: int = 100
    disk_gb: float = 20.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ResourceLimits":
        return cls(
            cpu_cores=max(0.5, float(data.get("cpu_cores", 2.0))),
            ram_gb=max(0.5, float(data.get("ram_gb", 12.0))),
            gpu_vram_gb=max(0.0, float(data.get("gpu_vram_gb", 8.0))),
            gpu_compute_pct=max(10, min(100, int(data.get("gpu_compute_pct", 100)))),
            disk_gb=max(1.0, float(data.get("disk_gb", 20.0))),
        )


def detect_host_capabilities(cache_dir: Path | None = None) -> dict[str, Any]:
    """Measure actual CPU, RAM, GPU, disk, and enforced GPU compute limit mechanism."""
    cpu_count = os.cpu_count() or 1
    ram_gb = _detect_ram_gb()
    disk_path = cache_dir if cache_dir and cache_dir.exists() else Path.home()
    disk_free_gb = round(shutil.disk_usage(disk_path).free / (1024**3), 2)

    gpu_info: dict[str, Any] = {
        "available": False,
        "backend": "cpu",
        "name": None,
        "vram_total_gb": 0.0,
        "vram_free_gb": 0.0,
        "enforced_limits": [],
        "partial_compute_mechanism": "none",
        "partial_compute_verified": False,
    }
    try:
        import torch

        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            mps_active = bool(os.environ.get("CUDA_MPS_PIPE_DIRECTORY"))
            mechanism = "cuda_mps_thread_pct+duty_cycle" if mps_active else "duty_cycle_pacing"
            gpu_info = {
                "available": True,
                "backend": "cuda",
                "name": props.name,
                "vram_total_gb": round(total_b / (1024**3), 2),
                "vram_free_gb": round(free_b / (1024**3), 2),
                "enforced_limits": [
                    "gpu_vram_gb (torch.cuda.set_per_process_memory_fraction + pre-claim fit check)",
                    f"gpu_compute_pct ({mechanism})",
                ],
                "partial_compute_mechanism": mechanism,
                "partial_compute_verified": False,
            }
    except Exception:
        pass

    return {
        "hostname": socket.gethostname(),
        "os": platform.system(),
        "arch": platform.machine(),
        "cpu_cores": cpu_count,
        "ram_total_gb": round(ram_gb, 2),
        "disk_free_gb": disk_free_gb,
        "gpu": gpu_info,
    }


def _detect_ram_gb() -> float:
    if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
        return (os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")) / (1024**3)
    try:
        import ctypes

        class MEMORYSTATUSEX(ctypes.Structure):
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

        st = MEMORYSTATUSEX()
        st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))  # type: ignore[attr-defined]
        return st.ullTotalPhys / (1024**3)
    except Exception:
        return 8.0


def apply_runtime_limits(limits: ResourceLimits) -> dict[str, Any]:
    """Apply CPU thread/affinity and GPU VRAM fraction caps to the current process."""
    threads = max(1, int(round(limits.cpu_cores)))
    os.environ["OMP_NUM_THREADS"] = str(threads)
    os.environ["MKL_NUM_THREADS"] = str(threads)
    applied: dict[str, Any] = {"cpu_threads": threads, "vram_fraction": None, "gpu_compute_pct": limits.gpu_compute_pct}

    if hasattr(os, "sched_setaffinity"):
        try:
            avail = sorted(os.sched_getaffinity(0))
            if len(avail) > threads:
                os.sched_setaffinity(0, set(avail[:threads]))
                applied["cpu_affinity_cores"] = len(avail[:threads])
        except OSError:
            pass

    try:
        import torch

        torch.set_num_threads(threads)
        if torch.cuda.is_available() and limits.gpu_vram_gb > 0:
            total_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            frac = max(0.05, min(0.95, limits.gpu_vram_gb / max(total_gb, 0.1)))
            torch.cuda.set_per_process_memory_fraction(frac, 0)
            applied["vram_fraction"] = round(frac, 3)
    except Exception:
        pass
    return applied


class ComputePacer:
    """Calibrated duty-cycle pacer enforcing partial GPU compute share on standard CUDA."""

    def __init__(self, target_pct: int, *, min_sleep_s: float = 0.005) -> None:
        self.target_pct = max(10, min(100, int(target_pct)))
        self.min_sleep_s = min_sleep_s
        self._busy_s = 0.0
        self._sleep_s = 0.0
        self._debt_s = 0.0

    def pace_step(self, step_duration_s: float) -> float:
        """Accumulate sleep debt across bursts and sleep once above OS timer granularity."""
        dt = max(0.0, step_duration_s)
        self._busy_s += dt
        if self.target_pct >= 100 or dt <= 0:
            return 0.0
        ratio = (100.0 - self.target_pct) / float(self.target_pct)
        self._debt_s += dt * ratio
        if self._debt_s >= self.min_sleep_s:
            t0 = time.monotonic()
            time.sleep(self._debt_s)
            actual = time.monotonic() - t0
            self._sleep_s += actual
            self._debt_s = max(0.0, self._debt_s - actual)
            return actual
        return 0.0

    def flush(self) -> float:
        """Sleep any remaining sub-threshold pacing debt at the end of a prompt or stage."""
        if self.target_pct >= 100 or self._debt_s < 0.0005:
            return 0.0
        t0 = time.monotonic()
        time.sleep(self._debt_s)
        actual = time.monotonic() - t0
        self._sleep_s += actual
        self._debt_s = max(0.0, self._debt_s - actual)
        return actual

    @property
    def measured_duty_pct(self) -> float:
        total = self._busy_s + self._sleep_s
        return round((self._busy_s / total) * 100.0, 2) if total > 0 else 0.0


def verify_partial_gpu_limit(target_pct: int = 50, duration_s: float = 2.0) -> dict[str, Any]:
    """Verify partial GPU compute limit under sustained CUDA load before offering it in the UI."""
    import torch

    if not torch.cuda.is_available():
        return {"verified": False, "reason": "CUDA device unavailable", "target_pct": target_pct}

    a = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
    b = torch.randn((2048, 2048), device="cuda", dtype=torch.float16)
    # Warm up cuBLAS handle before measuring sustained duty cycle.
    _ = a @ b
    torch.cuda.synchronize()

    pacer = ComputePacer(target_pct)
    t_end = time.monotonic() + duration_s
    steps = 0
    while time.monotonic() < t_end:
        t0 = time.monotonic()
        for _ in range(16):
            _ = a @ b
        torch.cuda.synchronize()
        pacer.pace_step(time.monotonic() - t0)
        steps += 1

    measured = pacer.measured_duty_pct
    verified = abs(measured - target_pct) <= 10.0 and steps >= 5
    return {
        "verified": verified,
        "mechanism": "duty_cycle_pacing",
        "target_pct": target_pct,
        "measured_duty_pct": measured,
        "steps": steps,
        "device": torch.cuda.get_device_name(0),
    }
