"""What the numbers were measured on, and which device the models run on."""

import os
import platform
import subprocess
import time
from functools import cache
from importlib.metadata import version

import psutil

THREADS = min(4, os.cpu_count() or 1)
LIBRARIES = ("torch", "numpy", "matplotlib", "psutil")


def pick_device() -> str:
    """Apple's GPU (MPS) when PyTorch can use it, otherwise the CPU. Override with HYBRID_DEVICE."""
    forced = os.environ.get("HYBRID_DEVICE")
    if forced:
        return forced
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


@cache
def device() -> str:
    return pick_device()


def synchronize(dev: str) -> None:
    import torch

    if dev == "mps":
        torch.mps.synchronize()
    elif dev == "cuda":
        torch.cuda.synchronize()


def describe_machine() -> dict[str, object]:
    return {
        "cpu": _cpu_name(),
        "memory_gb": round(psutil.virtual_memory().total / 1e9, 1),
        "threads_used": THREADS,
        "os": platform.system(),
        "os_version": platform.mac_ver()[0] or platform.release(),
        "python": platform.python_version(),
        "device": device(),
        **{name: version(name) for name in LIBRARIES},
        "device_check": compare_devices(),
    }


def compare_devices() -> dict[str, object]:
    """Time the same training steps of a small 3:1 hybrid model on the CPU and on Apple's GPU."""
    import torch

    from .attention import ModelConfig, build_model

    torch.set_num_threads(THREADS)
    steps, batch, length = 30, 32, 128
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    report: dict[str, object] = {
        "model": "3:1 Hybrid",
        "steps": steps,
        "batch": batch,
        "length": length,
    }
    for dev in devices:
        torch.manual_seed(0)
        model = build_model("3:1 Hybrid", ModelConfig(vocab_size=64, max_len=length)).to(dev)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        tokens = torch.randint(0, 64, (batch, length + 1), device=dev)

        def run(n: int, model: torch.nn.Module = model, opt: torch.optim.Optimizer = opt,
                tokens: torch.Tensor = tokens) -> None:
            for _ in range(n):
                loss = torch.nn.functional.cross_entropy(
                    model(tokens[:, :-1]).reshape(-1, 64), tokens[:, 1:].reshape(-1)
                )
                opt.zero_grad()
                loss.backward()
                opt.step()

        run(3)  # warm-up
        synchronize(dev)
        start = time.perf_counter()
        run(steps)
        synchronize(dev)
        report[f"{dev}_seconds"] = round(time.perf_counter() - start, 2)
    if "mps_seconds" in report:
        report["mps_speedup"] = round(
            float(report["cpu_seconds"]) / float(report["mps_seconds"]), 1  # type: ignore[arg-type]
        )
    return report


def peak_memory_mb() -> float:
    """Highest memory this process has used so far, in MB."""
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if platform.system() == "Darwin" else peak / 1e3


def _cpu_name() -> str:
    if platform.system() == "Darwin":
        try:
            out = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
            ).strip()
            if out:
                return out
        except OSError:
            pass
    return platform.processor() or platform.machine()
