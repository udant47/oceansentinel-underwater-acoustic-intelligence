"""Hardware and environment audit.

Every probe is best-effort: a missing tool (nvidia-smi, git, torch, tensorflow) is reported
as unavailable rather than raising, so the audit runs on any machine (local, Kaggle, Colab).
Heavy frameworks are only imported when installed, to check CUDA from the framework's view.
"""

from __future__ import annotations

import importlib.metadata as md
import importlib.util
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import psutil

GB = 1024**3
KEY_PACKAGES = (
    "numpy", "scipy", "soundfile", "PyYAML", "h5py", "psutil", "pytest",
    "torch", "torchaudio", "tensorflow", "tensorflow-hub", "transformers", "librosa", "mlflow", "wandb",
)


def _run(cmd: list[str], timeout: float = 20.0) -> tuple[int, str]:
    """Run a command, returning (returncode, stdout+stderr). Never raises."""
    exe = shutil.which(cmd[0])
    if exe is None:
        return 127, f"{cmd[0]} not found"
    try:
        proc = subprocess.run([exe, *cmd[1:]], capture_output=True, text=True, timeout=timeout)
        return proc.returncode, (proc.stdout + proc.stderr).strip()
    except (OSError, subprocess.TimeoutExpired) as exc:
        return 1, str(exc)


def cpu_info() -> dict[str, Any]:
    name = platform.processor() or "unknown"
    if sys.platform == "win32":
        code, out = _run(["powershell", "-NoProfile", "-Command",
                          "(Get-CimInstance Win32_Processor | Select-Object -First 1).Name"])
        if code == 0 and out:
            name = out.splitlines()[0].strip()
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text(errors="ignore").splitlines():
            if line.startswith("model name"):
                name = line.split(":", 1)[1].strip()
                break
    return {
        "model": name,
        "physical_cores": psutil.cpu_count(logical=False),
        "logical_cores": psutil.cpu_count(logical=True),
        "architecture": platform.machine(),
    }


def memory_info() -> dict[str, float]:
    vm = psutil.virtual_memory()
    return {"total_gb": round(vm.total / GB, 2), "available_gb": round(vm.available / GB, 2)}


def disk_info(path: Path) -> dict[str, Any]:
    du = shutil.disk_usage(path)
    return {"path": str(path), "total_gb": round(du.total / GB, 1),
            "used_gb": round(du.used / GB, 1), "free_gb": round(du.free / GB, 1)}


def nvidia_gpus() -> dict[str, Any]:
    code, out = _run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used,driver_version",
                      "--format=csv,noheader,nounits"])
    if code != 0:
        return {"available": False, "detail": out, "gpus": []}
    gpus = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 4:
            gpus.append({"name": parts[0], "vram_total_mb": int(float(parts[1])),
                         "vram_used_mb": int(float(parts[2])), "driver": parts[3]})
    _, header = _run(["nvidia-smi"])
    cuda_driver = None
    for token in header.split("|"):
        if "CUDA" in token and "Version" in token:
            cuda_driver = token.split(":")[-1].strip()
            break
    return {"available": bool(gpus), "gpus": gpus, "max_cuda_supported_by_driver": cuda_driver}


def python_info() -> dict[str, Any]:
    in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
    return {
        "version": platform.python_version(),
        "implementation": platform.python_implementation(),
        "executable": sys.executable,
        "in_virtualenv": in_venv,
        "prefix": sys.prefix,
        "conda_env": os.environ.get("CONDA_DEFAULT_ENV"),
    }


def package_versions(names: tuple[str, ...] = KEY_PACKAGES) -> dict[str, str | None]:
    out: dict[str, str | None] = {}
    for n in names:
        try:
            out[n] = md.version(n)
        except md.PackageNotFoundError:
            out[n] = None
    return out


def installed_package_count() -> int:
    return sum(1 for _ in md.distributions())


def dependency_conflicts() -> dict[str, Any]:
    code, out = _run([sys.executable, "-m", "pip", "check"], timeout=60)
    return {"ok": code == 0, "detail": out}


def torch_info() -> dict[str, Any]:
    if importlib.util.find_spec("torch") is None:
        return {"installed": False}
    try:
        import torch

        info: dict[str, Any] = {"installed": True, "version": torch.__version__,
                                "cuda_available": torch.cuda.is_available(),
                                "cuda_build": torch.version.cuda}
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            info.update(device=props.name, vram_gb=round(props.total_memory / GB, 2),
                        bf16_supported=torch.cuda.is_bf16_supported())
        return info
    except Exception as exc:  # broken install should be reported, not crash the audit
        return {"installed": True, "error": repr(exc)}


def tensorflow_info() -> dict[str, Any]:
    if importlib.util.find_spec("tensorflow") is None:
        return {"installed": False}
    try:
        import tensorflow as tf

        return {"installed": True, "version": tf.__version__,
                "gpus": [d.name for d in tf.config.list_physical_devices("GPU")]}
    except Exception as exc:
        return {"installed": True, "error": repr(exc)}


def git_info(path: Path) -> dict[str, Any]:
    code, version = _run(["git", "--version"])
    if code != 0:
        return {"available": False}
    _, name = _run(["git", "config", "--get", "user.name"])
    rc, inside = _run(["git", "-C", str(path), "rev-parse", "--is-inside-work-tree"])
    info: dict[str, Any] = {"available": True, "version": version, "user_name_set": bool(name),
                            "is_repo": rc == 0 and inside == "true"}
    if info["is_repo"]:
        _, commit = _run(["git", "-C", str(path), "rev-parse", "--short", "HEAD"])
        _, remotes = _run(["git", "-C", str(path), "remote"])
        info.update(commit=commit if "fatal" not in commit else None, remotes=remotes.split())
    return info  # e-mail intentionally not collected


def find_virtualenvs(path: Path) -> list[str]:
    return sorted(str(p.parent) for p in path.glob("*/pyvenv.cfg"))


def workspace_listing(path: Path, max_entries: int = 60) -> list[str]:
    skip = {".venv", ".git", "__pycache__", ".pytest_cache"}
    entries = sorted(p.name + ("/" if p.is_dir() else "") for p in path.iterdir() if p.name not in skip)
    return entries[:max_entries]


def os_info() -> dict[str, str]:
    """OS details. Corrects Python <3.12 reporting Windows 11 (build >= 22000) as Windows 10."""
    release, desc = platform.release(), platform.platform()
    if sys.platform == "win32":
        build = sys.getwindowsversion().build
        if build >= 22000:
            release = "11"
        desc = f"Windows {release} (build {build}, {platform.machine()})"
    return {"system": platform.system(), "release": release, "version": platform.version(), "platform": desc}


def run_audit(project_root: Path) -> dict[str, Any]:
    """Collect the full audit as a JSON-serialisable dict."""
    return {
        "os": os_info(),
        "python": python_info(),
        "cpu": cpu_info(),
        "memory": memory_info(),
        "disk": disk_info(project_root),
        "gpu": nvidia_gpus(),
        "torch": torch_info(),
        "tensorflow": tensorflow_info(),
        "packages": package_versions(),
        "installed_package_count": installed_package_count(),
        "dependency_check": dependency_conflicts(),
        "git": git_info(project_root),
        "virtualenvs_in_project": find_virtualenvs(project_root),
        "workspace": workspace_listing(project_root),
    }


def format_audit(a: dict[str, Any]) -> str:
    """Render the audit as readable Markdown."""
    g = a["gpu"]
    gpu_lines = [f"- {x['name']}: {x['vram_total_mb']} MiB VRAM, driver {x['driver']}" for x in g["gpus"]] or [
        f"- none detected ({g.get('detail', '')})"]
    t, tf = a["torch"], a["tensorflow"]
    pk = "\n".join(f"| {k} | {v or 'not installed'} |" for k, v in a["packages"].items())
    return "\n".join([
        "# OceanSentinel hardware and environment audit", "",
        "## System",
        f"- OS: {a['os']['platform']}",
        f"- CPU: {a['cpu']['model']} ({a['cpu']['physical_cores']} cores / {a['cpu']['logical_cores']} threads)",
        f"- RAM: {a['memory']['total_gb']} GB total, {a['memory']['available_gb']} GB available",
        f"- Disk ({a['disk']['path']}): {a['disk']['free_gb']} GB free of {a['disk']['total_gb']} GB", "",
        "## GPU", *gpu_lines,
        f"- Max CUDA version supported by driver: {g.get('max_cuda_supported_by_driver')}", "",
        "## Python",
        f"- Python {a['python']['version']} at `{a['python']['executable']}`",
        f"- Virtual environment active: {a['python']['in_virtualenv']}",
        f"- Virtualenvs in project: {', '.join(a['virtualenvs_in_project']) or 'none'}",
        f"- Installed distributions: {a['installed_package_count']}",
        f"- pip check: {'no conflicts' if a['dependency_check']['ok'] else a['dependency_check']['detail']}", "",
        "## Frameworks",
        f"- PyTorch: {t.get('version', 'not installed')}"
        + (f", CUDA available: {t.get('cuda_available')}" if t.get("installed") else ""),
        f"- TensorFlow: {tf.get('version', 'not installed')}"
        + (f", GPUs: {tf.get('gpus')}" if tf.get("installed") else ""), "",
        "## Key packages", "| package | version |", "|---|---|", pk, "",
        "## Git",
        f"- {a['git'].get('version', 'git not available')}; user.name set: {a['git'].get('user_name_set')}; "
        f"project is a repo: {a['git'].get('is_repo')}", "",
        "## Workspace (top level)", *(f"- {e}" for e in a["workspace"]), "",
    ])
