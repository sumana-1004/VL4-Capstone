"""Reproducibility helpers: seeding, hashing, git metadata, and manifests."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import platform
import random
import subprocess
from typing import Any


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    random.seed(seed)

    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass

    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute the SHA-256 hex digest of a file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {file_path}")

    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def get_git_commit(repo_dir: str | Path) -> dict[str, Any]:
    """Return current git commit hash, short hash, branch, and dirty flag."""
    repo_path = Path(repo_dir)
    info: dict[str, Any] = {
        "commit": None,
        "short_commit": None,
        "branch": None,
        "dirty": None,
    }
    try:
        commit = subprocess.check_output(
            ["git", "-C", str(repo_path), "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        short_commit = subprocess.check_output(
            ["git", "-C", str(repo_path), "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        branch = subprocess.check_output(
            ["git", "-C", str(repo_path), "rev-parse", "--abbrev-ref", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        status = subprocess.check_output(
            ["git", "-C", str(repo_path), "status", "--porcelain"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        info = {
            "commit": commit,
            "short_commit": short_commit,
            "branch": branch,
            "dirty": bool(status),
        }
    except (OSError, subprocess.SubprocessError):
        pass
    return info


def _pkg_version(name: str) -> str | None:
    try:
        module = importlib.import_module(name)
        return getattr(module, "__version__", "unknown")
    except Exception:
        return None


def collect_environment_info() -> dict[str, Any]:
    """Collect runtime software and hardware metadata for run manifests."""
    packages = {
        name: _pkg_version(name)
        for name in (
            "torch",
            "torchvision",
            "transformers",
            "bitsandbytes",
            "accelerate",
            "datasets",
            "huggingface_hub",
            "numpy",
            "pandas",
            "PIL",
            "sklearn",
        )
    }

    hardware: dict[str, Any] = {
        "cuda_available": False,
        "mps_available": False,
        "gpu_name": None,
        "gpu_memory_gb": None,
        "cuda_version": None,
    }
    try:
        import torch

        cuda_ok = bool(torch.cuda.is_available())
        mps_ok = bool(
            getattr(torch.backends, "mps", None)
            and torch.backends.mps.is_available()
        )
        hardware["cuda_available"] = cuda_ok
        hardware["mps_available"] = mps_ok
        hardware["cuda_version"] = torch.version.cuda
        if cuda_ok:
            props = torch.cuda.get_device_properties(0)
            hardware["gpu_name"] = torch.cuda.get_device_name(0)
            hardware["gpu_memory_gb"] = round(props.total_memory / (1024**3), 2)
    except ImportError:
        pass

    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "packages": packages,
        "hardware": hardware,
    }


def write_manifest(path: str | Path, payload: dict[str, Any]) -> Path:
    """Atomically write a JSON manifest file with NaN/Inf disabled."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")

    serialized = json.dumps(
        payload,
        indent=2,
        ensure_ascii=False,
        allow_nan=False,
    )
    with tmp_path.open("w", encoding="utf-8") as handle:
        handle.write(serialized + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp_path, target)
    return target


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load a JSON manifest file."""
    target = Path(path)
    with target.open("r", encoding="utf-8") as handle:
        return json.load(handle)
