"""Configuration loading, seeding and run-environment recording.

Every experiment saves its fully-resolved config plus the environment
record produced here, so a reported number can always be traced back to
the exact settings and library versions that produced it.
"""
from __future__ import annotations

import hashlib
import json
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as fh:
        cfg = yaml.safe_load(fh)
    if not isinstance(cfg, dict):
        raise ValueError(f"Config {path} did not parse to a mapping")
    return cfg


def config_hash(cfg: dict[str, Any]) -> str:
    """Stable SHA-256 of the canonical JSON form of a config."""
    canonical = json.dumps(cfg, sort_keys=True, default=str).encode()
    return hashlib.sha256(canonical).hexdigest()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        # CPU runs are deterministic given a fixed thread count; record it.
        torch.use_deterministic_algorithms(False)
    except ImportError:
        pass


def environment_record() -> dict[str, Any]:
    record: dict[str, Any] = {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "numpy": np.__version__,
    }
    for name in ("torch", "scipy", "pretty_midi", "mir_eval", "soundfile"):
        try:
            module = __import__(name)
            record[name] = getattr(module, "__version__", "unknown")
        except ImportError:
            record[name] = None
    try:
        import torch

        record["torch_threads"] = torch.get_num_threads()
        record["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        record["device"] = "cpu"
    return record


def get_device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"
