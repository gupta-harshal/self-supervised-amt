"""Checkpoint save/load + committed manifests.

Checkpoint binaries (.pt) are gitignored and cannot be snapshot-pushed;
instead every checkpoint gets a JSON manifest (run id, config hash,
epoch, validation metric, file size, SHA-256) committed under results/,
so the exact artefact behind any number is identifiable and verifiable.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from amt.config import config_hash, environment_record


def save_checkpoint(
    path: str | Path,
    model: torch.nn.Module,
    optimiser: torch.optim.Optimizer | None,
    epoch: int,
    config: dict[str, Any],
    val_metric: float | None,
    extra: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimiser_state_dict": optimiser.state_dict() if optimiser else None,
        "epoch": epoch,
        "config": config,
        "config_hash": config_hash(config),
        "val_metric": val_metric,
        "extra": extra or {},
    }, path)
    return path


def load_checkpoint(path: str | Path, model: torch.nn.Module | None = None) -> dict[str, Any]:
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if model is not None:
        model.load_state_dict(checkpoint["model_state_dict"])
    return checkpoint


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(
    manifest_path: str | Path,
    checkpoint_path: str | Path,
    run_id: str,
    config: dict[str, Any],
    epoch: int,
    val_metric: float | None,
    data_source: str,
) -> dict[str, Any]:
    checkpoint_path = Path(checkpoint_path)
    manifest = {
        "run_id": run_id,
        "data_source": data_source,
        "checkpoint_file": checkpoint_path.name,
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "checkpoint_sha256": sha256_file(checkpoint_path),
        "epoch": epoch,
        "val_metric": val_metric,
        "config_hash": config_hash(config),
        "config": config,
        "environment": environment_record(),
        "note": "Checkpoint binary is stored locally (gitignored); this manifest "
                "identifies and verifies it. Regenerate via the run's config.",
    }
    manifest_path = Path(manifest_path)
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
