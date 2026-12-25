#!/usr/bin/env python3
"""Regenerate the metrics table from a named checkpoint + its saved config.

Usage:
    python scripts/evaluate.py --run-id 2026-12-25-synthetic-baseline-100pct

Reads results/<run_id>/config.yaml and checkpoints/<run_id>.pt, rebuilds
the (synthetic) test split deterministically from the config seed, and
prints mir_eval note P/R/F1. This is the reproducibility gate: the
printed table must match results/<run_id>/metrics.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import sys

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from amt.config import load_config, set_seed
from amt.data.dataset import ClipDataset
from amt.data.synthetic import synthetic_clips
from amt.features import FeatureConfig
from amt.tokenisation import NoteTokeniser
from amt.train.checkpoint import load_checkpoint
from scripts.run_experiment import build_model, evaluate_split

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--split", default="test", choices=["validation", "test"])
    args = parser.parse_args()

    cfg = load_config(ROOT / "results" / args.run_id / "config.yaml")
    set_seed(cfg["seed"])
    feature_cfg = FeatureConfig(**cfg["features"])
    tokeniser = NoteTokeniser(**{k: v for k, v in cfg["tokenisation"].items() if k != "max_tokens"})
    syn = cfg["data"]["synthetic"]
    clips = synthetic_clips(syn["train_performances"], syn["val_performances"],
                            syn["test_performances"], seed=cfg["seed"],
                            clip_seconds=cfg["data"]["clip_seconds"])
    train_ds = ClipDataset(clips["train"], feature_cfg, tokeniser,
                           max_tokens=cfg["tokenisation"]["max_tokens"])
    split_ds = ClipDataset(clips[args.split], feature_cfg, tokeniser,
                           train_ds.normaliser,
                           max_tokens=cfg["tokenisation"]["max_tokens"])
    model = build_model(cfg, tokeniser, feature_cfg.feature_dim)
    checkpoint = load_checkpoint(ROOT / "checkpoints" / f"{args.run_id}.pt", model)
    metrics = evaluate_split(model, split_ds, tokeniser, cfg["data"]["clip_seconds"])
    print(json.dumps({"run_id": args.run_id, "split": args.split,
                      "checkpoint_epoch": checkpoint["epoch"],
                      "data_source": "synthetic (pipeline validation only — NOT MAESTRO)",
                      **metrics}, indent=2))


if __name__ == "__main__":
    main()
