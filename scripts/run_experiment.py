#!/usr/bin/env python3
"""Run honest end-to-end experiments and record everything.

Default: synthetic pipeline-validation suite (clearly labelled):
  1. tiny one-batch overfit gate
  2. SSL masked-span pretraining on unlabelled train features
  3. supervised arms: {no-SSL, SSL} x {100%, 25%} labels

Each run writes results/<run_id>/{config.yaml,metrics.json,history.csv,
loss-curve.svg,checkpoint-manifest.json}; checkpoint binaries stay in
checkpoints/ (gitignored). Numbers from synthetic data validate the
pipeline only — they are NOT MAESTRO results.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import time
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from amt.config import config_hash, environment_record, load_config, set_seed
from amt.data.dataset import ClipDataset, collate, label_fraction_subset
from amt.data import load_splits
from amt.eval.metrics import aggregate_metrics, evaluate_notes, write_midi
from amt.features import FeatureConfig
from amt.models import Seq2SeqAMT
from amt.tokenisation import NoteTokeniser
from amt.train.checkpoint import save_checkpoint, write_manifest
from amt.train.loops import EarlyStopping, evaluate_loss, train_ssl_epoch, train_supervised_epoch
from amt.train.ssl import MaskedFeatureModel

ROOT = Path(__file__).resolve().parents[1]


def build_model(cfg: dict, tokeniser: NoteTokeniser, feature_dim: int) -> Seq2SeqAMT:
    m = cfg["model"]
    return Seq2SeqAMT(
        feature_dim=feature_dim, vocab_size=tokeniser.vocab_size,
        d_model=m["d_model"], n_encoder_layers=m["n_encoder_layers"],
        n_decoder_layers=m["n_decoder_layers"], n_heads=m["n_heads"],
        dim_feedforward=m["dim_feedforward"], dropout=m["dropout"],
    )


def loss_curve_svg(history: list[dict], path: Path, title: str) -> None:
    """Dependency-free SVG loss curve (text format, committable)."""
    series = [(k, [h[k] for h in history if k in h]) for k in ("train_loss", "val_loss", "ssl_mse")]
    series = [(k, v) for k, v in series if len(v) >= 2]
    if not series:
        return
    width, height, pad = 640, 360, 50
    ymax = max(max(v) for _, v in series) * 1.05
    xmax = max(len(v) for _, v in series) - 1
    colours = {"train_loss": "#2563eb", "val_loss": "#dc2626", "ssl_mse": "#059669"}
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
             f'<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{pad}" y="24" font-family="sans-serif" font-size="15">{title}</text>']
    for name, values in series:
        points = " ".join(
            f"{pad + (width - 2 * pad) * i / max(xmax, 1):.1f},"
            f"{height - pad - (height - 2 * pad) * v / ymax:.1f}"
            for i, v in enumerate(values)
        )
        lines.append(f'<polyline fill="none" stroke="{colours[name]}" stroke-width="2" points="{points}"/>')
        lines.append(f'<text x="{width - pad - 110}" y="{44 + 18 * len(lines) % 60}" '
                     f'font-family="sans-serif" font-size="12" fill="{colours[name]}">{name}</text>')
    lines.append(f'<text x="{pad}" y="{height - 12}" font-family="sans-serif" font-size="11">epoch</text>')
    lines.append("</svg>")
    path.write_text("\n".join(lines), encoding="utf-8")


def write_run(run_id: str, cfg: dict, metrics: dict, history: list[dict],
              checkpoint: Path | None, epoch: int, val_metric: float | None,
              data_source: str) -> Path:
    run_dir = ROOT / "results" / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    metrics = {**metrics, "run_id": run_id, "data_source": data_source,
               "config_hash": config_hash(cfg), "environment": environment_record()}
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    if history:
        with open(run_dir / "history.csv", "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=sorted({k for h in history for k in h}))
            writer.writeheader()
            writer.writerows(history)
        loss_curve_svg(history, run_dir / "loss-curve.svg", run_id)
    if checkpoint is not None:
        write_manifest(run_dir / "checkpoint-manifest.json", checkpoint,
                       run_id, cfg, epoch, val_metric, data_source)
    return run_dir


@torch.no_grad()
def evaluate_split(model, dataset: ClipDataset, tokeniser: NoteTokeniser,
                   clip_seconds: float) -> dict:
    model.eval()
    per_clip = []
    loader = DataLoader(dataset, batch_size=8, shuffle=False, collate_fn=collate)
    for batch in loader:
        decoded = model.greedy_decode(batch["features"], batch["feature_mask"], max_tokens=dataset.max_tokens)
        for tokens, ref in zip(decoded, batch["notes"]):
            est = tokeniser.decode(tokens)
            per_clip.append(evaluate_notes(ref, est, clip_seconds))
    return aggregate_metrics(per_clip)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(ROOT / "configs" / "smoke.yaml"))
    parser.add_argument("--prefix")
    parser.add_argument("--maestro-root", type=Path, help="Use a bounded subset of local MAESTRO v3 pairs")
    parser.add_argument("--check-data", action="store_true", help="Validate input without training")
    parser.add_argument("--features", choices=["logmel", "cqt"])
    parser.add_argument("--skip-overfit", action="store_true")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.maestro_root:
        from amt.data.maestro import select_local_subset
        folder = args.maestro_root.resolve()
        names, size = select_local_subset(folder, cfg["seed"])
        cfg["data"] = dict(source="maestro", maestro_root=str(folder),
                           clip_seconds=cfg["data"]["clip_seconds"], label_fractions=[1.0],
                           selected_audio=names, selected_bytes=size, excerpt_seconds=32)
        args.skip_overfit = True
        print(f"Local MAESTRO: {len(names)} pairs; {size:,} bytes including CSV", flush=True)
    if args.features:
        cfg["features"]["kind"] = args.features
    set_seed(cfg["seed"])
    torch.set_num_threads(4)
    data_source = cfg["data"]["source"]
    args.prefix = args.prefix or f"{data_source}-{time.strftime('%Y%m%d-%H%M%S')}"
    feature_cfg = FeatureConfig(**cfg["features"])
    tokeniser = NoteTokeniser(**{k: v for k, v in cfg["tokenisation"].items() if k != "max_tokens"})
    clip_seconds = cfg["data"]["clip_seconds"]

    clips = load_splits(cfg, ROOT)
    for split, items in clips.items():
        print(split, len({c.performance_id for c in items}), "performances,",
              len(items), "clips,", sum(len(c.notes) for c in items), "notes", flush=True)
    if args.check_data:
        return
    train_ds_full = ClipDataset(clips["train"], feature_cfg, tokeniser,
                                max_tokens=cfg["tokenisation"]["max_tokens"])
    normaliser = train_ds_full.normaliser
    val_ds = ClipDataset(clips["validation"], feature_cfg, tokeniser, normaliser,
                         max_tokens=cfg["tokenisation"]["max_tokens"])
    test_ds = ClipDataset(clips["test"], feature_cfg, tokeniser, normaliser,
                          max_tokens=cfg["tokenisation"]["max_tokens"])
    val_loader = DataLoader(val_ds, batch_size=cfg["train"]["batch_size"],
                            shuffle=False, collate_fn=collate)
    summary: dict[str, dict] = {}

    # 1) Tiny one-batch overfit gate -------------------------------------
    if not args.skip_overfit:
        set_seed(cfg["seed"])
        model = build_model(cfg, tokeniser, feature_cfg.feature_dim)
        batch = collate([train_ds_full[i] for i in range(min(8, len(train_ds_full)))])
        optimiser = torch.optim.AdamW(model.parameters(), lr=0.003)
        losses = []
        for _ in range(80):
            optimiser.zero_grad()
            tokens = batch["tokens"]
            logits = model(batch["features"], tokens[:, :-1], batch["feature_mask"])
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), tokens[:, 1:].reshape(-1), ignore_index=0)
            loss.backward()
            optimiser.step()
            losses.append(loss.item())
        run_id = f"{args.prefix}-overfit-gate"
        ckpt = save_checkpoint(ROOT / "checkpoints" / f"{run_id}.pt", model, optimiser,
                               80, cfg, losses[-1])
        metrics = {"gate": "one-batch overfit (80 steps)",
                   "initial_loss": losses[0], "final_loss": losses[-1],
                   "loss_decreased": bool(losses[-1] < losses[0]),
                   "parameters": model.parameter_count()}
        write_run(run_id, cfg, metrics, [{"step": i, "train_loss": l} for i, l in enumerate(losses)],
                  ckpt, 80, losses[-1], data_source)
        summary[run_id] = metrics
        print(run_id, metrics, flush=True)

    # 2) SSL pretraining --------------------------------------------------
    set_seed(cfg["seed"])
    ssl_base = build_model(cfg, tokeniser, feature_cfg.feature_dim)
    ssl_model = MaskedFeatureModel(ssl_base, feature_cfg.feature_dim)
    ssl_opt = torch.optim.AdamW(ssl_model.parameters(), lr=cfg["ssl"]["lr"],
                                weight_decay=cfg["train"]["weight_decay"])
    ssl_loader = DataLoader(train_ds_full, batch_size=cfg["ssl"]["batch_size"],
                            shuffle=True, collate_fn=collate,
                            generator=torch.Generator().manual_seed(cfg["seed"]))
    generator = torch.Generator().manual_seed(cfg["seed"] + 1)
    ssl_history, t0 = [], time.time()
    for epoch in range(cfg["ssl"]["epochs"]):
        stats = train_ssl_epoch(ssl_model, ssl_loader, ssl_opt,
                                cfg["ssl"]["mask_ratio"], cfg["ssl"]["mask_span_frames"], generator)
        ssl_history.append({"epoch": epoch, **stats})
        print(f"ssl epoch {epoch}: mse={stats['ssl_mse']:.4f}", flush=True)
    ssl_run = f"{args.prefix}-ssl-pretrain"
    ssl_ckpt = save_checkpoint(ROOT / "checkpoints" / f"{ssl_run}.pt", ssl_base, ssl_opt,
                               cfg["ssl"]["epochs"], cfg, ssl_history[-1]["ssl_mse"],
                               extra={"encoder_only_transfer": True})
    ssl_metrics = {"initial_ssl_mse": ssl_history[0]["ssl_mse"],
                   "final_ssl_mse": ssl_history[-1]["ssl_mse"],
                   "epochs": cfg["ssl"]["epochs"],
                   "unlabelled_clips": len(train_ds_full),
                   "seconds": round(time.time() - t0, 1),
                   "parameters": ssl_base.parameter_count()}
    write_run(ssl_run, cfg, ssl_metrics, ssl_history, ssl_ckpt,
              cfg["ssl"]["epochs"], ssl_history[-1]["ssl_mse"], data_source)
    summary[ssl_run] = ssl_metrics
    encoder_state = copy.deepcopy(ssl_base.encoder_state_dict())

    # 3) Supervised arms ---------------------------------------------------
    for use_ssl in (False, True):
        for fraction in cfg["data"].get("label_fractions", [1.0, 0.25, 0.1]):
            arm = f"{'ssl' if use_ssl else 'baseline'}-{int(fraction * 100)}pct"
            run_id = f"{args.prefix}-{arm}"
            set_seed(cfg["seed"])
            model = build_model(cfg, tokeniser, feature_cfg.feature_dim)
            if use_ssl:
                model.load_encoder_state_dict(encoder_state)
            subset = label_fraction_subset(clips["train"], fraction, seed=cfg["seed"])
            train_ds = ClipDataset(subset, feature_cfg, tokeniser, normaliser,
                                   max_tokens=cfg["tokenisation"]["max_tokens"])
            train_loader = DataLoader(train_ds, batch_size=cfg["train"]["batch_size"],
                                      shuffle=True, collate_fn=collate,
                                      generator=torch.Generator().manual_seed(cfg["seed"]))
            optimiser = torch.optim.AdamW(model.parameters(), lr=cfg["train"]["lr"],
                                          weight_decay=cfg["train"]["weight_decay"])
            stopper = EarlyStopping(cfg["train"]["early_stopping_patience"])
            history, best_state, best_epoch, t0 = [], None, -1, time.time()
            for epoch in range(cfg["train"]["epochs"]):
                train_stats = train_supervised_epoch(model, train_loader, optimiser,
                                                     cfg["train"]["label_smoothing"])
                val_stats = evaluate_loss(model, val_loader)
                history.append({"epoch": epoch,
                                "train_loss": train_stats["loss"],
                                "train_token_accuracy": train_stats["token_accuracy"],
                                "val_loss": val_stats["loss"],
                                "val_token_accuracy": val_stats["token_accuracy"]})
                is_best, should_stop = stopper.update(epoch, val_stats["loss"])
                if is_best:
                    best_state = copy.deepcopy(model.state_dict())
                    best_epoch = epoch
                print(f"{arm} epoch {epoch}: train={train_stats['loss']:.4f} "
                      f"val={val_stats['loss']:.4f}", flush=True)
                if should_stop:
                    break
            if best_state is not None:
                model.load_state_dict(best_state)
            val_metrics = evaluate_split(model, val_ds, tokeniser, clip_seconds)
            test_metrics = evaluate_split(model, test_ds, tokeniser, clip_seconds)
            ckpt = save_checkpoint(ROOT / "checkpoints" / f"{run_id}.pt", model, optimiser,
                                   best_epoch, cfg, stopper.best,
                                   extra={"arm": arm, "label_fraction": fraction,
                                          "normaliser": normaliser.state_dict(),
                                          "ssl_initialised": use_ssl})
            # Demo artefacts for the first test clip (local only, gitignored MIDI)
            first = collate([test_ds[0]])
            tokens = model.greedy_decode(first["features"], first["feature_mask"], max_tokens=test_ds.max_tokens)[0]
            write_midi(tokeniser.decode(tokens), ROOT / "checkpoints" / f"{run_id}-demo-predicted.mid")
            write_midi(test_ds[0]["notes"], ROOT / "checkpoints" / f"{run_id}-demo-reference.mid")
            metrics = {"arm": arm, "ssl_initialised": use_ssl, "label_fraction": fraction,
                       "labelled_train_clips": len(train_ds),
                       "best_epoch": best_epoch, "best_val_loss": stopper.best,
                       "epochs_run": len(history),
                       "validation": val_metrics, "test": test_metrics,
                       "seconds": round(time.time() - t0, 1),
                       "parameters": model.parameter_count()}
            write_run(run_id, cfg, metrics, history, ckpt, best_epoch, stopper.best, data_source)
            summary[run_id] = metrics
            print(run_id, "test note F1:", test_metrics.get("note_f1"), flush=True)

    (ROOT / "results" / f"{args.prefix}-summary.json").write_text(
        json.dumps({"data_source": data_source, "runs": summary}, indent=2), encoding="utf-8")
    print("DONE", list(summary))


if __name__ == "__main__":
    main()
