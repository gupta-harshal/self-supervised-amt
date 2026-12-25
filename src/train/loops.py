"""Supervised and SSL training loops with honest logging.

Checkpoint selection is by validation loss only — the test split is
never used for tuning, early stopping or model selection.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from amt.train.ssl import MaskedFeatureModel


def _supervised_batch_loss(model, batch, label_smoothing=0.0):
    tokens = batch["tokens"]
    logits = model(batch["features"], tokens[:, :-1], batch["feature_mask"])
    targets = tokens[:, 1:]
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
        ignore_index=0, label_smoothing=label_smoothing,
    )
    with torch.no_grad():
        predicted = logits.argmax(dim=-1)
        valid = targets != 0
        accuracy = (predicted[valid] == targets[valid]).float().mean().item() if valid.any() else 0.0
    return loss, accuracy


def train_supervised_epoch(model, loader: DataLoader, optimiser, label_smoothing=0.0) -> dict:
    model.train()
    total_loss, total_acc, n = 0.0, 0.0, 0
    for batch in loader:
        optimiser.zero_grad()
        loss, acc = _supervised_batch_loss(model, batch, label_smoothing)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimiser.step()
        total_loss += loss.item() * len(batch["clip_ids"])
        total_acc += acc * len(batch["clip_ids"])
        n += len(batch["clip_ids"])
    return {"loss": total_loss / max(n, 1), "token_accuracy": total_acc / max(n, 1)}


@torch.no_grad()
def evaluate_loss(model, loader: DataLoader) -> dict:
    model.eval()
    total_loss, total_acc, n = 0.0, 0.0, 0
    for batch in loader:
        loss, acc = _supervised_batch_loss(model, batch)
        total_loss += loss.item() * len(batch["clip_ids"])
        total_acc += acc * len(batch["clip_ids"])
        n += len(batch["clip_ids"])
    return {"loss": total_loss / max(n, 1), "token_accuracy": total_acc / max(n, 1)}


def train_ssl_epoch(ssl_model: MaskedFeatureModel, loader: DataLoader, optimiser,
                    mask_ratio=0.30, span=5, generator=None) -> dict:
    ssl_model.train()
    total, n = 0.0, 0
    for batch in loader:
        optimiser.zero_grad()
        loss, _ = ssl_model.loss(batch["features"], batch["feature_mask"],
                                 mask_ratio, span, generator)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(ssl_model.parameters(), 1.0)
        optimiser.step()
        total += loss.item() * len(batch["clip_ids"])
        n += len(batch["clip_ids"])
    return {"ssl_mse": total / max(n, 1)}


class EarlyStopping:
    """Track best validation loss; signal stop after `patience` bad epochs."""

    def __init__(self, patience: int = 6) -> None:
        self.patience = patience
        self.best = float("inf")
        self.best_epoch = -1
        self.bad_epochs = 0

    def update(self, epoch: int, val_loss: float) -> tuple[bool, bool]:
        """Returns (is_best, should_stop)."""
        if val_loss < self.best - 1e-6:
            self.best, self.best_epoch, self.bad_epochs = val_loss, epoch, 0
            return True, False
        self.bad_epochs += 1
        return False, self.bad_epochs >= self.patience
