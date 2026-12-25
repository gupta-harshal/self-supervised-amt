import pytest
import torch

from amt.eval.metrics import evaluate_notes, frame_f1, write_midi
from amt.models import Seq2SeqAMT
from amt.tokenisation import NoteEvent
from amt.train.checkpoint import load_checkpoint, save_checkpoint, sha256_file, write_manifest
from amt.train.ssl import MaskedFeatureModel, span_mask


def test_span_mask_coverage_and_contiguity():
    mask = span_mask(4, 200, mask_ratio=0.30, span=5,
                     generator=torch.Generator().manual_seed(0))
    coverage = mask.float().mean().item()
    assert 0.28 <= coverage <= 0.40
    # Spans: most masked frames have a masked neighbour (not isolated points).
    neighbours = mask[:, 1:] & mask[:, :-1]
    assert neighbours.float().mean() > 0.15


def test_ssl_loss_finite_and_encoder_transfer():
    model = Seq2SeqAMT(feature_dim=129, vocab_size=507, d_model=64,
                       n_encoder_layers=2, n_decoder_layers=2, n_heads=4,
                       dim_feedforward=128, dropout=0.0)
    ssl = MaskedFeatureModel(model, 129)
    loss, masked = ssl.loss(torch.randn(2, 60, 129),
                            generator=torch.Generator().manual_seed(0))
    assert torch.isfinite(loss) and masked.any()
    loss.backward()
    # Encoder weights receive gradient; regression head is SSL-only.
    assert model.input_projection.weight.grad is not None
    fresh = Seq2SeqAMT(feature_dim=129, vocab_size=507, d_model=64,
                       n_encoder_layers=2, n_decoder_layers=2, n_heads=4,
                       dim_feedforward=128, dropout=0.0)
    fresh.load_encoder_state_dict(model.encoder_state_dict())  # no missing encoder keys


def test_metrics_perfect_and_empty():
    notes = [NoteEvent(60, 0.0, 0.5, 80), NoteEvent(64, 0.5, 1.0, 80)]
    perfect = evaluate_notes(notes, notes)
    assert perfect["note_f1"] == 1.0 and perfect["note_with_offset_f1"] == 1.0
    assert perfect["frame_f1"] == 1.0
    empty = evaluate_notes(notes, [])
    assert empty["note_f1"] == 0.0 and empty["frame_f1"] == 0.0


def test_metrics_onset_tolerance_boundary():
    ref = [NoteEvent(60, 1.0, 1.5, 80)]
    within = evaluate_notes(ref, [NoteEvent(60, 1.049, 1.55, 80)])
    outside = evaluate_notes(ref, [NoteEvent(60, 1.06, 1.56, 80)])
    assert within["note_f1"] == 1.0      # 49 ms < 50 ms tolerance
    assert outside["note_f1"] == 0.0     # 60 ms > 50 ms tolerance
    wrong_pitch = evaluate_notes(ref, [NoteEvent(72, 1.0, 1.5, 80)])  # octave error
    assert wrong_pitch["note_f1"] == 0.0


def test_frame_f1_hand_computed():
    ref = [NoteEvent(60, 0.0, 0.04, 80)]          # frames 0,1
    est = [NoteEvent(60, 0.0, 0.02, 80)]          # frame 0 only
    # TP=1, FP=0, FN=1 -> P=1, R=0.5, F1=2/3
    assert frame_f1(ref, est) == pytest.approx(2 / 3)


def test_checkpoint_round_trip_and_manifest(tmp_path):
    model = Seq2SeqAMT(feature_dim=129, vocab_size=507, d_model=64,
                       n_encoder_layers=1, n_decoder_layers=1, n_heads=4,
                       dim_feedforward=128, dropout=0.0)
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    cfg = {"seed": 42}
    ckpt = save_checkpoint(tmp_path / "m.pt", model, optimiser, epoch=3,
                           config=cfg, val_metric=1.23)
    fresh = Seq2SeqAMT(feature_dim=129, vocab_size=507, d_model=64,
                       n_encoder_layers=1, n_decoder_layers=1, n_heads=4,
                       dim_feedforward=128, dropout=0.0)
    loaded = load_checkpoint(ckpt, fresh)
    assert loaded["epoch"] == 3 and loaded["val_metric"] == 1.23
    for a, b in zip(model.parameters(), fresh.parameters()):
        assert torch.equal(a, b)
    manifest = write_manifest(tmp_path / "manifest.json", ckpt, "run-x", cfg, 3, 1.23, "synthetic")
    assert manifest["checkpoint_sha256"] == sha256_file(ckpt)
    assert manifest["checkpoint_bytes"] > 0


def test_write_midi(tmp_path):
    path = write_midi([NoteEvent(60, 0.0, 0.5, 90)], tmp_path / "out.mid")
    assert path.exists() and path.stat().st_size > 0
