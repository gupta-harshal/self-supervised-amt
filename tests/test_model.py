import torch

from amt.models import Seq2SeqAMT


def small_model() -> Seq2SeqAMT:
    return Seq2SeqAMT(feature_dim=129, vocab_size=507, d_model=64,
                      n_encoder_layers=2, n_decoder_layers=2, n_heads=4,
                      dim_feedforward=128, dropout=0.0)


def test_forward_shapes_and_finite_logits():
    model = small_model().eval()
    features = torch.randn(2, 50, 129)
    tokens = torch.randint(0, 507, (2, 21))
    tokens[:, 0] = 1
    with torch.no_grad():
        logits = model(features, tokens)
    assert logits.shape == (2, 21, 507)
    assert torch.isfinite(logits).all()


def test_causal_mask_blocks_future():
    model = small_model().eval()
    features = torch.randn(1, 30, 129)
    tokens_a = torch.tensor([[1, 10, 20, 30, 40]])
    tokens_b = torch.tensor([[1, 10, 20, 99, 40]])  # differs at position 3
    with torch.no_grad():
        la, lb = model(features, tokens_a), model(features, tokens_b)
    # Logits at positions < 3 must not depend on the token at position 3.
    assert torch.allclose(la[:, :3], lb[:, :3], atol=1e-5)
    assert not torch.allclose(la[:, 3], lb[:, 3], atol=1e-5)


def test_padding_mask_ignored():
    model = small_model().eval()
    features = torch.randn(1, 40, 129)
    mask = torch.zeros(1, 40, dtype=torch.bool)
    mask[:, 30:] = True
    corrupted = features.clone()
    corrupted[:, 30:] = 100.0
    with torch.no_grad():
        a = model.encode(features, mask)
        b = model.encode(corrupted, mask)
    assert torch.allclose(a[:, :30], b[:, :30], atol=1e-4)


def test_greedy_decode_terminates():
    model = small_model()
    out = model.greedy_decode(torch.randn(2, 40, 129), max_tokens=32)
    assert len(out) == 2
    assert all(row[0] == 1 and len(row) <= 32 for row in out)


def test_encoder_transfer_round_trip():
    source, target = small_model(), small_model()
    target.load_encoder_state_dict(source.encoder_state_dict())
    for (k1, v1), (k2, v2) in zip(source.encoder_state_dict().items(),
                                  target.encoder_state_dict().items()):
        assert k1 == k2 and torch.equal(v1, v2)
    # Decoder weights are untouched by encoder transfer.
    assert not torch.equal(source.token_embedding.weight, target.token_embedding.weight)


def test_default_architecture_parameter_count():
    model = Seq2SeqAMT()  # 4+4 layers, d_model 256
    assert 4_000_000 < model.parameter_count() < 15_000_000
