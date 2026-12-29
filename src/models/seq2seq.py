"""Transformer encoder-decoder for AMT (default: 4+4 layers, d_model 256).

Encoder: linear projection of 129-dim feature frames -> d_model,
sinusoidal positional encoding, TransformerEncoder with padding mask.
A learned mask embedding lives here (not in the SSL head) so masked-span
pretraining and fine-tuning share the exact encoder weights — that is
what makes the with/without-SSL comparison an apples-to-apples ablation.

Decoder: token embedding + sinusoidal positions, causal mask, cross-
attention to encoder memory, linear head to the note-token vocabulary.
Training is teacher-forced cross-entropy; inference is greedy decoding
until EOS (beam search is a documented January improvement).
"""
from __future__ import annotations

import math

import torch
from torch import nn


class SinusoidalPositional(nn.Module):
    def __init__(self, d_model: int, max_len: int = 4096) -> None:
        super().__init__()
        positions = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        table = torch.zeros(max_len, d_model)
        table[:, 0::2] = torch.sin(positions * div)
        table[:, 1::2] = torch.cos(positions * div[: table[:, 1::2].shape[1]])
        self.register_buffer("table", table, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.table[: x.shape[1]].unsqueeze(0)


class Seq2SeqAMT(nn.Module):
    def __init__(
        self,
        feature_dim: int = 129,
        vocab_size: int = 507,
        d_model: int = 256,
        n_encoder_layers: int = 4,
        n_decoder_layers: int = 4,
        n_heads: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.vocab_size = vocab_size
        self.input_projection = nn.Linear(feature_dim, d_model)
        self.mask_embedding = nn.Parameter(torch.zeros(d_model))
        nn.init.normal_(self.mask_embedding, std=0.02)
        self.encoder_pos = SinusoidalPositional(d_model)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model, n_heads, dim_feedforward, dropout, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, n_encoder_layers, enable_nested_tensor=False)
        self.encoder_norm = nn.LayerNorm(d_model)

        self.token_embedding = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.decoder_pos = SinusoidalPositional(d_model)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model, n_heads, dim_feedforward, dropout, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, n_decoder_layers)
        self.decoder_norm = nn.LayerNorm(d_model)
        self.output_head = nn.Linear(d_model, vocab_size)
        # Small embedding init keeps initial logits (and loss ~ ln(vocab))
        # sane; default N(0,1) embeddings scaled by sqrt(d_model) explode.
        nn.init.normal_(self.token_embedding.weight, std=0.02)
        with torch.no_grad():
            self.token_embedding.weight[0].zero_()  # PAD row

    # -- encoder (shared by SSL pretraining and fine-tuning) -------------
    def encode(
        self,
        features: torch.Tensor,
        feature_mask: torch.Tensor | None = None,
        masked_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """features (B,T,F) -> memory (B,T,d_model).

        masked_positions: optional bool (B,T); True positions are replaced
        by the learned mask embedding (SSL pretext task).
        """
        x = self.input_projection(features)
        if masked_positions is not None:
            x = torch.where(masked_positions.unsqueeze(-1), self.mask_embedding, x)
        x = self.encoder_pos(x)
        memory = self.encoder(x, src_key_padding_mask=feature_mask)
        return self.encoder_norm(memory)

    def decode(
        self,
        tokens: torch.Tensor,
        memory: torch.Tensor,
        feature_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Teacher-forced decoding; returns logits (B,L,vocab)."""
        length = tokens.shape[1]
        causal = torch.triu(
            torch.ones((length, length), dtype=torch.bool, device=tokens.device), diagonal=1
        )
        x = self.decoder_pos(self.token_embedding(tokens) * math.sqrt(self.d_model))
        out = self.decoder(
            x, memory, tgt_mask=causal,
            tgt_key_padding_mask=(tokens == 0),
            memory_key_padding_mask=feature_mask,
        )
        return self.output_head(self.decoder_norm(out))

    def forward(self, features, tokens, feature_mask=None) -> torch.Tensor:
        memory = self.encode(features, feature_mask)
        return self.decode(tokens, memory, feature_mask)

    @torch.no_grad()
    def greedy_decode(
        self,
        features: torch.Tensor,
        feature_mask: torch.Tensor | None = None,
        bos: int = 1,
        eos: int = 2,
        max_tokens: int = 256,
    ) -> list[list[int]]:
        """Greedy autoregressive decoding, one token list per batch item."""
        self.eval()
        memory = self.encode(features, feature_mask)
        batch = features.shape[0]
        generated = torch.full((batch, 1), bos, dtype=torch.long, device=features.device)
        finished = torch.zeros(batch, dtype=torch.bool, device=features.device)
        for _ in range(max_tokens - 1):
            logits = self.decode(generated, memory, feature_mask)
            nxt = logits[:, -1].argmax(dim=-1, keepdim=True)
            nxt = torch.where(finished.unsqueeze(1), torch.zeros_like(nxt), nxt)
            generated = torch.cat([generated, nxt], dim=1)
            finished |= nxt.squeeze(1) == eos
            if bool(finished.all()):
                break
        return [row.tolist() for row in generated]

    def encoder_state_dict(self) -> dict[str, torch.Tensor]:
        """Weights that SSL pretraining produces / fine-tuning consumes."""
        prefixes = ("input_projection.", "mask_embedding", "encoder.", "encoder_norm.")
        return {k: v for k, v in self.state_dict().items() if k.startswith(prefixes)}

    def load_encoder_state_dict(self, state: dict[str, torch.Tensor]) -> None:
        missing_unexpected = self.load_state_dict(state, strict=False)
        encoder_keys = set(self.encoder_state_dict())
        missing_encoder = [k for k in missing_unexpected.missing_keys if k in encoder_keys]
        if missing_encoder or missing_unexpected.unexpected_keys:
            raise RuntimeError(
                f"encoder transfer mismatch: missing={missing_encoder} "
                f"unexpected={missing_unexpected.unexpected_keys}"
            )

    def parameter_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
