from __future__ import annotations

import torch
import torch.nn as nn

torch.backends.mha.set_fastpath_enabled(False)
class TinyTransformer(nn.Module):
    def __init__(
        self,
        vocab_size: int = 50000,
        embed_dim: int = 256,
        num_heads: int = 4,
        num_layers: int = 4,
        ffn_dim: int = 1024,
        max_len: int = 32,
        num_classes: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()

        self.embedding = nn.Embedding(
            vocab_size,
            embed_dim,
            padding_idx=0,
        )

        self.position_embedding = nn.Embedding(
            max_len,
            embed_dim,
        )

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_layers,
        )

        self.norm = nn.LayerNorm(embed_dim)

        self.classifier = nn.Linear(
            embed_dim,
            num_classes,
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len = x.shape

        positions = torch.arange(
            seq_len,
            device=x.device,
        ).unsqueeze(0).expand(batch_size, seq_len)

        padding_mask = x.eq(0)

        x = self.embedding(x) + self.position_embedding(positions)

        x = self.transformer(
            x,
            src_key_padding_mask=padding_mask,
        )

        mask = (~padding_mask).unsqueeze(-1)

        x = (x * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        x = self.norm(x)
        x = self.dropout(x)

        return self.classifier(x)


def get_model(
    vocab_size: int = 50000,
    embed_dim: int = 256,
    num_heads: int = 4,
    num_layers: int = 4,
    ffn_dim: int = 1024,
    max_len: int = 32,
    num_classes: int = 2,
    dropout: float = 0.1,
) -> nn.Module:
    return TinyTransformer(
        vocab_size=vocab_size,
        embed_dim=embed_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        ffn_dim=ffn_dim,
        max_len=max_len,
        num_classes=num_classes,
        dropout=dropout,
    )


def get_dummy_input(
    batch_size: int = 1,
    seq_len: int = 32,
    vocab_size: int = 50000,
) -> torch.Tensor:
    return torch.randint(
        1,
        vocab_size,
        (batch_size, seq_len),
        dtype=torch.long,
    )