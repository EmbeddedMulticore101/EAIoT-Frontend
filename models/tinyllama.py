"""Exact TinyLlama-architecture causal language model, hand-rolled RoPE.

DEPENDENCIES
------------
None beyond PyTorch. The `rotary-embedding-torch` package is NO LONGER
used. Reason: onnx2c aborts C generation of the previous file with

    [Fatal] (resolve) Unimplemented: tensor sliced to have dimension of size 0

The library's apply_rotary_emb() splits the head dimension into a
rotated part and a pass-through part via a Slice. Because this model
rotates the FULL head_dim, the pass-through part is an empty tensor
(last dim size 0). PyTorch and ONNX Runtime happily accept empty
tensors (that is why training, the torch-vs-ONNX check, and onnxsim all
passed), but onnx2c compiles fixed-size C buffers and refuses zero-size
dimensions. The hand-rolled RoPE below uses a chunk(2) split so every
slice in the graph is non-empty.

Side benefits of the hand-rolled version:
- the TracerWarnings from the library's data-dependent Python booleans
  (should_cache, offset+seq_len checks, the rot_dim assert) disappear;
- the cos/sin tables are plain non-persistent buffers, so existing
  checkpoints (saved .pt state_dicts) load unchanged -- RoPE has no
  learnable parameters;
- the same class generalizes to the decode path later: pass a position
  index and gather the right rows of cos/sin.

The math is the standard split-half (rotate-half / NeoX / LLaMA)
convention, which is what rotary_embedding_torch implements as well.
Run `python tinyllama.py` to numerically verify equivalence against the
old library if it is still installed.

ARCHITECTURE
------------
Matches real TinyLlama-1.1B's per-layer structure and component choices:
- RMSNorm, pre-normalization (plain-math, see below)
- Rotary position embeddings (hand-rolled, see above)
- Grouped-query attention: fewer key/value heads than query heads,
  same ratio family as TinyLlama-1.1B's 32 query : 4 kv heads
  (default here: 8 query : 2 kv, i.e. every kv head serves 4 query
  heads -- adjust n_heads/n_kv_heads to taste, n_heads must be an
  exact multiple of n_kv_heads)
- SwiGLU feed-forward
All at a size you control via `dim` / `n_layers` / `n_heads` /
`n_kv_heads`, not the real 1.1B-parameter scale.

RMSNorm is a plain-math reimplementation (pow/mean/rsqrt/mul), NOT
torch.nn.RMSNorm. torch.nn.RMSNorm traces to a fused aten::rms_norm op
with no ONNX opset-14 symbolic mapping, so torch.onnx.export fails on it
with UnsupportedOperatorError.

WHY THERE'S NO KV CACHE IN THIS FILE
-------------------------------------
KV caching is a decode-time *inference optimization*, not part of the
model's architecture or its training-time computation graph. Training
(and a single ONNX forward pass, which is everything this repo's
export/quantize pipeline does) processes the whole input sequence in
one shot. For on-device token-by-token generation later, the approach
that works with a static-shape compiler like onnx2c (used by llama2.c,
ggml) is a fixed-size cache buffer + a single-token decode-step graph +
a hand-written C driver loop -- not a dynamic cache inside the graph,
and not a custom onnx2c node.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    """Plain-math RMSNorm, used instead of torch.nn.RMSNorm.

    torch.nn.RMSNorm (PyTorch >= 2.4) traces to a single fused
    aten::rms_norm op, which has no symbolic mapping in torch.onnx's
    opset-14 exporter (UnsupportedOperatorError). This decomposes to
    pow/mean/rsqrt/mul, all of which export fine at opset 14.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return norm * self.weight


class RotaryEmbedding(nn.Module):
    """Hand-rolled RoPE, replacing rotary_embedding_torch.

    Replaces the package's apply_rotary_emb(), whose pass-through Slice
    (t[..., end_index:]) is EMPTY for full-head_dim rotation and makes
    onnx2c abort with "Unimplemented: tensor sliced to have dimension
    of size 0". This version only ever slices into two non-empty halves
    (chunk(2, dim=-1)) and concatenates back -- same math, no zero-size
    tensors anywhere in the graph.

    Convention: split-half (rotate-half / NeoX / LLaMA), identical to
    rotary_embedding_torch's. cos/sin tables are non-persistent buffers
    so existing checkpoints load unchanged.
    """

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def rotate_queries_or_keys(self, x: torch.Tensor) -> torch.Tensor:
        """Apply RoPE to (B, H, T, D). Same method name as the library's,
        so the attention forward code is unchanged."""
        t = x.shape[-2]
        cos = self.cos[:t].view(1, 1, t, -1)  # (1, 1, T, D//2)
        sin = self.sin[:t].view(1, 1, t, -1)
        x1, x2 = x.chunk(2, dim=-1)  # (B, H, T, D//2) each -- non-empty
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)

    forward = rotate_queries_or_keys


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Repeat each key/value head n_rep times so it broadcasts against
    its group of query heads (the standard grouped-query-attention
    expansion, same as HF transformers' internal repeat_kv)."""
    if n_rep == 1:
        return x
    b, n_kv_heads, t, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(b, n_kv_heads, n_rep, t, head_dim)
        .reshape(b, n_kv_heads * n_rep, t, head_dim)
    )


class GroupedQueryAttention(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, max_seq_len: int) -> None:
        super().__init__()
        assert dim % n_heads == 0, "dim must be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads must be an exact multiple of n_kv_heads"
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = dim // n_heads

        self.q_proj = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(n_heads * self.head_dim, dim, bias=False)

        self.rope = RotaryEmbedding(head_dim=self.head_dim, max_seq_len=max_seq_len)

        causal_mask = torch.triu(torch.full((max_seq_len, max_seq_len), float("-inf")), diagonal=1)
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape

        q = self.q_proj(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)  # (B, Hq, T, D)
        k = self.k_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)  # (B, Hkv, T, D)
        v = self.v_proj(x).view(b, t, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.rope.rotate_queries_or_keys(q)
        k = self.rope.rotate_queries_or_keys(k)

        k = repeat_kv(k, self.n_rep)  # (B, Hq, T, D) -- broadcastable against q
        v = repeat_kv(v, self.n_rep)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)  # (B, Hq, T, T)
        scores = scores + self.causal_mask[:t, :t]
        attn = F.softmax(scores, dim=-1)

        out = torch.matmul(attn, v)  # (B, Hq, T, D)
        out = out.transpose(1, 2).contiguous().view(b, t, self.n_heads * self.head_dim)
        return self.out_proj(out)


class SwiGLUFeedForward(nn.Module):
    def __init__(self, dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.up_proj = nn.Linear(dim, hidden_dim, bias=False)
        self.down_proj = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, hidden_dim: int, max_seq_len: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.attn = GroupedQueryAttention(dim, n_heads, n_kv_heads, max_seq_len)
        self.ffn_norm = RMSNorm(dim)
        self.ffn = SwiGLUFeedForward(dim, hidden_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x))
        x = x + self.ffn(self.ffn_norm(x))
        return x


class TinyLlama(nn.Module):
    """TinyLlama's exact architecture (RMSNorm, RoPE, grouped-query
    attention, SwiGLU), scaled to a size that fits this pipeline."""

    def __init__(
        self,
        vocab_size: int = 256,
        dim: int = 64,
        n_layers: int = 2,
        n_heads: int = 8,
        n_kv_heads: int = 2,
        max_seq_len: int = 12,
    ) -> None:
        super().__init__()
        hidden_dim = int(dim * 8 / 3)  # SwiGLU expansion, scaled like LLaMA/TinyLlama

        self.tok_embed = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList(
            [TransformerBlock(dim, n_heads, n_kv_heads, hidden_dim, max_seq_len) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok_embed(token_ids)
        for block in self.blocks:
            x = block(x)
        x = self.final_norm(x)
        logits = self.lm_head(x)  # (B, T, vocab_size)
        return logits.permute(0, 2, 1)  # (B, vocab_size, T) for CrossEntropyLoss's K-dim case


def get_model(
    seq_len: int = 12,
    vocab_size: int = 256,
    dim: int = 64,
    n_layers: int = 2,
    n_heads: int = 8,
    n_kv_heads: int = 2,
) -> nn.Module:
    """Return a new TinyLlama instance. Called by main.py's CLI.

    main.py only forwards --seq-len to this function by default; the
    other hyperparameters keep their defaults unless you edit this file
    or call get_model() directly with different values.
    """
    return TinyLlama(
        vocab_size=vocab_size,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        max_seq_len=seq_len,
    )


def get_dummy_input(seq_len: int = 12, batch_size: int = 1, vocab_size: int = 256) -> torch.Tensor:
    """Dummy input for ONNX export: random token ids, shape (batch, seq_len)."""
    return torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)
