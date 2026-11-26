"""Single-token autoregressive decoding model for TinyLlama with a
static KV-cache, designed to export through this repo's EXISTING
main.py pipeline via:

PyTorch -> ONNX (opset 14) -> onnx2c -> static C

WHY NO models/tinyllama.py CHANGES
-----------------------------------
This file imports RMSNorm and SwiGLUFeedForward directly from
models/tinyllama.py instead of redefining them.

WHY THIS FILE, NOT A CHANGE TO tinyllama.py
---------------------------------------------
models/tinyllama.py stays 100% focused on parallel full-sequence
training. This file shares its exact state_dict layout, verified by
the __main__ smoke test's strict key-set comparison.

THE onnx2c CRASH -- FULL DIAGNOSTIC HISTORY (read before touching
masking code again; each attempt narrowed the real cause)
--------------------------------------------------------------------
Attempt 1: shared boolean write_mask = (slot_ids == pos), one Cast,
used for both present_k and present_v. onnx2c's fold_casts pass
corrupts memory (SIGABRT) folding a Cast with fan-out > 1.

Attempt 2: split into write_mask_k / write_mask_v -- textually
identical expressions. CSE re-merged them into one shared Cast. Same
crash.

Attempt 3: removed the boolean Equal, replacing it with diff*diff
arithmetic -- but write_mask and future_mask both computed
(slot_ids - pos).float() again, CSE merged THAT. Crash returned as
SIGSEGV instead of SIGABRT.

Attempt 4: swapped operands so future_mask used (pos - slot_ids)
instead of (slot_ids - pos) -- genuinely different Sub, CSE could not
merge write_mask's and future_mask's Casts anymore. Crash persisted
UNCHANGED. This was the key diagnostic: it proved the fan-out wasn't
coming from CSE merging TWO SEPARATE formulas at all.

DIAGNOSIS (confirmed by directly inspecting the exported .onnx graph's
node consumer lists, not just onnx2c's -l 4 trace):
    /blocks.0/attn/Cast: consumers=3 ->
        ['/blocks.0/attn/Mul_12', '/blocks.0/attn/Mul_12', '/blocks.0/attn/Clip_1']
The SAME Cast output feeds Mul_12 TWICE. This is `diff * diff` --
squaring via self-multiplication traces to Mul(x, x) in ONNX, which is
ONE tensor feeding TWO input slots of the SAME node, plus a third
consumer from the subsequent Clip. The fan-out was never between two
formulas (attempt 4's fix, while good practice, was solving a
different problem than the one actually present) -- it was WITHIN one
formula, from squaring a value by multiplying it with itself.

THE ACTUAL FIX: replace diff*diff with torch.abs(diff). abs() takes
ONE input and needs the Cast's output only ONCE, eliminating the
self-multiplication fan-out entirely. |diff| is 0 exactly where
slot_ids == pos and >= 1 elsewhere (for integer differences) --
identical to diff*diff for this purpose, verified bit-identical in the
smoke test below. The operand-swap from attempt 4 is KEPT (still good
practice against a different, hypothetical CSE merge across the two
formulas), but it was never sufficient alone; abs() is the fix that
actually matters.

EXPORT COMMAND (through the existing pipeline)
------------------------------------------------
python main.py \\
  --model-file models/tinyllama_decode.py \\
  --dataset-file datasets/tinyshakespeare_tinyllama.py \\
  --train false \\
  --weights-path build/tinyllama.pt \\
  --seq-len 12 \\
  --skip-eval \\
  --export-c \\
  --c-output-path build/tinyllama_decode.c \\
  --output-dir build

NOTE ON --weights-path AND FILENAME COLLISION: main.py names the
exported .onnx after the loaded checkpoint's stem, not the model
file's name -- with --weights-path build/tinyllama.pt, the export
overwrites build/tinyllama.onnx (the FULL-SEQUENCE model's own export
artifact), not a separate tinyllama_decode.onnx. To avoid clobbering
the training model's export, point --weights-path at a differently-
named copy of the checkpoint, e.g.:
    cp build/tinyllama.pt build/tinyllama_decode_src.pt
and pass --weights-path build/tinyllama_decode_src.pt instead --
same weights, and main.py will name the export
build/tinyllama_decode_src.onnx.

Requires the two main.py additions established in prior conversation:
(1) _load_model_and_dummy_input coercing to torch.as_tensor only for
    plain array-likes, skipping objects that already expose `.to()`;
(2) a --skip-eval flag gating run_pipeline's evaluate_fn(...) call.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from models.tinyllama import RMSNorm, SwiGLUFeedForward

# Large finite negative for additive masking. NOT float("-inf"): the
# additive mask is built as `indicator * _LARGE_NEG`, and 0.0 * -inf is
# NaN in IEEE 754, which would poison every unmasked position through
# addition. exp(_LARGE_NEG) underflows to exactly 0.0 in float32, so
# softmax's output is bit-identical to true -inf masking.
_LARGE_NEG = -1.0e9


class _TupleInput:
    """Wraps a tuple of tensors so main.py's `dummy_input.to(device)`
    works, while being usable as the multi-input tuple
    torch.onnx.export expects. `.to()` returns a plain built-in tuple
    (not another _TupleInput), so torch.onnx.export sees exactly the
    type its docs specify."""

    def __init__(self, *tensors: torch.Tensor) -> None:
        self._tensors = tuple(tensors)

    def to(self, device) -> tuple:
        return tuple(t.to(device) for t in self._tensors)

    def __iter__(self):
        return iter(self._tensors)

    def __len__(self) -> int:
        return len(self._tensors)

    def __getitem__(self, i):
        return self._tensors[i]


class RotaryEmbeddingDecode(nn.Module):
    """RoPE for single-token decode steps. Same split-half formulation
    as models/tinyllama.py's RoPE; selects the cos/sin row at index
    `pos` via Gather (verified onnx2c-safe elsewhere in this project)."""

    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0) -> None:
        super().__init__()
        assert head_dim % 2 == 0, "head_dim must be even for RoPE"
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        positions = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # (max_seq_len, head_dim // 2)
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def rotate_at_pos(self, x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        # x: (1, H, 1, D); pos: (1,) int64
        cos = self.cos[pos].view(1, 1, 1, -1)  # (1, 1, 1, D // 2)
        sin = self.sin[pos].view(1, 1, 1, -1)
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1)


def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """Same expansion as models/tinyllama.py's repeat_kv."""
    if n_rep == 1:
        return x
    b, n_kv_heads, t, head_dim = x.shape
    return (
        x[:, :, None, :, :]
        .expand(b, n_kv_heads, n_rep, t, head_dim)
        .reshape(b, n_kv_heads * n_rep, t, head_dim)
    )


def _write_mask_from_position(slot_ids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """1.0 where slot_ids == pos, 0.0 elsewhere.

    Uses torch.abs(diff), NOT diff*diff: squaring via self-
    multiplication traces to Mul(x, x) in ONNX -- one tensor feeding
    two input slots of the SAME node -- which is the actual fan-out
    that crashes onnx2c's fold_casts pass (see module docstring).
    abs() consumes its Cast input exactly once."""
    diff_w = (slot_ids - pos).to(torch.float32)
    return 1.0 - torch.clamp(torch.abs(diff_w), max=1.0)


def _future_additive_mask(slot_ids: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    """0.0 additive term for slot_ids <= pos, _LARGE_NEG for
    slot_ids > pos. Uses Sub(pos, slot_ids) -- operands swapped
    relative to _write_mask_from_position's Sub(slot_ids, pos) -- so
    the two functions' Casts stay on structurally distinct subgraphs
    (defensive; the fan-out that actually mattered was the diff*diff
    self-multiplication fixed above, but keeping this separation is
    still good practice against unrelated future CSE merges)."""
    diff_f = (pos - slot_ids).to(torch.float32)  # note: negated vs write_mask's diff
    future_indicator = torch.clamp(-diff_f, min=0.0, max=1.0)  # -diff_f == slot_ids - pos
    return future_indicator * _LARGE_NEG


class GroupedQueryAttentionDecode(nn.Module):
    """Single-token GQA with a static-shape KV-cache update.

    The cache write is a one-hot blend (Mul/Add/Sub/Abs/Clamp only),
    and attention runs over the FULL max_seq_len window with an
    additive large-negative mask on not-yet-filled slots, matching
    models/tinyllama.py's causal masking numerically (see smoke test).
    No boolean ops, and no tensor is ever fed into two input slots of
    the same node (the actual onnx2c fold_casts trigger -- see module
    docstring's diagnostic history).
    """

    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, max_seq_len: int) -> None:
        super().__init__()
        assert dim % n_heads == 0, "dim must be divisible by n_heads"
        assert n_heads % n_kv_heads == 0, "n_heads must be an exact multiple of n_kv_heads"
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = dim // n_heads
        self.max_seq_len = max_seq_len

        self.q_proj = nn.Linear(dim, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(dim, n_kv_heads * self.head_dim, bias=False)
        self.out_proj = nn.Linear(n_heads * self.head_dim, dim, bias=False)

        self.rope = RotaryEmbeddingDecode(head_dim=self.head_dim, max_seq_len=max_seq_len)
        self.register_buffer("slot_ids", torch.arange(max_seq_len), persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # x: (1, 1, dim)
        q = self.q_proj(x).view(1, 1, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(1, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(1, 1, self.n_kv_heads, self.head_dim).transpose(1, 2)

        q = self.rope.rotate_at_pos(q, pos)
        k = self.rope.rotate_at_pos(k, pos)

        write_mask = _write_mask_from_position(self.slot_ids, pos).view(1, 1, self.max_seq_len, 1)
        present_k = past_k * (1.0 - write_mask) + k * write_mask
        present_v = past_v * (1.0 - write_mask) + v * write_mask

        k_full = repeat_kv(present_k, self.n_rep)
        v_full = repeat_kv(present_v, self.n_rep)

        scores = torch.matmul(q, k_full.transpose(-2, -1)) / (self.head_dim ** 0.5)
        additive_mask = _future_additive_mask(self.slot_ids, pos).view(1, 1, 1, self.max_seq_len)
        scores = scores + additive_mask
        attn = F.softmax(scores, dim=-1)

        out = torch.matmul(attn, v_full)
        out = out.transpose(1, 2).contiguous().view(1, 1, self.n_heads * self.head_dim)
        return self.out_proj(out), present_k, present_v


class TransformerBlockDecode(nn.Module):
    def __init__(self, dim: int, n_heads: int, n_kv_heads: int, hidden_dim: int, max_seq_len: int) -> None:
        super().__init__()
        self.attn_norm = RMSNorm(dim)
        self.attn = GroupedQueryAttentionDecode(dim, n_heads, n_kv_heads, max_seq_len)
        self.ffn_norm = RMSNorm(dim)
        self.ffn = SwiGLUFeedForward(dim, hidden_dim)

    def forward(
        self,
        x: torch.Tensor,
        pos: torch.Tensor,
        past_k: torch.Tensor,
        past_v: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        attn_out, present_k, present_v = self.attn(self.attn_norm(x), pos, past_k, past_v)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, present_k, present_v


class TinyLlamaDecode(nn.Module):
    """Single-token decode model with a static KV-cache.

    Shares its state_dict layout with models/tinyllama.py's TinyLlama:
    tok_embed, blocks.{i}.attn_norm/attn/ffn_norm/ffn, final_norm,
    lm_head all match in name, shape, and math -- only the forward
    path differs (one token + cache, vs. a full sequence).
    """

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
        self.n_layers = n_layers
        self.n_kv_heads = n_kv_heads
        self.head_dim = dim // n_heads
        self.max_seq_len = max_seq_len
        hidden_dim = int(dim * 8 / 3)

        self.tok_embed = nn.Embedding(vocab_size, dim)
        self.blocks = nn.ModuleList(
            [TransformerBlockDecode(dim, n_heads, n_kv_heads, hidden_dim, max_seq_len) for _ in range(n_layers)]
        )
        self.final_norm = RMSNorm(dim)
        self.lm_head = nn.Linear(dim, vocab_size, bias=False)

    def forward(
        self,
        token_id: torch.Tensor,
        pos: torch.Tensor,
        *past_kv: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """One autoregressive decode step.

        token_id: (1, 1) int64.  pos: (1,) int64, 0 <= pos < max_seq_len.
        past_kv: alternating past_k_0, past_v_0, past_k_1, past_v_1, ...,
                 each (1, n_kv_heads, max_seq_len, head_dim).
        Returns (logits (1, vocab_size, 1), present_k_0, present_v_0, ...).
        """
        x = self.tok_embed(token_id)  # (1, 1, dim)
        present_kv: list[torch.Tensor] = []

        for i, block in enumerate(self.blocks):
            past_k, past_v = past_kv[2 * i], past_kv[2 * i + 1]
            x, present_k, present_v = block(x, pos, past_k, past_v)
            present_kv.extend([present_k, present_v])

        x = self.final_norm(x)
        logits = self.lm_head(x).permute(0, 2, 1)  # (1, vocab_size, 1)
        return (logits, *present_kv)


def get_model(
    seq_len: int = 12,
    vocab_size: int = 256,
    dim: int = 64,
    n_layers: int = 2,
    n_heads: int = 8,
    n_kv_heads: int = 2,
) -> nn.Module:
    """Return a new TinyLlamaDecode instance matching tinyllama.py's
    defaults. Called by main.py's CLI, which forwards only --seq-len;
    other hyperparameters must match the checkpoint being loaded."""
    return TinyLlamaDecode(
        vocab_size=vocab_size,
        dim=dim,
        n_layers=n_layers,
        n_heads=n_heads,
        n_kv_heads=n_kv_heads,
        max_seq_len=seq_len,
    )


def get_dummy_input(
    seq_len: int = 12,
    batch_size: int = 1,
    vocab_size: int = 256,
    dim: int = 64,
    n_layers: int = 2,
    n_heads: int = 8,
    n_kv_heads: int = 2,
) -> _TupleInput:
    """Dummy inputs for ONNX tracing: token_id, pos, and one zeroed
    past_k/past_v pair per layer, wrapped so main.py's unmodified
    `dummy_input.to(device)` call works transparently."""
    head_dim = dim // n_heads
    token_id = torch.zeros((1, 1), dtype=torch.long)
    pos = torch.zeros((1,), dtype=torch.long)

    past_kv = []
    for _ in range(n_layers):
        k = torch.zeros((1, n_kv_heads, seq_len, head_dim), dtype=torch.float32)
        v = torch.zeros((1, n_kv_heads, seq_len, head_dim), dtype=torch.float32)
        past_kv.extend([k, v])

    return _TupleInput(token_id, pos, *past_kv)


if __name__ == "__main__":
    # Smoke test: (1) write_mask (now abs-based) and future_mask
    # arithmetic vs boolean references; (2) no NaN/Inf after softmax;
    # (3) full forward pass sane; (4) state_dict key parity.
    torch.manual_seed(0)

    max_seq_len = 12
    slot_ids = torch.arange(max_seq_len)

    for test_pos in [0, 1, 5, 11]:
        pos_t = torch.tensor([test_pos])

        write_mask = _write_mask_from_position(slot_ids, pos_t)
        write_mask_ref = (slot_ids == pos_t).to(torch.float32)
        assert torch.equal(write_mask, write_mask_ref), (
            f"write_mask mismatch at pos={test_pos}: {write_mask.tolist()} vs {write_mask_ref.tolist()}"
        )

        additive = _future_additive_mask(slot_ids, pos_t)
        scores = torch.randn(max_seq_len)
        attn_arith = F.softmax(scores + additive, dim=-1)

        inf_mask = (slot_ids > pos_t)
        attn_ref = F.softmax(scores.masked_fill(inf_mask, float("-inf")), dim=-1)

        assert torch.isfinite(attn_arith).all(), f"NaN/Inf in arithmetic-masked attention at pos={test_pos}"
        assert torch.allclose(attn_arith, attn_ref, atol=1e-6), (
            f"masked softmax mismatch at pos={test_pos}: max diff "
            f"{(attn_arith - attn_ref).abs().max().item():.3e}"
        )

    print("write_mask (abs-based) and future-mask arithmetic match boolean "
          "references bit-exact / to 1e-6, with zero NaN/Inf, at all tested positions")

    model = get_model(seq_len=12)
    model.eval()

    dummy = get_dummy_input(seq_len=12)
    with torch.no_grad():
        outputs = model(*dummy)
    logits, *present_kv = outputs
    print(f"logits shape: {tuple(logits.shape)}")
    print(f"present_kv tensors: {len(present_kv)} (expect {2 * model.n_layers})")
    assert logits.shape == (1, 256, 1)
    assert len(present_kv) == 2 * model.n_layers
    assert torch.isfinite(logits).all(), "logits contain NaN/Inf -- masking bug"

    try:
        from models.tinyllama import get_model as get_train_model
        train_model = get_train_model(seq_len=12)
        decode_keys = set(model.state_dict().keys())
        train_keys = set(train_model.state_dict().keys())
        missing = train_keys - decode_keys
        extra = decode_keys - train_keys
        assert not missing, f"decode model is missing keys: {missing}"
        assert not extra, f"decode model has extra keys: {extra}"
        print("state_dict keys match models/tinyllama.py exactly -- "
              "checkpoints will load with strict=True.")
    except ImportError:
        print("[note] run from the repo root to also check key-compatibility "
              "against models/tinyllama.py")

    print("smoke test OK")