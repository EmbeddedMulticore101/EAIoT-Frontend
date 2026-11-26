"""BERT architecture (encoder-only Transformer) with the masked-LM
head, implemented for this repo's pipeline: train with main.py, export
to ONNX, quantize, prune, convert to C with onnx2c, and evaluate with
evaluate_layers.py.

TASK: MASKED LANGUAGE MODELING (matches datasets/tinyshakespeare_bert.py)
-------------------------------------------------------------------------
The dataset yields (masked_input_ids, target_ids), both (B, seq_len),
where target_ids holds the ORIGINAL token id at positions selected for
masking and -100 (nn.CrossEntropyLoss's default ignore_index) everywhere
else. This model therefore returns per-position token logits as
(B, vocab_size, seq_len) -- the CrossEntropyLoss K-dim layout, the same
contract tinyllama uses -- so main.py's plain CrossEntropyLoss(output,
target) computes loss ONLY on masked positions with no extra code.

ARCHITECTURE (matches google-research/BERT exactly, scaled):
- Three additive input embeddings: token + learned absolute position
  + token-type (segment), then LayerNorm (eps=1e-12) + dropout.
- Stack of encoder layers, each:
    * bidirectional multi-head self-attention (Q/K/V with bias,
      NO causal mask -- every token sees every token), with
      ATTENTION-PROBABILITY DROPOUT applied to the softmax output
      before the matmul with V (a second dropout, distinct from the
      one in BertSelfOutput -- both are in real BERT)
    * post-LN residual: LayerNorm(x + Dense(attn))
    * FFN: Dense -> GELU -> Dense (hidden 4x), post-LN residual
- MLM head (exactly BERT's cls.predictions):
    Dense -> GELU -> LayerNorm -> decoder projection to vocab, with the
    decoder WEIGHT TIED to the word-embedding matrix (BERT does this).
  The pooler is deliberately absent: it belongs to next-sentence /
  sequence-classification tasks, which this dataset does not train.

ONNX / onnx2c DESIGN CHOICES (lessons from the tinyllama work):
- LayerNorm is hand-rolled (mean/var/rsqrt/mul/add) to avoid fused
  aten ops with no opset-14 mapping (the torch.nn.RMSNorm lesson).
- GELU is the exact erf form; onnx2c's Erf op verified supported
  empirically via a probe graph (no warnings at -l 4).
- No attention mask input: fixed-length batches, single input tensor.
- All shape-dependent code follows the trace-friendly patterns already
  proven to pass onnx2c in this repo (concrete shapes at trace time +
  onnxsim folding).
- Attention-probability dropout is a no-op at inference (model.eval()
  disables it; exports happen in eval mode), so the ONNX/C pipeline is
  unaffected -- it only adds a regularization pathway for training.

PIPELINE CONTRACT
-----------------
- get_model(seq_len=...) is called by main.py; ONLY --seq-len is
  forwarded from the CLI, so vocab_size / sizes must be set as defaults
  below (or the file edited) to match your dataset (256 matches
  tinyshakespeare_bert.py's byte-level vocab).
- get_dummy_input() supplies random token ids for ONNX export.
- BertForClassification is kept below as an optional variant for
  future sequence-classification datasets; get_model() returns the
  MLM model by default to match the dataset.

EVALUATOR COMPATIBILITY
-----------------------
evaluate_layers.py auto-discovers the stages: embeddings, encoder.0,
encoder.1, ..., mlm_transform, decoder -- no changes needed there.

CHECKPOINT COMPATIBILITY
------------------------
Dropout modules carry no parameters, so checkpoints trained with the
previous (no-attention-dropout) version load unchanged. The dropout
only matters during training; retrain to actually benefit from it.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def gelu(x: torch.Tensor) -> torch.Tensor:
    """Exact GELU via erf: 0.5*x*(1 + erf(x/sqrt(2))).
    onnx2c's Erf op verified supported (probe graph, no warnings)."""
    return 0.5 * x * (1.0 + torch.erf(x * 0.7071067811865476))


class LayerNorm(nn.Module):
    """Plain-math LayerNorm (BERT's normalization, eps=1e-12).

    Hand-rolled for the same reason tinyllama's RMSNorm is: avoid fused
    aten ops with no opset-14 symbolic mapping. Decomposes to
    mean/sub/pow/rsqrt/mul/add -- all export cleanly.
    """

    def __init__(self, dim: int, eps: float = 1e-12) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
        self.bias = nn.Parameter(torch.zeros(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mu = x.mean(dim=-1, keepdim=True)
        var = (x - mu).pow(2).mean(dim=-1, keepdim=True)
        return (x - mu) * torch.rsqrt(var + self.eps) * self.weight + self.bias


class BertEmbeddings(nn.Module):
    """token + learned absolute position + token-type embeddings,
    LayerNorm, dropout. Position/segment ids are built internally so
    the model has a single input tensor (token_ids)."""

    def __init__(self, vocab_size: int, hidden: int,
                 max_position_embeddings: int, type_vocab_size: int = 2) -> None:
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab_size, hidden)
        self.position_embeddings = nn.Embedding(max_position_embeddings, hidden)
        self.token_type_embeddings = nn.Embedding(type_vocab_size, hidden)
        self.LayerNorm = LayerNorm(hidden)
        self.dropout = nn.Dropout(0.1)
        self.register_buffer(
            "position_ids",
            torch.arange(max_position_embeddings).unsqueeze(0),
            persistent=False,
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        b, t = token_ids.shape
        pos = self.position_ids[:, :t]                       # (1, T)
        token_type = torch.zeros(b, t, dtype=torch.long, device=token_ids.device)
        emb = (
            self.word_embeddings(token_ids)
            + self.position_embeddings(pos)
            + self.token_type_embeddings(token_type)
        )
        return self.dropout(self.LayerNorm(emb))


class BertSelfAttention(nn.Module):
    """Bidirectional multi-head self-attention. Q/K/V are Linear WITH
    bias (BERT uses biases). No mask of any kind: every token attends
    to every token.

    Includes ATTENTION-PROBABILITY DROPOUT on the softmax output,
    exactly as in BERT's modeling code (self.dropout(attention_probs)
    before the matmul with V). This is the second dropout of the
    attention block, distinct from BertSelfOutput's; it is a training-
    time regularization only -- model.eval() disables it, so exports
    and the C pipeline are unaffected."""

    def __init__(self, hidden: int, n_heads: int) -> None:
        super().__init__()
        assert hidden % n_heads == 0, "hidden must be divisible by n_heads"
        self.n_heads = n_heads
        self.head_dim = hidden // n_heads
        self.query = nn.Linear(hidden, hidden)
        self.key = nn.Linear(hidden, hidden)
        self.value = nn.Linear(hidden, hidden)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        q = self.query(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.key(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.value(x).view(b, t, self.n_heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        attn_probs = F.softmax(scores, dim=-1)  # bidirectional: no mask
        attn_probs = self.dropout(attn_probs)   # attention-probability dropout
        out = torch.matmul(attn_probs, v)       # (B, H, T, D)
        return out.transpose(1, 2).contiguous().view(b, t, c)


class BertSelfOutput(nn.Module):
    """Post-LN residual: LayerNorm(x + Dropout(Dense(attn_out)))."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden, hidden)
        self.LayerNorm = LayerNorm(hidden)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return self.LayerNorm(residual + self.dropout(self.dense(x)))


class BertAttention(nn.Module):
    def __init__(self, hidden: int, n_heads: int) -> None:
        super().__init__()
        self.self = BertSelfAttention(hidden, n_heads)
        self.output = BertSelfOutput(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.self(x), x)


class BertIntermediate(nn.Module):
    """Dense(hidden -> 4*hidden) + GELU (exact erf form)."""

    def __init__(self, hidden: int, intermediate: int) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden, intermediate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return gelu(self.dense(x))


class BertOutput(nn.Module):
    """Post-LN residual: LayerNorm(x + Dropout(Dense(gelu_out)))."""

    def __init__(self, intermediate: int, hidden: int) -> None:
        super().__init__()
        self.dense = nn.Linear(intermediate, hidden)
        self.LayerNorm = LayerNorm(hidden)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor, residual: torch.Tensor) -> torch.Tensor:
        return self.LayerNorm(residual + self.dropout(self.dense(x)))


class BertLayer(nn.Module):
    """attention -> intermediate -> output (exact BERT block)."""

    def __init__(self, hidden: int, n_heads: int, intermediate: int) -> None:
        super().__init__()
        self.attention = BertAttention(hidden, n_heads)
        self.intermediate = BertIntermediate(hidden, intermediate)
        self.output = BertOutput(intermediate, hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        attn_out = self.attention(x)
        return self.output(self.intermediate(attn_out), attn_out)


class BertMlmTransform(nn.Module):
    """BERT MLM head transform: Dense -> GELU -> LayerNorm
    (bert's cls.predictions.transform)."""

    def __init__(self, hidden: int) -> None:
        super().__init__()
        self.dense = nn.Linear(hidden, hidden)
        self.LayerNorm = LayerNorm(hidden)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.LayerNorm(gelu(self.dense(x)))


class BertStyleMLM(nn.Module):
    """BERT encoder + MLM head. Flat structure (embeddings / encoder /
    mlm_transform / decoder as direct children) so evaluate_layers.py
    discovers per-layer stages. The decoder's weight is TIED to the
    word-embedding matrix, exactly like BERT."""

    def __init__(
        self,
        vocab_size: int = 256,
        hidden: int = 64,
        n_layers: int = 2,
        n_heads: int = 8,
        intermediate: int = 256,
        max_position_embeddings: int = 12,
    ) -> None:
        super().__init__()
        self.embeddings = BertEmbeddings(vocab_size, hidden, max_position_embeddings)
        self.encoder = nn.ModuleList(
            [BertLayer(hidden, n_heads, intermediate) for _ in range(n_layers)]
        )
        self.mlm_transform = BertMlmTransform(hidden)
        self.decoder = nn.Linear(hidden, vocab_size, bias=True)
        # Exact BERT weight tying: the MLM decoder IS the (transposed)
        # word-embedding matrix. One shared Parameter, two views.
        self.decoder.weight = self.embeddings.word_embeddings.weight

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(token_ids)
        for layer in self.encoder:
            x = layer(x)
        x = self.mlm_transform(x)
        logits = self.decoder(x)                  # (B, T, vocab)
        return logits.permute(0, 2, 1)            # (B, vocab, T) for
        # CrossEntropyLoss's K-dim case; -100 targets are ignored.


class BertForClassification(nn.Module):
    """Optional variant for sequence-classification datasets: BERT
    encoder + pooler ([CLS] -> Dense -> tanh) + Linear classifier.
    NOT used by tinyshakespeare_bert.py (which is masked-LM)."""

    def __init__(
        self,
        vocab_size: int = 256,
        hidden: int = 64,
        n_layers: int = 2,
        n_heads: int = 8,
        intermediate: int = 256,
        num_classes: int = 2,
        max_position_embeddings: int = 12,
    ) -> None:
        super().__init__()
        self.embeddings = BertEmbeddings(vocab_size, hidden, max_position_embeddings)
        self.encoder = nn.ModuleList(
            [BertLayer(hidden, n_heads, intermediate) for _ in range(n_layers)]
        )
        self.pooler_dense = nn.Linear(hidden, hidden)
        self.pooler_activation = nn.Tanh()
        self.dropout = nn.Dropout(0.1)
        self.classifier = nn.Linear(hidden, num_classes)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.embeddings(token_ids)
        for layer in self.encoder:
            x = layer(x)
        pooled = self.pooler_activation(self.pooler_dense(x[:, 0]))  # [CLS]
        return self.classifier(self.dropout(pooled))  # (B, num_classes)


def get_model(
    seq_len: int = 12,
    vocab_size: int = 256,
    hidden: int = 64,
    n_layers: int = 2,
    n_heads: int = 8,
    intermediate: int = 256,
) -> nn.Module:
    """Return a new BERT masked-LM instance. Called by main.py's CLI.

    main.py only forwards --seq-len here; set vocab_size (and sizes) to
    match your dataset by editing these defaults or calling get_model()
    directly. 256 matches tinyshakespeare_bert.py's byte-level vocab.
    """
    return BertStyleMLM(
        vocab_size=vocab_size,
        hidden=hidden,
        n_layers=n_layers,
        n_heads=n_heads,
        intermediate=intermediate,
        max_position_embeddings=seq_len,
    )


def get_dummy_input(seq_len: int = 12, batch_size: int = 1, vocab_size: int = 256) -> torch.Tensor:
    """Dummy input for ONNX export: random token ids, shape (batch, seq_len)."""
    return torch.randint(0, vocab_size, (batch_size, seq_len), dtype=torch.long)