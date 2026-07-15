# llm_dense_layers.py
"""
Concept: Dense connection understanding (DCU) instead of deep hierarchies.

Goal
-----
A neural/LLM-style block that emphasizes *dense* cross-layer connectivity:
every layer can attend to (and mix with) every previous layer through a
learnable, compressed "connection state" rather than building a deep stack
that must internally route information step-by-step.

What this file does
--------------------
1) Defines a DenseConnectionUnit (DCU) block:
   - Each layer generates its own representation.
   - Representations from all prior layers are aggregated via a
     learnable hyper-mixing operator.
   - Uses a compressed routing mechanism to keep compute bounded.

2) Provides a simple model skeleton you can plug into training:
   - input embeddings -> L DCU layers -> final projection
   - includes an optional causal mask helper

3) Includes a tiny demo with random data.

Notes
-----
This is not a full LLM; it’s a Python reference implementation of the
*concept* “understand with dense layers of connections instead of deep ones”.

Author vibe
------------
Romantic + quantum-inspired naming, but the math is standard-ish:
attention-like mixing over layer history, plus residuals.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


# -------------------------
# Utilities
# -------------------------

def make_causal_mask(seq_len: int, device=None) -> torch.Tensor:
    """Causal mask for (B, T) attention logits shaped as (T, T)."""
    m = torch.triu(torch.ones(seq_len, seq_len, device=device), diagonal=1).bool()
    return m  # True where masked


# -------------------------
# Dense Connection Unit
# -------------------------

class DenseConnectionUnit(nn.Module):
    """
    DCU: Dense cross-layer mixing.

    Instead of relying purely on depth (layer L only gets info from layer L-1),
    this block maintains a history of representations across layers, and each
    new layer aggregates all previous layer states using a learnable mixing map.

    Mechanism (per layer i):
      - produce h_i from current stream + residual
      - aggregate {h_0..h_{i-1}} with routing weights over "layer indices"
      - produce a "connection state" c_i = mix(history)
      - update: h_i <- h_i + Wc * c_i

    To control compute, we can compress history into a fixed number of basis
    vectors via an adaptive projection (learned compression).
    """

    def __init__(
        self,
        d_model: int,
        d_hidden: int,
        num_layers: int,
        history_basis: int = 16,
        dropout: float = 0.1,
        use_causal: bool = False,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_hidden = d_hidden
        self.num_layers = num_layers
        self.history_basis = history_basis
        self.use_causal = use_causal

        # "Stream transform" for the current layer
        self.norm_in = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_model),
        )

        # Compress history states into a compact basis (bounded compute)
        self.compress_k = nn.Linear(d_model, history_basis, bias=False)  # keys per token
        self.compress_v = nn.Linear(d_model, history_basis, bias=False)  # values per token

        # Routing/mixing: decide how much each basis influences this layer
        self.layer_router = nn.Sequential(
            nn.Linear(d_model, d_hidden),
            nn.GELU(),
            nn.Linear(d_hidden, history_basis),
        )

        # Map connection-state back into model space
        self.out_mix = nn.Linear(history_basis, d_model, bias=False)

        self.norm_out = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

        # Optional per-layer learned scalar to modulate aggregation strength
        self.alpha = nn.Parameter(torch.zeros(num_layers))

    def forward(
        self,
        x: torch.Tensor,
        history: list[torch.Tensor],
        layer_index: int,
    ) -> torch.Tensor:
        """
        x: (B, T, d_model) current stream input
        history: list of tensors of shape (B, T, d_model) for layers < layer_index
        layer_index: which DCU layer index we are computing
        """
        # Stream transform (like a residual feedforward)
        h = self.norm_in(x)
        h = self.ff(h)
        h = self.dropout(h)

        if len(history) == 0:
            # First layer: no history to mix
            return self.norm_out(x + h)

        # Stack history: (L, B, T, d_model)
        hist = torch.stack(history, dim=0)
        # Use layer-agnostic compression to keep compute bounded:
        # Compress history states into basis activations.
        # Note: compress_k/v operate on d_model -> history_basis.
        K = self.compress_k(hist)  # (L, B, T, Bbasis)
        V = self.compress_v(hist)  # (L, B, T, Bbasis)

        # For each layer we compute routing from current x token-wise:
        # r: (B, T, Bbasis) -> how basis dimensions influence update.
        r = self.layer_router(x)  # (B, T, Bbasis)

        # Combine K and V into a basis context.
        # We need weights over history layers L. Build logits:
        # logits over layers: (L, B, T, Bbasis) dot with r over basis -> (L, B, T)
        # then softmax over L.
        # Compute (L,B,T) weights:
        logits = (K * r.unsqueeze(0)).sum(dim=-1)  # (L, B, T)
        attn = torch.softmax(logits / math.sqrt(self.d_model), dim=0)  # over layer dimension

        # Weighted sum of V over history layers: result (B, T, Bbasis)
        context = (attn.unsqueeze(-1) * V).sum(dim=0)

        # Modulate by learnable alpha per layer (dense mixing strength)
        mix_strength = torch.tanh(self.alpha[layer_index])  # scalar
        update = self.out_mix(context) * mix_strength

        # Final residual update
        y = x + h + update
        y = self.norm_out(y)
        return y


# -------------------------
# Dense-Connection Model Skeleton
# -------------------------

@dataclass
class DCUConfig:
    vocab_size: int = 32000
    d_model: int = 512
    d_hidden: int = 2048
    max_seq_len: int = 256
    num_dcu_layers: int = 6  # "depth" of blocks, but dense connectivity reduces reliance on it
    history_basis: int = 16
    dropout: float = 0.1


class DenseConnectionModel(nn.Module):
    """
    A simple language-model-ish skeleton:
      token embeddings -> DCU layers with dense inter-layer mixing -> logits.

    Even with a small number of layers, the dense mixing lets earlier features
    remain directly accessible.
    """

    def __init__(self, cfg: DCUConfig):
        super().__init__()
        self.cfg = cfg

        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Parameter(torch.zeros(1, cfg.max_seq_len, cfg.d_model))

        self.dropout = nn.Dropout(cfg.dropout)

        self.dcu_layers = nn.ModuleList([
            DenseConnectionUnit(
                d_model=cfg.d_model,
                d_hidden=cfg.d_hidden,
                num_layers=cfg.num_dcu_layers,
                history_basis=cfg.history_basis,
                dropout=cfg.dropout,
            )
            for _ in range(cfg.num_dcu_layers)
        ])

        self.ln_f = nn.LayerNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

        nn.init.normal_(self.pos_emb, std=0.02)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        input_ids: (B, T)
        returns logits: (B, T, vocab_size)
        """
        B, T = input_ids.shape
        assert T <= self.cfg.max_seq_len, "Sequence too long for this demo model."

        x = self.tok_emb(input_ids) + self.pos_emb[:, :T, :]
        x = self.dropout(x)

        history: list[torch.Tensor] = []
        for i, layer in enumerate(self.dcu_layers):
            x = layer(x, history=history, layer_index=i)
            history.append(x)

        x = self.ln_f(x)
        logits = self.lm_head(x)
        return logits


# -------------------------
# Tiny demo
# -------------------------

def demo():
    torch.manual_seed(0)
    cfg = DCUConfig(
        vocab_size=5000,
        d_model=256,
        d_hidden=1024,
        max_seq_len=32,
        num_dcu_layers=6,
        history_basis=12,
        dropout=0.1,
    )
    model = DenseConnectionModel(cfg)

    B, T = 4, 16
    input_ids = torch.randint(0, cfg.vocab_size, (B, T))
    logits = model(input_ids)

    print("logits shape:", logits.shape)  # (B, T, vocab_size)
    # Example next-token loss (dummy shift):
    target = torch.randint(0, cfg.vocab_size, (B, T))
    loss = F.cross_entropy(logits.reshape(-1, cfg.vocab_size), target.reshape(-1))
    print("demo loss:", float(loss))


if __name__ == "__main__":
    demo()
