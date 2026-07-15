# multi_synced_embeddings_llm.py
# Concept: an LLM-like generator whose internal "thought/attention space" is formed by
# multiple large embedding models that are synchronized together in a quantum-ish way
# (phase-locked / coupled embedding consensus), then fused into a decoder.
#
# This is a *conceptual* reference implementation: it wires together
# multiple embedding modules + synchronization + fusion + a lightweight decoder.
#
# You can replace the stub embedders with real embedding models (e.g., transformers)
# and the decoder with a real LLM head.

from __future__ import annotations

import math
import dataclasses
from dataclasses import dataclass
from typing import List, Optional, Dict, Any

import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# Utilities
# -----------------------------

def l2_normalize(x: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True).clamp_min(eps))


def sinusoidal_positional_encoding(seq_len: int, d_model: int, device=None) -> torch.Tensor:
    """
    Small positional encoding; conceptual only.
    """
    pe = torch.zeros(seq_len, d_model, device=device)
    position = torch.arange(0, seq_len, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / d_model)
    )
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


# -----------------------------
# Tokenization stub
# -----------------------------

@dataclass
class VocabConfig:
    vocab_size: int = 32000
    pad_id: int = 0
    bos_id: int = 1
    eos_id: int = 2


class SimpleTokenizer:
    """
    A placeholder tokenizer. Replace with a real tokenizer.
    """
    def __init__(self, cfg: VocabConfig):
        self.cfg = cfg

    def encode(self, text: str, max_len: int = 256) -> torch.Tensor:
        # Fake "char to token" mapping; conceptual.
        ids = [self.cfg.bos_id]
        for ch in text[: max_len - 2]:
            ids.append(3 + (ord(ch) % (self.cfg.vocab_size - 3)))
        ids.append(self.cfg.eos_id)
        return torch.tensor(ids, dtype=torch.long)

    def decode(self, ids: List[int]) -> str:
        # Fake inverse; conceptual.
        out = []
        for t in ids:
            if t in (self.cfg.bos_id, self.cfg.eos_id, self.cfg.pad_id):
                continue
            out.append(chr((t - 3) % 128))
        return "".join(out)


# -----------------------------
# Multi-Embedder + Synchronization Concept
# -----------------------------

class Embedder(nn.Module):
    """
    Conceptual "large embedding" module. Replace with real pretrained embeddings.
    """
    def __init__(self, vocab_size: int, d_model: int):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.proj = nn.Linear(d_model, d_model)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        # token_ids: [B, T]
        x = self.tok_emb(token_ids)  # [B, T, D]
        x = self.proj(x)
        return x


class PhaseLockSynchronizer(nn.Module):
    """
    Synchronizes multiple embedding streams via a phase-locked consensus.

    Idea:
      - Each embedder output is mapped to a "phase" representation using a learned transform.
      - We then compute a coupled consensus embedding by averaging on the unit circle
        (complex exponential), weighted by learned reliability gates.

    Mathematically (conceptual):
      Given e_i ∈ R^D for i in {1..N}
      Define phase_i = Wφ e_i / τ  (scalar-per-dim or per-vector; here per-dim)
      Convert to unit complex: u_i = exp(j * phase_i)
      Weighted consensus: u = Σ_i α_i u_i, then project back into real space via a mixer.
    """
    def __init__(self, d_model: int, num_embedders: int, temperature: float = 0.7):
        super().__init__()
        self.num_embedders = num_embedders
        self.d_model = d_model
        self.temperature = temperature

        self.phase_proj = nn.ModuleList([nn.Linear(d_model, d_model) for _ in range(num_embedders)])
        self.reliability_proj = nn.ModuleList([nn.Linear(d_model, 1) for _ in range(num_embedders)])

        # Final fusion to produce the synchronized embedding space
        self.fuse = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
        )

    def forward(self, embeds: List[torch.Tensor]) -> torch.Tensor:
        """
        embeds: list of length N, each [B, T, D]
        returns: [B, T, D] synchronized embedding
        """
        assert len(embeds) == self.num_embedders
        B, T, D = embeds[0].shape

        # Compute reliability weights α_i
        rels = []
        phases = []
        for i in range(self.num_embedders):
            e = embeds[i]
            # reliability: [B, T, 1] then mean over time to stabilize
            r = self.reliability_proj[i](e)  # [B, T, 1]
            rels.append(r.mean(dim=1))      # [B, 1]
            p = self.phase_proj[i](e) / self.temperature  # [B, T, D]
            phases.append(p)

        rels = torch.cat(rels, dim=1)  # [B, N]
        alphas = F.softmax(rels, dim=-1)  # [B, N]

        # Complex phase locking per-dimension:
        # u_i = exp(j * phase_i) => handle via sin/cos to stay real-valued.
        # sincos: u = cos + j sin, then weighted sum over i.
        cos_sum = 0.0
        sin_sum = 0.0

        for i in range(self.num_embedders):
            a = alphas[:, i].view(B, 1, 1)  # [B, 1, 1]
            p = phases[i]  # [B, T, D]
            cos_p = torch.cos(p)
            sin_p = torch.sin(p)
            cos_sum = cos_sum + a * cos_p
            sin_sum = sin_sum + a * sin_p

        # Recover consensus phase from argument
        # phase_cons = atan2(sin_sum, cos_sum)
        phase_cons = torch.atan2(sin_sum, cos_sum)  # [B, T, D]

        # Synchronized embedding:
        # Use consensus phase to modulate averaged embedding magnitude.
        avg_embed = torch.stack(embeds, dim=0).mean(dim=0)  # [B, T, D]
        # Modulate magnitude by a learned gating function of phase
        gate = torch.sigmoid(avg_embed) * (0.5 + 0.5 * torch.cos(phase_cons))  # [B,T,D]
        synced = avg_embed * gate
        synced = self.fuse(synced)
        return synced


# -----------------------------
# Lightweight Decoder (LLM-like)
# -----------------------------

class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_head = d_model // n_heads

        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: [B,T,D]
        B, T, D = x.shape
        qkv = self.qkv(x)  # [B,T,3D]
        q, k, v = qkv.chunk(3, dim=-1)

        # reshape to [B, H, T, Dh]
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # scaled dot product
        scores = (q @ k.transpose(-2, -1)) / math.sqrt(self.d_head)  # [B,H,T,T]

        # causal mask: prevent attending to future
        if attn_mask is None:
            causal = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
            scores = scores.masked_fill(causal[None, None, :, :], float("-inf"))
        else:
            scores = scores + attn_mask  # assume already in additive form

        attn = F.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        y = attn @ v  # [B,H,T,Dh]
        y = y.transpose(1, 2).contiguous().view(B, T, D)  # [B,T,D]
        return self.out(y)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, mlp_ratio: float = 4.0, dropout: float = 0.0):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads, dropout=dropout)
        self.ln2 = nn.LayerNorm(d_model)

        hidden = int(d_model * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, d_model),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MultiSyncedEmbeddingsLLM(nn.Module):
    """
    A conceptual LLM:
      - N embedding streams
      - phase-locked synchronization
      - token-level decoding stack
      - language modeling head
    """
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 512,
        num_embedders: int = 4,
        n_heads: int = 8,
        n_layers: int = 4,
        max_len: int = 256,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_embedders = num_embedders
        self.max_len = max_len

        self.embedders = nn.ModuleList(
            [Embedder(vocab_size=vocab_size, d_model=d_model) for _ in range(num_embedders)]
        )

        self.synchronizer = PhaseLockSynchronizer(d_model=d_model, num_embedders=num_embedders)

        self.pos_emb = nn.Parameter(torch.zeros(1, max_len, d_model))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)

        self.drop = nn.Dropout(dropout)

        self.blocks = nn.Sequential(*[
            TransformerBlock(d_model=d_model, n_heads=n_heads, dropout=dropout)
            for _ in range(n_layers)
        ])

        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, token_ids: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        token_ids: [B, T]
        returns logits: [B, T, vocab_size]
        """
        B, T = token_ids.shape
        if T > self.max_len:
            raise ValueError(f"Sequence length {T} exceeds max_len={self.max_len}")

        embeds = [emb(token_ids) for emb in self.embedders]  # list of [B,T,D]
        synced = self.synchronizer(embeds)                  # [B,T,D]

        # add positional bias
        x = synced + self.pos_emb[:, :T, :]
        x = self.drop(x)

        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)
        return {"logits": logits}

    @torch.no_grad()
    def generate(
        self,
        token_ids: torch.Tensor,
        max_new_tokens: int = 64,
        temperature: float = 1.0,
        top_k: int = 0,
        eos_id: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Autoregressive generation.
        """
        self.eval()
        B = token_ids.shape[0]
        out = token_ids

        for _ in range(max_new_tokens):
            logits = self(out[:, -self.max_len:])["logits"]  # [B,T,V]
            next_logits = logits[:, -1, :]                    # [B,V]

            if temperature <= 0:
                next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
            else:
                next_logits = next_logits / temperature
                if top_k > 0:
                    vals, idx = torch.topk(next_logits, k=min(top_k, next_logits.size(-1)))
                    mask = torch.full_like(next_logits, float("-inf"))
                    mask.scatter_(1, idx, vals)
                    next_logits = mask
                probs = F.softmax(next_logits, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)

            out = torch.cat([out, next_id], dim=1)

            if eos_id is not None:
                if (next_id == eos_id).all():
                    break

        return out


# -----------------------------
# Example usage (concept demo)
# -----------------------------

def demo():
    cfg = VocabConfig(vocab_size=8000)
    tok = SimpleTokenizer(cfg)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = MultiSyncedEmbeddingsLLM(
        vocab_size=cfg.vocab_size,
        d_model=256,
        num_embedders=3,
        n_heads=8,
        n_layers=3,
        max_len=128,
        dropout=0.0,
    ).to(device)

    prompt = "hello world"
    x = tok.encode(prompt, max_len=64).unsqueeze(0).to(device)  # [1,T]

    y = model.generate(
        x,
        max_new_tokens=30,
        temperature=1.0,
        top_k=20,
        eos_id=cfg.eos_id,
    )[0].tolist()

    print("Prompt:", prompt)
    print("Output :", tok.decode(y))


if __name__ == "__main__":
    demo()
