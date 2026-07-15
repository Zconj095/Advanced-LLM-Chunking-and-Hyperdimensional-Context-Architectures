"""
single_doc_semantic_llm.py

Concept: An "LLM-like" next-token predictor that uses semantic text correlations
across one document.

This is NOT a full transformer. It is a researchy, game-design-friendly simulation:
- We embed chunks with a lightweight hashing-embedding
- We build an attention-like semantic correlation graph within ONE document
- We predict next token distribution via weighted evidence from semantically-similar
  past positions (within the document only)

Run:
  python single_doc_semantic_llm.py "Your document text here..."

Outputs:
  - Example next-token prediction
  - Correlation diagnostics
"""

from __future__ import annotations

import math
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


# ----------------------------
# Utilities
# ----------------------------

def normalize_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^a-z0-9\s\.\,\!\?\:\;\-\'\"]+", "", s)
    return s

def tokenize(s: str) -> List[str]:
    # Keep punctuation as tokens lightly; good enough for concept demonstration
    s = normalize_text(s)
    # split words and punctuation
    tokens = re.findall(r"[a-z0-9]+|[^\s]", s)
    return tokens

def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    x = x / max(temperature, 1e-12)
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / (np.sum(ex) + 1e-12)

def cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    na = np.linalg.norm(a) + eps
    nb = np.linalg.norm(b) + eps
    return float(np.dot(a, b) / (na * nb))


# ----------------------------
# Lightweight embedding
# ----------------------------

class HashEmbedding:
    """
    A deterministic, no-model embedding:
    maps tokens -> vectors via hashed random basis.
    Then aggregates per-span to get a "semantic-ish" vector.

    This gives you semantic *correlation structure* without external ML deps.
    """
    def __init__(self, dim: int = 256, seed: int = 13):
        self.dim = dim
        self.rng = np.random.default_rng(seed)
        # cache token -> vector so it stays consistent
        self.cache: Dict[str, np.ndarray] = {}

    def token_vec(self, tok: str) -> np.ndarray:
        if tok in self.cache:
            return self.cache[tok]
        # Create a deterministic pseudo-random vector from token hash
        h = abs(hash(tok)) % (2**32)
        r = np.random.default_rng(h)
        v = r.normal(0, 1, self.dim).astype(np.float32)
        # normalize
        v /= (np.linalg.norm(v) + 1e-12)
        self.cache[tok] = v
        return v

    def embed_tokens(self, toks: List[str]) -> np.ndarray:
        if not toks:
            return np.zeros(self.dim, dtype=np.float32)
        # TF-ish weighting: more frequent tokens inside span get slightly higher weight
        counts: Dict[str, int] = {}
        for t in toks:
            counts[t] = counts.get(t, 0) + 1
        maxc = max(counts.values()) if counts else 1

        vec = np.zeros(self.dim, dtype=np.float32)
        for t, c in counts.items():
            tfw = 0.25 + 0.75 * (c / maxc)
            vec += tfw * self.token_vec(t)
        vec /= (np.linalg.norm(vec) + 1e-12)
        return vec


# ----------------------------
# Semantic correlation predictor
# ----------------------------

@dataclass
class PredictionResult:
    predicted_token: str
    distribution: Dict[str, float]
    top_k: List[Tuple[str, float]]
    diagnostics: Dict[str, float]


class SemanticCorrelationLLM:
    """
    One-document LLM concept:
    - For each position i, define a semantic state S_i from a window of tokens.
    - To predict token at i+1, compute similarity to earlier semantic states.
    - Use a "semantic attention" weighting over past positions whose token follows them.
    """
    def __init__(
        self,
        embed_dim: int = 256,
        window: int = 24,
        max_lag: int = 256,
        temperature: float = 0.7,
        seed: int = 13,
    ):
        self.embed = HashEmbedding(dim=embed_dim, seed=seed)
        self.window = window
        self.max_lag = max_lag
        self.temperature = temperature

    def _span_tokens(self, tokens: List[str], end_idx: int) -> List[str]:
        # Use a backward window ending at end_idx (inclusive).
        start = max(0, end_idx - self.window + 1)
        return tokens[start : end_idx + 1]

    def _build_states(self, tokens: List[str]) -> List[np.ndarray]:
        states = []
        for i in range(len(tokens)):
            span = self._span_tokens(tokens, i)
            states.append(self.embed.embed_tokens(span))
        return states

    def _vocab_from_doc(self, tokens: List[str]) -> List[str]:
        # In-document vocab: avoids needing a tokenizer vocab.
        uniq = list(dict.fromkeys(tokens))
        return uniq

    def predict_next(self, tokens: List[str], pos: int, top_k: int = 8) -> PredictionResult:
        """
        Predict token after tokens[pos] (i.e., next token is tokens[pos+1]).
        Uses only correlations across one document.
        """
        assert 0 <= pos < len(tokens) - 1, "pos must have a next token within doc"
        vocab = self._vocab_from_doc(tokens)

        states = self._build_states(tokens)

        # Semantic state for query position pos
        q = states[pos]

        # Evidence: for each earlier position j, contribute weight to token tokens[j+1]
        # using similarity between S_j and S_pos.
        lag_start = max(0, pos - self.max_lag)
        lags = list(range(lag_start, pos))  # candidate "past positions"

        weights = []
        evidence_tokens = []
        for j in lags:
            # similarity between past semantic state and query state
            sim = cosine_sim(states[j], q)
            # slight recency prior: bias toward nearer past correlations
            recency = 1.0 - (pos - j) / max(1, (pos - lag_start) + 1)
            # temperature-scaled correlation score
            score = (sim * 1.4 + recency * 0.6)
            weights.append(score)
            evidence_tokens.append(tokens[j + 1])

        weights_np = np.array(weights, dtype=np.float32)
        attn = softmax(weights_np, temperature=self.temperature)

        # Aggregate evidence into token distribution
        dist: Dict[str, float] = {t: 0.0 for t in vocab}
        for tok, w in zip(evidence_tokens, attn):
            dist[tok] = dist.get(tok, 0.0) + float(w)

        # Convert to sorted top-k
        top = sorted(dist.items(), key=lambda x: x[1], reverse=True)[:top_k]
        predicted = top[0][0] if top else tokens[pos + 1]

        # diagnostics
        max_sim = max(weights_np) if len(weights_np) else 0.0
        mean_attn = float(np.mean(attn)) if len(attn) else 0.0

        return PredictionResult(
            predicted_token=predicted,
            distribution=dist,
            top_k=top,
            diagnostics={"max_correlation_score": float(max_sim), "mean_attention_weight": mean_attn},
        )

    def generate_next_steps(
        self,
        prompt_tokens: List[str],
        steps: int = 12,
        top_k: int = 8,
        seed: int | None = None,
    ) -> List[str]:
        """
        Generate tokens while restricting evidence to the existing prompt+generated within the doc.
        Since this is "one document", we treat the growing sequence as the document.
        """
        rng = np.random.default_rng(seed)
        out = list(prompt_tokens)

        for _ in range(steps):
            if len(out) < 2:
                break
            pos = len(out) - 2  # predict token after last-1 using evidence from earlier positions
            # Temporarily "doc" is out itself.
            res = self.predict_next(out, pos=pos, top_k=top_k)
            dist = res.distribution
            # Sample from distribution
            vocab = list(dist.keys())
            probs = np.array([dist[t] for t in vocab], dtype=np.float64)
            probs = probs / (probs.sum() + 1e-12)
            idx = int(rng.choice(len(vocab), p=probs))
            nxt = vocab[idx]
            out.append(nxt)
        return out


# ----------------------------
# Demo main
# ----------------------------

def main():
    text = None
    if len(sys.argv) >= 2:
        text = " ".join(sys.argv[1:])
    else:
        text = (
            "Neon lights shimmered over the city as rain traced silver lines on stone. "
            "The old archive hummed softly, recording every whisper of yesterday. "
            "I returned to the archive, seeking meaning in the patterns of sound and light. "
            "When I listened closely, the correlations felt alive, like memory dreaming."
        )

    tokens = tokenize(text)
    if len(tokens) < 8:
        print("Document too short after tokenization.")
        return

    model = SemanticCorrelationLLM(embed_dim=192, window=18, max_lag=120, temperature=0.8)

    # Pick a position near the end but with known next token
    pos = max(3, len(tokens) - 6)
    res = model.predict_next(tokens, pos=pos, top_k=10)

    print("=== Single-Document Semantic Correlation LLM (Concept) ===")
    print(f"Doc length (tokens): {len(tokens)}")
    print(f"Prediction target position: {pos} -> next token")
    print(f"Context (last ~30 tokens): {' '.join(tokens[max(0,pos-30):pos+1])}")
    print()
    print("Top-k next-token predictions:")
    for t, p in res.top_k:
        print(f"  {t!r:>10} : {p:.4f}")
    print()
    print("Predicted:", repr(res.predicted_token))
    print("Actual next token:", repr(tokens[pos+1]))
    print("Diagnostics:", res.diagnostics)

    # Tiny generation demo
    prompt_len = min(40, len(tokens) - 1)
    prompt = tokens[:prompt_len]
    gen = model.generate_next_steps(prompt, steps=12, seed=7)
    print("\n=== Generation (within same document sequence) ===")
    print("Prompt:", " ".join(prompt))
    print("Generated suffix:", " ".join(gen[len(prompt):]))


if __name__ == "__main__":
    main()
