"""
word_correlation_llm.py

Concept:
An LLM-style module that correlates words it "hears" (e.g., spoken input context)
with words it "speaks" (e.g., output tokens). This is a practical, non-magical
proxy for "correlation across utterances" using an attention-like alignment.

We implement:
1) Tokenization interface (you can plug in your own tokenizer)
2) A tiny "correlator" model:
   - Embed input tokens and candidate output tokens
   - Compute cross-attention weights (correlation matrix)
   - Aggregate to score which output words align to which input words
3) A function to produce:
   - correlation matrix A: [len(input) x len(output)]
   - per-output word alignment scores
   - "aligned pairs" above a threshold

This is game-design / research-friendly: it can be used to:
- find echo / repetition behaviors
- measure semantic/lexical linkage
- enforce constraints like "output must correlate with prior terms"
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, List, Dict, Tuple, Optional

import numpy as np


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)


@dataclass
class SimpleTokenizer:
    """
    Minimal whitespace tokenizer.
    Replace with your preferred tokenizer to map to actual vocab IDs.
    """
    lower: bool = True

    def tokenize(self, text: str) -> List[str]:
        if self.lower:
            text = text.lower()
        # keep it simple; you can extend punctuation handling
        return [t for t in text.strip().split() if t]

    def detokenize(self, tokens: List[str]) -> str:
        return " ".join(tokens)


class CorrelatingLLM:
    """
    A correlator that aligns "spoken words" of an input (heard context)
    with "spoken words" of output (what the model speaks).

    It is not a full LLM; it's an alignment layer you can attach
    to an LLM's hidden states.

    Inputs:
      - in_tokens: words the system "hears"
      - out_tokens: words the system "speaks"
    Output:
      - correlation matrix A (soft attention) mapping each out word
        to a distribution over in words.
    """

    def __init__(
        self,
        embed_dim: int = 64,
        seed: int = 0,
        tokenizer: Optional[SimpleTokenizer] = None,
    ):
        self.embed_dim = embed_dim
        self.tokenizer = tokenizer or SimpleTokenizer()
        rng = np.random.default_rng(seed)

        # Very small "vocab": we'll hash tokens to fixed embeddings
        # so you don't need training/vocab.
        self._rng = rng

        # Learned-ish projection parameters (random init; treat as feature maps)
        self.Wq = rng.normal(0, 1 / math.sqrt(embed_dim), size=(embed_dim, embed_dim))
        self.Wk = rng.normal(0, 1 / math.sqrt(embed_dim), size=(embed_dim, embed_dim))
        self.Wv = rng.normal(0, 1 / math.sqrt(embed_dim), size=(embed_dim, embed_dim))
        self.Wo = rng.normal(0, 1 / math.sqrt(embed_dim), size=(embed_dim, embed_dim))

        # Temperature for attention sharpness
        self.tau = 1.0

    def _hash_embedding(self, token: str) -> np.ndarray:
        """
        Deterministic pseudo-embedding for a token via hashing into a random vector.
        """
        # Stable hash (python's hash is salted per run). Use a simple FNV-like approach.
        h = 2166136261
        for c in token:
            h ^= ord(c)
            h *= 16777619
            h &= 0xFFFFFFFF

        rng = np.random.default_rng(h)
        return rng.normal(0, 1.0, size=(self.embed_dim,)).astype(np.float32)

    def embed(self, tokens: List[str]) -> np.ndarray:
        """
        Returns embeddings: [T, D]
        """
        E = np.stack([self._hash_embedding(t) for t in tokens], axis=0)
        return E

    def correlate(
        self,
        in_tokens: List[str],
        out_tokens: List[str],
        threshold: float = 0.25,
    ) -> Dict[str, object]:
        """
        Compute a cross-attention-like word correlation.

        A[i, j] = correlation between input token i and output token j
        (we'll return both perspectives for convenience).

        Shapes:
          X_in:  [N, D]
          X_out: [M, D]
          Q_out:  [M, D]
          K_in:   [N, D]
          A_out_to_in: [M, N]  (rows are output tokens)
        """
        Xin = self.embed(in_tokens)   # [N, D]
        Xout = self.embed(out_tokens)  # [M, D]

        # Project to query/key/value spaces
        Q = (Xout @ self.Wq).astype(np.float32)  # [M, D]
        K = (Xin @ self.Wk).astype(np.float32)   # [N, D]
        V = (Xin @ self.Wv).astype(np.float32)   # [N, D]

        # Attention logits: Q K^T -> [M, N]
        logits = (Q @ K.T) / (math.sqrt(self.embed_dim) * max(self.tau, 1e-6))
        A_out_to_in = softmax(logits, axis=1)  # each output token chooses in tokens

        # Optionally compute "contextual" correlated representation
        context = A_out_to_in @ V  # [M, D]
        correlated = (context @ self.Wo).astype(np.float32)

        # For reporting: convert to input->output perspective [N, M]
        A_in_to_out = A_out_to_in.T

        # Find high-correlation pairs
        pairs: List[Tuple[str, str, float]] = []
        M, N = A_out_to_in.shape
        for j_out in range(M):
            # max alignment in input for each output word
            best_i = int(np.argmax(A_out_to_in[j_out]))
            best_score = float(A_out_to_in[j_out, best_i])
            if best_score >= threshold:
                pairs.append((in_tokens[best_i], out_tokens[j_out], best_score))

        return {
            "in_tokens": in_tokens,
            "out_tokens": out_tokens,
            "correlation_matrix_out_to_in": A_out_to_in,  # [M, N]
            "correlation_matrix_in_to_out": A_in_to_out,  # [N, M]
            "correlated_output_reps": correlated,  # [M, D]
            "aligned_pairs": sorted(pairs, key=lambda x: -x[2]),
        }

    def score_alignment_from_texts(
        self,
        heard_text: str,
        spoken_text: str,
        threshold: float = 0.25,
    ) -> Dict[str, object]:
        in_tokens = self.tokenizer.tokenize(heard_text)
        out_tokens = self.tokenizer.tokenize(spoken_text)
        return self.correlate(in_tokens, out_tokens, threshold=threshold)


if __name__ == "__main__":
    # Example usage:
    correlator = CorrelatingLLM(embed_dim=48, seed=42)

    heard = "the knight raises the sword and the dragon watches"
    spoken = "the dragon watches the knight raise a sword"

    res = correlator.score_alignment_from_texts(heard, spoken, threshold=0.30)

    print("IN  :", res["in_tokens"])
    print("OUT :", res["out_tokens"])
    print("\nAligned pairs (input_word -> output_word with score):")
    for a, b, s in res["aligned_pairs"]:
        print(f"  {a!r} -> {b!r} : {s:.3f}")

    # If you want the full matrix, uncomment:
    # A = res["correlation_matrix_in_to_out"]
    # print("\nCorrelation matrix [in x out]:\n", A)
