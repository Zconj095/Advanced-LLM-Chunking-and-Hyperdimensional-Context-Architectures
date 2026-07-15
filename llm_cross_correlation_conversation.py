# llm_cross_correlation_conversation.py
"""
Concept: Cross-correlating an LLM's representation across spoken words
in a conversation.

Goal (game/design + research-friendly):
- Treat a conversation as a sequence of "word events".
- For each word position, embed a small window of context (like a local "spoken phrase").
- Cross-correlate representations across the sequence to estimate how strongly
  the model’s "inner meaning" at one word aligns with meaning at another word,
  even across intervening speech turns.

This file provides:
1) A lightweight, dependency-minimal implementation using deterministic pseudo-embeddings.
2) An optional hook to plug in a real LLM/encoder embeddings.
3) Cross-correlation computation that yields an "alignment matrix" between word positions.

Note: This is an engineering scaffold. It uses pseudo-embeddings by default so it runs anywhere.
Swap out `embed_window()` with a real embedding model when ready.
"""

from __future__ import annotations

import math
import hashlib
from dataclasses import dataclass
from typing import Callable, List, Dict, Tuple, Optional

import numpy as np


# ----------------------------
# Data model
# ----------------------------

@dataclass
class Utterance:
    speaker: str
    text: str
    # You can add timestamps if you want time-aware alignment later.


# ----------------------------
# Tokenization (simple)
# ----------------------------

def basic_word_tokenize(text: str) -> List[str]:
    """
    Minimal word tokenizer: lowercases and splits on whitespace.
    (Swap with a real tokenizer if needed.)
    """
    return [w.strip(".,!?;:\"'()[]{}").lower() for w in text.split() if w.strip(".,!?;:\"'()[]{}")]


def build_conversation_word_sequence(utterances: List[Utterance]) -> Tuple[List[str], List[Tuple[str, int]]]:
    """
    Returns:
      words: flattened word list across utterances
      word_meta: list mapping each word index -> (speaker, utterance_index)
    """
    words: List[str] = []
    word_meta: List[Tuple[str, int]] = []

    for ui, u in enumerate(utterances):
        toks = basic_word_tokenize(u.text)
        for _ in toks:
            words.append(_)
            word_meta.append((u.speaker, ui))
    return words, word_meta


# ----------------------------
# Embedding (default scaffold)
# ----------------------------

def stable_hash_vector(s: str, dim: int = 128) -> np.ndarray:
    """
    Deterministic pseudo-embedding:
    - hashes string into multiple seeds and produces a quasi-random unit vector.
    """
    # Make seeds from hash bytes
    h = hashlib.sha256(s.encode("utf-8")).digest()
    # Expand to dim with modular indexing
    vec = np.zeros(dim, dtype=np.float32)

    for i in range(dim):
        b = h[i % len(h)]
        # Map byte to value in [-1, 1]
        vec[i] = (b / 127.5) - 1.0

    # Add a tiny nonlinearity to avoid overly linear behavior
    vec = np.tanh(1.7 * vec)
    # Normalize
    norm = np.linalg.norm(vec) + 1e-12
    return vec / norm


# This is your plug point for a real LLM encoder.
# If you have a function that returns embeddings (dim-dim floats) for text, use it.
EmbedFn = Callable[[str], np.ndarray]


def embed_window_pseudo(window_text: str, embed_dim: int = 128) -> np.ndarray:
    return stable_hash_vector(window_text, dim=embed_dim)


def embed_window(
    window_tokens: List[str],
    embedder: EmbedFn,
    sep_token: str = " ",
) -> np.ndarray:
    """
    Embed a local window of spoken words.
    """
    w = sep_token.join(window_tokens)
    return embedder(w)


# ----------------------------
# Cross-correlation core
# ----------------------------

def cosine_sim_matrix(A: np.ndarray, B: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """
    A: [n, d], B: [m, d]
    returns: [n, m] cosine similarities
    """
    A_norm = A / (np.linalg.norm(A, axis=1, keepdims=True) + eps)
    B_norm = B / (np.linalg.norm(B, axis=1, keepdims=True) + eps)
    return A_norm @ B_norm.T


def cross_correlate_conversation(
    utterances: List[Utterance],
    embed_dim: int = 128,
    window_radius: int = 2,
    max_words: Optional[int] = None,
    embedder: Optional[EmbedFn] = None,
    align_across_speakers: bool = True,
) -> Dict[str, object]:
    """
    Creates:
      - word sequence
      - local window embeddings per word position
      - cross-correlation (similarity) matrix between word positions

    Returns a dict containing:
      words: list[str]
      sim_matrix: np.ndarray[n, n] cosine similarities
      speakers: list[str] per word position
      offsets_summary: list of top alignments (optional)
    """
    if embedder is None:
        embedder = lambda txt: embed_window_pseudo(txt, embed_dim=embed_dim)

    words, word_meta = build_conversation_word_sequence(utterances)
    if max_words is not None:
        words = words[:max_words]
        word_meta = word_meta[:max_words]

    n = len(words)
    speakers = [s for (s, _) in word_meta]

    # Build embeddings per word using local context window
    # For word i, use [i-R, ..., i+R]
    R = window_radius
    E = np.zeros((n, embed_dim), dtype=np.float32)

    for i in range(n):
        l = max(0, i - R)
        r = min(n, i + R + 1)
        window_tokens = words[l:r]
        E[i] = embed_window(window_tokens, embedder=embedder)

    # Cross-correlation matrix: cosine similarity between embeddings
    # sim[i, j] ~ how much word i "aligns" with word j in embedding space.
    sim = cosine_sim_matrix(E, E)

    # Optional: mask to focus cross-speaker alignment
    if align_across_speakers:
        for i in range(n):
            for j in range(n):
                if speakers[i] == speakers[j]:
                    # Keep self-similarity if you want; here we soften same-speaker links
                    sim[i, j] *= 0.15

    # Extract top alignments excluding trivial near-diagonal matches
    # (useful for conversation-level "replies" or "reflections")
    top_pairs: List[Tuple[int, int, float]] = []
    for i in range(n):
        # avoid extremely local matches if desired:
        for j in range(n):
            if abs(i - j) <= 1:
                continue
            top_pairs.append((i, j, float(sim[i, j])))
    top_pairs.sort(key=lambda x: x[2], reverse=True)
    top_pairs = top_pairs[:20]

    return {
        "words": words,
        "speakers": speakers,
        "sim_matrix": sim,
        "top_pairs": top_pairs,
        "config": {
            "embed_dim": embed_dim,
            "window_radius": window_radius,
            "n_words": n,
            "align_across_speakers": align_across_speakers,
            "embedder": getattr(embedder, "__name__", "custom_embedder"),
        },
    }


# ----------------------------
# Pretty printing / demo
# ----------------------------

def render_top_pairs(words: List[str], speakers: List[str], top_pairs: List[Tuple[int, int, float]], limit: int = 10) -> None:
    print("Top cross-word alignment pairs (i, j):")
    for (i, j, s) in top_pairs[:limit]:
        wi = words[i]
        wj = words[j]
        si = speakers[i]
        sj = speakers[j]
        print(f"  ({i}:{si} '{wi}')  <->  ({j}:{sj} '{wj}')  score={s:.4f}")


# ----------------------------
# Example usage
# ----------------------------

def main() -> None:
    convo = [
        Utterance(speaker="A", text="I think we should revisit the plan from earlier."),
        Utterance(speaker="B", text="Earlier? That was when you said it would work without friction."),
        Utterance(speaker="A", text="Right. But now the details matter; the path bends."),
    ]

    out = cross_correlate_conversation(
        convo,
        embed_dim=128,
        window_radius=2,
        align_across_speakers=True,
    )

    words = out["words"]
    speakers = out["speakers"]
    top_pairs = out["top_pairs"]

    render_top_pairs(words, speakers, top_pairs, limit=12)

    # Optional: inspect sim_matrix shape
    sim = out["sim_matrix"]
    print("\nsim_matrix shape:", sim.shape)


if __name__ == "__main__":
    main()
