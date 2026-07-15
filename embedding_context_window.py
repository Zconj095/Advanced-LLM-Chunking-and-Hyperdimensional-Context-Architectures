#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Concept demo: "LLM context window becomes the embedding context window."

Idea:
- Usual pipelines: LLM has its own context window; embeddings have their own fixed text chunking/windowing.
- This toy model flips it: the *effective embedding horizon* is set by the *LLM context window*.
- We then chunk documents using a window size derived from the LLM context limit.
- For retrieved chunks, we also build a "context-to-embedding transposition map":
    LLM_context -> embedding_chunk_window -> retrieval budget.

This is a conceptual, game-design / systems-design style prototype, not an actual production retriever.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Tuple, Dict


# -----------------------------
# Core "systems" primitives
# -----------------------------

def tokenize(text: str) -> List[str]:
    # Toy tokenizer: whitespace tokens.
    return text.split()

def detokenize(tokens: List[str]) -> str:
    return " ".join(tokens)

def sliding_windows(tokens: List[str], window_size: int, stride: int) -> List[List[str]]:
    if window_size <= 0:
        raise ValueError("window_size must be positive")
    if stride <= 0:
        raise ValueError("stride must be positive")
    if not tokens:
        return []

    out = []
    for start in range(0, max(1, len(tokens) - window_size + 1), stride):
        window = tokens[start:start + window_size]
        if len(window) < window_size:
            # Keep the last partial window (retrieval sometimes benefits from shorter tails)
            out.append(window)
            break
        out.append(window)
    return out


# -----------------------------
# "Embedding" placeholder
# -----------------------------

def embed_chunk(chunk_tokens: List[str], dim: int = 128, seed: int = 0) -> List[float]:
    """
    Toy embedding:
    - deterministically hashes tokens into a vector
    - sums into dim buckets
    """
    rng = random.Random(seed + len(chunk_tokens))
    vec = [0.0] * dim
    for t in chunk_tokens:
        h = abs(hash(t))
        idx = h % dim
        # soft contribution (not meaningful, but stable)
        vec[idx] += (1.0 + (rng.random() - 0.5) * 0.1)
    # l2 normalize
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# -----------------------------
# The key mechanism:
# "LLM context window becomes embedding context window"
# -----------------------------

@dataclass
class LLMConfig:
    context_window_tokens: int          # e.g. 8192
    generation_budget_tokens: int      # e.g. 1024
    retrieval_top_k: int               # e.g. 8

@dataclass
class EmbeddingConfig:
    # Normally you'd have an independent embedding chunk/window size.
    # Here we explicitly DO NOT: we derive it from LLMConfig.context_window_tokens.
    dim: int = 128
    stride_ratio: float = 0.5          # stride = window * ratio
    min_chunk_tokens: int = 64         # avoid pathological tiny windows


def derive_embedding_window_from_llm(cfg_llm: LLMConfig, cfg_emb: EmbeddingConfig) -> Tuple[int, int]:
    """
    The "transposition rule":
      embedding_window_tokens := f(llm_context_window_tokens)

    We reserve some tokens of the LLM window for:
    - prompt scaffolding
    - query tokens
    - system instructions
    - response budget

    Remaining tokens become the effective embedding horizon.
    """
    reserved_for_prompt = max(64, int(0.06 * cfg_llm.context_window_tokens))
    query_tokens_budget = min(256, int(0.03 * cfg_llm.context_window_tokens))  # toy heuristic

    available = cfg_llm.context_window_tokens - cfg_llm.generation_budget_tokens
    available -= reserved_for_prompt
    available -= query_tokens_budget

    available = max(cfg_emb.min_chunk_tokens, available)
    window = int(available)

    stride = max(1, int(window * cfg_emb.stride_ratio))
    return window, stride


@dataclass
class TranspositionMap:
    """
    Context-to-embedding transposition:
      LLM window -> embedding chunk window + stride + retrieval budget
    """
    embedding_window_tokens: int
    embedding_stride_tokens: int
    retrieval_top_k: int


def build_transposition_map(cfg_llm: LLMConfig, cfg_emb: EmbeddingConfig) -> TranspositionMap:
    w, s = derive_embedding_window_from_llm(cfg_llm, cfg_emb)
    return TranspositionMap(
        embedding_window_tokens=w,
        embedding_stride_tokens=s,
        retrieval_top_k=cfg_llm.retrieval_top_k
    )


# -----------------------------
# Retriever simulation
# -----------------------------

def chunk_document(doc: str, window_tokens: int, stride_tokens: int) -> List[str]:
    tokens = tokenize(doc)
    windows = sliding_windows(tokens, window_tokens, stride_tokens)
    return [detokenize(w) for w in windows if w]

def embed_corpus(chunks: List[str], dim: int) -> List[List[float]]:
    # embed each chunk
    return [embed_chunk(tokenize(ch), dim=dim, seed=7) for ch in chunks]

def retrieve(query: str, chunks: List[str], embeddings: List[List[float]], dim: int, top_k: int) -> List[Tuple[str, float]]:
    q_emb = embed_chunk(tokenize(query), dim=dim, seed=11)
    scored = [(chunks[i], cosine(q_emb, embeddings[i])) for i in range(len(chunks))]
    scored.sort(key=lambda x: x[1], reverse=True)
    return scored[:top_k]


# -----------------------------
# Example usage
# -----------------------------

DEMO_CORPUS = [
    "The quick brown fox jumps over the lazy dog in the quiet forest of memory.",
    "In quantum cognition, context windows shape what can be retrieved and recomposed into meaning.",
    "Embeddings often operate on fixed chunk sizes, but retrieval quality can depend on how windows are aligned.",
    "A system can transpose its reasoning horizon: the LLM context window sets the embedding horizon.",
    "This prototype demonstrates chunking derived from the LLM context window rather than an independent embedding window."
]

def run_demo(llm_context_window_tokens: int) -> None:
    cfg_llm = LLMConfig(
        context_window_tokens=llm_context_window_tokens,
        generation_budget_tokens=512,
        retrieval_top_k=4
    )
    cfg_emb = EmbeddingConfig(dim=96, stride_ratio=0.5)

    tmap = build_transposition_map(cfg_llm, cfg_emb)
    print(f"\n=== LLM context window: {llm_context_window_tokens} tokens ===")
    print("TranspositionMap:")
    print(f"  embedding_window_tokens = {tmap.embedding_window_tokens}")
    print(f"  embedding_stride_tokens = {tmap.embedding_stride_tokens}")
    print(f"  retrieval_top_k        = {tmap.retrieval_top_k}")

    # Chunk all documents using derived embedding window
    all_chunks: List[str] = []
    for doc in DEMO_CORPUS:
        all_chunks.extend(chunk_document(doc, tmap.embedding_window_tokens, tmap.embedding_stride_tokens))

    print(f"\nGenerated {len(all_chunks)} embedding chunks.")

    # Embed corpus chunks
    embeddings = embed_corpus(all_chunks, dim=cfg_emb.dim)

    # Retrieve using a query
    query = "How does context window alignment affect retrieval and recomposition?"
    top = retrieve(query, all_chunks, embeddings, dim=cfg_emb.dim, top_k=tmap.retrieval_top_k)

    print("\nTop retrieved chunks (toy cosine similarity):")
    for i, (ch, score) in enumerate(top, 1):
        snippet = ch[:110] + ("..." if len(ch) > 110 else "")
        print(f"  {i}. score={score:.4f} | {snippet}")


if __name__ == "__main__":
    # Try a couple context windows to see the embedding chunk horizon change.
    run_demo(1024)
    run_demo(4096)
    run_demo(8192)
