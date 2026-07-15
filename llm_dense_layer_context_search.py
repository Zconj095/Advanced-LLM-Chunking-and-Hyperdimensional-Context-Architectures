# llm_dense_layer_context_search.py
"""
Concept: an LLM searching through multiple dense layers of context within a document.

This file simulates:
- Chunking a document
- Creating "dense layers" of progressively abstract context
- A retrieval/search loop that uses a scoring function across layers
- A final context assembly step (transpiled/constructed) from selected spans

No external ML dependencies: everything is deterministic + pluggable.

If you want, I can extend this to a real embedding-based retriever
(using sentence-transformers / OpenAI embeddings) and an actual LLM call.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional


# -----------------------------
# Utilities
# -----------------------------

def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[\t\r\n]+", " ", s)
    s = re.sub(r"[^a-z0-9\s\.\,\-\:\;\?\!]", "", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def tokenize(s: str) -> List[str]:
    s = normalize_text(s)
    # Keep it simple: alnum tokens
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)?", s)


def jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / max(1, len(sa | sb))


def cosine_sim_from_bow(a_tokens: List[str], b_tokens: List[str]) -> float:
    # Fast-ish bag-of-words "cosine" without heavy dependencies
    # Build counts
    def counts(tokens):
        d: Dict[str, int] = {}
        for t in tokens:
            d[t] = d.get(t, 0) + 1
        return d

    ca, cb = counts(a_tokens), counts(b_tokens)
    if not ca or not cb:
        return 0.0

    # dot product
    dot = 0.0
    for k, va in ca.items():
        vb = cb.get(k)
        if vb is not None:
            dot += float(va * vb)

    na = sum(v * v for v in ca.values())
    nb = sum(v * v for v in cb.values())
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom == 0:
        return 0.0
    return dot / denom


# -----------------------------
# Data models
# -----------------------------

@dataclass
class Chunk:
    idx: int
    start_char: int
    end_char: int
    text: str


@dataclass
class DenseLayer:
    """
    A layer is an abstraction over the original document.
    - Layer 0: surface chunks
    - Layer 1: groups of chunks -> "higher-level summaries" (simulated via concatenation)
    - Layer 2: even more abstract -> "themes" (simulated via keyword compression)
    """
    level: int
    spans: List[Tuple[int, int]]  # (chunk_idx_start, chunk_idx_end)
    texts: List[str]                # layer-context per span


@dataclass
class SearchHit:
    layer_level: int
    span: Tuple[int, int]
    score: float
    context_text: str


# -----------------------------
# Chunking + Dense Layering
# -----------------------------

def chunk_document(doc: str, max_chars: int = 600, overlap: int = 120) -> List[Chunk]:
    """
    Simple character-based chunker.
    """
    doc = doc or ""
    chunks: List[Chunk] = []
    n = len(doc)
    if n == 0:
        return chunks

    start = 0
    idx = 0
    while start < n:
        end = min(n, start + max_chars)
        text = doc[start:end].strip()
        if text:
            chunks.append(Chunk(idx=idx, start_char=start, end_char=end, text=text))
            idx += 1
        if end == n:
            break
        start = max(0, end - overlap)
    return chunks


def build_dense_layers(
    chunks: List[Chunk],
    max_layer: int = 3,
    group_size: int = 3
) -> List[DenseLayer]:
    """
    Build multiple dense layers of context abstraction.

    Layer creation strategy (simulated):
    - Layer 0: each chunk is its own span/context
    - Layer 1+: group consecutive chunks; represent as concatenated text
    - Final layer: compress via keyword extraction (simulated "theme space")
    """
    if not chunks:
        return []

    layers: List[DenseLayer] = []

    # Layer 0
    spans0 = [(c.idx, c.idx) for c in chunks]
    texts0 = [c.text for c in chunks]
    layers.append(DenseLayer(level=0, spans=spans0, texts=texts0))

    # Higher layers
    for level in range(1, max_layer):
        prev = layers[level - 1]
        new_spans: List[Tuple[int, int]] = []
        new_texts: List[str] = []

        # Group span indices (on chunk indices domain)
        # approximate: take groups of group_size over the previous "span list"
        # and map back to chunk-index range.
        items_per_group = max(2, group_size + level - 1)
        i = 0
        while i < len(prev.spans):
            j = min(len(prev.spans) - 1, i + items_per_group - 1)
            span_start_chunk = prev.spans[i][0]
            span_end_chunk = prev.spans[j][1]
            new_spans.append((span_start_chunk, span_end_chunk))

            # Concatenate the surface texts from those chunk indices
            # (This is "dense" in the sense it increases context density.)
            slice_texts = []
            for ci in range(span_start_chunk, span_end_chunk + 1):
                slice_texts.append(chunks[ci].text)
            concat = " ".join(slice_texts)

            # Optionally compress at the last layer
            if level == max_layer - 1:
                # keyword compression simulation:
                # take top-K tokens by frequency
                tokens = tokenize(concat)
                freq: Dict[str, int] = {}
                for t in tokens:
                    freq[t] = freq.get(t, 0) + 1
                top = sorted(freq.items(), key=lambda x: x[1], reverse=True)[:28]
                kw = " ".join(t for t, _ in top)
                # keep some structural hints
                new_texts.append(f"[THEME_LAYER_{level}] keywords: {kw}")
            else:
                new_texts.append(f"[LAYER_{level}] {concat}")

            i = j + 1

        layers.append(DenseLayer(level=level, spans=new_spans, texts=new_texts))

    return layers


# -----------------------------
# Query-driven multi-layer search
# -----------------------------

def score_context(query: str, context: str, mode: str = "hybrid") -> float:
    """
    A simple scoring function mixing lexical overlap signals.

    mode:
    - "jaccard": set overlap
    - "cosine": bag-of-words cosine
    - "hybrid": weighted sum
    """
    q_toks = tokenize(query)
    c_toks = tokenize(context)

    if mode == "jaccard":
        return jaccard(q_toks, c_toks)
    if mode == "cosine":
        return cosine_sim_from_bow(q_toks, c_toks)
    # hybrid
    return 0.55 * cosine_sim_from_bow(q_toks, c_toks) + 0.45 * jaccard(q_toks, c_toks)


def multi_layer_search(
    query: str,
    chunks: List[Chunk],
    layers: List[DenseLayer],
    top_k_per_layer: int = 2,
    mode: str = "hybrid",
    layer_preference: Optional[Dict[int, float]] = None,
) -> List[SearchHit]:
    """
    Search across multiple dense layers and return best hits per layer.
    """
    if layer_preference is None:
        # Prefer deeper layers slightly (more abstract context) but not too much.
        # You can tune these weights.
        layer_preference = {0: 1.0, 1: 0.98, 2: 0.95, 3: 0.92}

    hits: List[SearchHit] = []
    for layer in layers:
        scored: List[Tuple[float, int]] = []
        for i, ctx in enumerate(layer.texts):
            s = score_context(query, ctx, mode=mode)
            # Apply preference by layer depth
            s *= layer_preference.get(layer.level, 1.0)
            scored.append((s, i))

        scored.sort(key=lambda x: x[0], reverse=True)
        for s, idx in scored[:top_k_per_layer]:
            hit = SearchHit(
                layer_level=layer.level,
                span=layer.spans[idx],
                score=s,
                context_text=layer.texts[idx],
            )
            hits.append(hit)

    # Global sort: best across all layers
    hits.sort(key=lambda h: h.score, reverse=True)
    return hits


# -----------------------------
# Context assembly / transpilation
# -----------------------------

def assemble_context(
    query: str,
    hits: List[SearchHit],
    chunks: List[Chunk],
    max_context_chars: int = 1600
) -> str:
    """
    Build final context by selecting chunk spans implied by multi-layer hits.
    This is "transpilation": map abstract layer spans back to concrete chunk spans.
    """
    if not hits:
        return ""

    # Take unique spans from hits, ordered by score
    span_set = set()
    ordered_spans: List[Tuple[int, int]] = []
    for h in hits:
        s = h.span
        if s not in span_set:
            span_set.add(s)
            ordered_spans.append(s)

    # Expand spans into chunk indices, and then add in score order with dedup
    selected_chunk_indices: List[int] = []
    seen_chunks = set()
    for (a, b) in ordered_spans:
        for ci in range(a, b + 1):
            if ci not in seen_chunks and 0 <= ci < len(chunks):
                selected_chunk_indices.append(ci)
                seen_chunks.add(ci)

    # Render context
    buffer = []
    total = 0
    for ci in selected_chunk_indices:
        t = chunks[ci].text.strip()
        if not t:
            continue
        # Approx char budget
        if total + len(t) + 1 > max_context_chars:
            break
        buffer.append(f"[CHUNK_{ci}] {t}")
        total += len(t) + 1

    header = normalize_text(query)
    assembled = (
        f"[QUERY] {header}\n"
        f"[ASSEMBLED_CONTEXT] {len(buffer)} chunks\n\n"
        + "\n\n".join(buffer)
    )
    return assembled


# -----------------------------
# Demo runner
# -----------------------------

def demo() -> None:
    doc = """
    Quantum cognition explores how minds might model uncertainty.
    Dense layers of context can represent different abstraction levels:
    surface facts, grouped themes, and higher-level summaries.

    In modern NLP, retrieval augments generation: a model searches relevant
    spans from a document, then assembles an answer context.

    This script simulates that process: chunking -> dense-layer abstraction ->
    multi-layer scoring -> context assembly.
    """

    query = "How does dense layer context retrieval work in document search?"

    chunks = chunk_document(doc, max_chars=180, overlap=40)
    layers = build_dense_layers(chunks, max_layer=3, group_size=2)

    hits = multi_layer_search(
        query=query,
        chunks=chunks,
        layers=layers,
        top_k_per_layer=2,
        mode="hybrid",
        layer_preference={0: 1.0, 1: 1.02, 2: 0.98},
    )

    assembled = assemble_context(query, hits, chunks, max_context_chars=900)

    print("=== TOP HITS ===")
    for h in hits[:6]:
        print(f"Layer {h.layer_level} span={h.span} score={h.score:.4f}")
        # Print a snippet
        snippet = h.context_text.replace("\n", " ")
        print("  ", snippet[:120] + ("..." if len(snippet) > 120 else ""))
    print("\n=== FINAL ASSEMBLED CONTEXT ===\n")
    print(assembled)


if __name__ == "__main__":
    demo()
