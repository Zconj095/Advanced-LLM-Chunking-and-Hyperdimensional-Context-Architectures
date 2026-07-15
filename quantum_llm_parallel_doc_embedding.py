# quantum_llm_parallel_doc_embedding.py
# Concept-file: "Deep" parallel analysis + embedding pipeline for many documents.
#
# Intent:
#  1) Parse & chunk multiple documents concurrently (parallel streams per document).
#  2) Use CPU-level parallelism consistent with Intel Hyper-Threading realities:
#     - treat logical cores as fine-grained lanes (threads/workers)
#     - control oversubscription and queueing to avoid thrash
#  3) Produce embeddings for chunks concurrently, then aggregate per-document.
#
# Notes:
#  - This is a *concept* file: it contains real code skeletons and architecture,
#    but the embedding model is stubbed by default. Plug in your embedding model
#    (e.g., SentenceTransformers, OpenAI embeddings, etc.).
#  - “Deep hyper-threading” is not directly exposed as a hardware API in Python;
#    we approximate by careful concurrency design, worker pinning (optional),
#    and adaptive batching/queue sizing.
#
#  - If you want true NUMA / core pinning, use taskset/numactl externally, or
#    extend with platform-specific affinity calls.
#
# Requirements:
#  pip install numpy
#
# Usage:
#  python quantum_llm_parallel_doc_embedding.py
#
# You can replace EMBEDDER with a real model.

from __future__ import annotations

import os
import math
import time
import queue
import random
import string
import threading
from dataclasses import dataclass
from typing import List, Dict, Tuple, Iterable, Optional, Any

import numpy as np


# -----------------------------
# Utilities
# -----------------------------

def _now() -> float:
    return time.perf_counter()


def estimate_chunk_plan(text_len: int, chunk_size: int, overlap: int) -> List[Tuple[int, int]]:
    """
    Deterministic chunk boundaries.
    Returns list of (start, end) indices.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must satisfy 0 <= overlap < chunk_size")

    if text_len <= chunk_size:
        return [(0, text_len)]

    step = chunk_size - overlap
    spans = []
    start = 0
    while start < text_len:
        end = min(start + chunk_size, text_len)
        spans.append((start, end))
        if end >= text_len:
            break
        start += step
    return spans


def chunk_text(text: str, chunk_size: int, overlap: int) -> List[str]:
    spans = estimate_chunk_plan(len(text), chunk_size, overlap)
    return [text[s:e] for (s, e) in spans]


def l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / (n + eps)


def stable_hash(s: str) -> int:
    # Simple deterministic hash for concept; replace with xxhash/sha if needed.
    h = 2166136261
    for ch in s:
        h ^= ord(ch)
        h *= 16777619
        h &= 0xFFFFFFFF
    return h


# -----------------------------
# Config
# -----------------------------

@dataclass
class PipelineConfig:
    # Chunking
    chunk_size: int = 1000
    overlap: int = 150

    # Parallelism concept:
    # logical workers ~ hyper-threading lanes.
    # Use min() to avoid oversubscription that can hurt throughput.
    max_workers: Optional[int] = None

    # Batching for embedding stage
    embed_batch_size: int = 16

    # Queue sizes to bound memory & reduce thrash
    max_inflight_chunks: int = 256

    # Optional: random slight jitter to desynchronize producers/consumers
    jitter_s: float = 0.0


# -----------------------------
# Document ingestion
# -----------------------------

def load_documents(paths_or_texts: Iterable[str]) -> List[str]:
    """
    Concept loader:
      - if you pass file paths, read them
      - else treat items as raw text
    """
    docs = []
    for item in paths_or_texts:
        if os.path.exists(item):
            with open(item, "r", encoding="utf-8", errors="ignore") as f:
                docs.append(f.read())
        else:
            docs.append(item)
    return docs


# -----------------------------
# Chunking worker (parallel streams)
# -----------------------------

def _chunk_worker(
    doc_id: int,
    text: str,
    chunk_size: int,
    overlap: int,
    out_q: "queue.Queue[Tuple[int, int, str]]",
    stop_event: threading.Event,
    jitter_s: float = 0.0,
):
    """
    Produces (doc_id, chunk_index, chunk_text).
    One thread per document can model "parallel streams" across docs.
    """
    if jitter_s:
        time.sleep(random.random() * jitter_s)

    chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
    for idx, ch in enumerate(chunks):
        if stop_event.is_set():
            return
        out_q.put((doc_id, idx, ch))


# -----------------------------
# Embedding stub (replace with real model)
# -----------------------------

class Embedder:
    """
    Conceptual embedder.
    Replace embed_batch() with your real embedding model.
    """

    def __init__(self, dim: int = 384, seed: int = 7):
        self.dim = dim
        self.rng = random.Random(seed)

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """
        Conceptual embeddings:
          - deterministic pseudo-embeddings based on text hash
          - replace with actual embeddings in production.
        """
        embs = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, t in enumerate(texts):
            h = stable_hash(t)
            # Deterministic pseudo-random vector:
            self.rng.seed(h)
            vec = [self.rng.random() * 2 - 1 for _ in range(self.dim)]
            embs[i] = np.array(vec, dtype=np.float32)
        return l2_normalize(embs)


# -----------------------------
# Embedding consumer worker(s)
# -----------------------------

def _embed_consumer(
    in_q: "queue.Queue[Tuple[int, int, str]]",
    out_q: "queue.Queue[Tuple[int, int, np.ndarray]]",
    embedder: Embedder,
    batch_size: int,
    stop_event: threading.Event,
    max_inflight_sleep_s: float = 0.0,
):
    """
    Consumes chunks from in_q, embeds in batches, pushes (doc_id, chunk_idx, emb).
    Multiple consumers represent parallel streams across chunk tasks.
    """
    batch: List[Tuple[int, int, str]] = []
    while not stop_event.is_set():
        try:
            item = in_q.get(timeout=0.05)
            batch.append(item)
            if max_inflight_sleep_s:
                time.sleep(max_inflight_sleep_s * random.random())
        except queue.Empty:
            pass

        # If batch full, embed
        if len(batch) >= batch_size:
            doc_ids = []
            chunk_idxs = []
            texts = []
            for (doc_id, idx, ch) in batch:
                doc_ids.append(doc_id)
                chunk_idxs.append(idx)
                texts.append(ch)
            embs = embedder.embed_batch(texts)
            for doc_id, idx, emb in zip(doc_ids, chunk_idxs, embs):
                out_q.put((doc_id, idx, emb))
            batch.clear()

        # Flush small batch if queue is idle-ish
        if stop_event.is_set() and batch:
            doc_ids = []
            chunk_idxs = []
            texts = []
            for (doc_id, idx, ch) in batch:
                doc_ids.append(doc_id)
                chunk_idxs.append(idx)
                texts.append(ch)
            embs = embedder.embed_batch(texts)
            for doc_id, idx, emb in zip(doc_ids, chunk_idxs, embs):
                out_q.put((doc_id, idx, emb))
            batch.clear()


# -----------------------------
# Aggregator
# -----------------------------

def aggregate_document_embeddings(
    doc_id: int,
    chunk_count: int,
    received: Dict[int, np.ndarray],
    mode: str = "mean",
) -> np.ndarray:
    """
    Combine chunk embeddings for a document into a single vector.
    mode:
      - "mean": mean of chunk embeddings
      - "first": first chunk embedding (for demo)
    """
    if chunk_count == 0:
        return np.zeros((1,), dtype=np.float32)

    if len(received) < chunk_count:
        # partial aggregation (concept)
        # in a real pipeline you'd wait for all chunk embeddings
        pass

    if mode == "first":
        return received[min(received.keys())]

    # mean
    vecs = [received[i] for i in sorted(received.keys())]
    mat = np.stack(vecs, axis=0)
    v = mat.mean(axis=0)
    return l2_normalize(v)


# -----------------------------
# Main pipeline
# -----------------------------

def run_pipeline(documents: List[str], config: PipelineConfig) -> Dict[str, Any]:
    """
    End-to-end concept pipeline:
      - chunk producers per document (parallel streams)
      - embed consumers per logical worker lane
      - aggregate per-document embedding

    Hyper-threading mapping (conceptual):
      - Producers = #docs (or capped) threads
      - Consumers = max_workers threads for CPU-bound embedding calls
      - Tune max_workers to avoid oversubscription.
    """
    num_docs = len(documents)
    if num_docs == 0:
        return {"documents": [], "embeddings": {}}

    # Determine worker count:
    # If not set, use ~ number of CPUs; cap for stability.
    cpu_count = os.cpu_count() or 4
    if config.max_workers is None:
        # concept: logical cores are hyper-threads; use cpu_count
        # but cap to avoid runaway memory/latency.
        config.max_workers = min(32, max(2, cpu_count))

    chunk_in_q: "queue.Queue[Tuple[int, int, str]]" = queue.Queue(maxsize=config.max_inflight_chunks)
    embed_out_q: "queue.Queue[Tuple[int, int, np.ndarray]]" = queue.Queue(maxsize=config.max_inflight_chunks)

    stop_event = threading.Event()

    embedder = Embedder(dim=384)

    # Precompute chunk counts per doc (so aggregator knows expected count)
    chunk_counts: List[int] = []
    for t in documents:
        spans = estimate_chunk_plan(len(t), config.chunk_size, config.overlap)
        chunk_counts.append(len(spans))

    expected_total_chunks = sum(chunk_counts)

    # Start chunk producer threads (one per document).
    producers: List[threading.Thread] = []
    for doc_id, text in enumerate(documents):
        t = threading.Thread(
            target=_chunk_worker,
            args=(doc_id, text, config.chunk_size, config.overlap, chunk_in_q, stop_event, config.jitter_s),
            daemon=True,
        )
        producers.append(t)

    # Start embed consumer threads (represent parallel lanes).
    consumers: List[threading.Thread] = []
    for _ in range(config.max_workers):
        t = threading.Thread(
            target=_embed_consumer,
            args=(chunk_in_q, embed_out_q, embedder, config.embed_batch_size, stop_event),
            daemon=True,
        )
        consumers.append(t)

    t0 = _now()

    for t in producers:
        t.start()
    for t in consumers:
        t.start()

    # Aggregation: collect embeddings per doc, per chunk idx.
    per_doc_received: List[Dict[int, np.ndarray]] = [dict() for _ in range(num_docs)]
    received_chunks = 0

    # Consume until all chunks are embedded.
    while received_chunks < expected_total_chunks:
        try:
            doc_id, chunk_idx, emb = embed_out_q.get(timeout=0.25)
        except queue.Empty:
            continue

        per_doc_received[doc_id][chunk_idx] = emb
        received_chunks += 1

    # Stop threads
    stop_event.set()

    # Wait a moment for consumers to flush
    time.sleep(0.1)

    # Build final doc embeddings
    doc_embeddings = {}
    for doc_id in range(num_docs):
        vec = aggregate_document_embeddings(
            doc_id=doc_id,
            chunk_count=chunk_counts[doc_id],
            received=per_doc_received[doc_id],
            mode="mean",
        )
        doc_embeddings[doc_id] = vec

    elapsed = _now() - t0

    return {
        "config": config,
        "num_docs": num_docs,
        "chunk_counts": chunk_counts,
        "expected_total_chunks": expected_total_chunks,
        "elapsed_s": elapsed,
        "doc_embeddings": doc_embeddings,
        "dim": embedder.dim,
    }


# -----------------------------
# Demo
# -----------------------------

def _make_demo_doc(seed: int, length: int) -> str:
    rnd = random.Random(seed)
    words = []
    for _ in range(length // 6):
        w = "".join(rnd.choice(string.ascii_lowercase) for _ in range(rnd.randint(3, 8)))
        words.append(w)
    return " ".join(words)


if __name__ == "__main__":
    # Create demo "documents"
    docs = [
        _make_demo_doc(1, 6000),
        _make_demo_doc(2, 8000),
        _make_demo_doc(3, 4200),
    ]

    cfg = PipelineConfig(
        chunk_size=1000,
        overlap=150,
        # max_workers can be tuned:
        # - too low => underutilize hyper-thread lanes
        # - too high => oversubscription overhead
        max_workers=None,
        embed_batch_size=24,
        max_inflight_chunks=256,
        jitter_s=0.001,
    )

    result = run_pipeline(docs, cfg)

    print("=== Pipeline Concept Result ===")
    print(f"Docs: {result['num_docs']}")
    print(f"Chunk counts: {result['chunk_counts']}")
    print(f"Total chunks: {result['expected_total_chunks']}")
    print(f"Elapsed: {result['elapsed_s']:.3f}s")
    print(f"Embedding dim: {result['dim']}")
    for doc_id, vec in result["doc_embeddings"].items():
        print(f"Doc {doc_id} embedding (first 5 dims): {vec[:5]}")
