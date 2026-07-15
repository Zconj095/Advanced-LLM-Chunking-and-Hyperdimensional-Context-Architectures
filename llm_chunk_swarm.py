"""
llm_chunk_swarm.py

Concept: an LLM that reads through millions of chunks across multiple documents
simultaneously.

This file provides a simulation framework:
- Multi-document chunking
- Concurrent “swarm” workers (asyncio)
- Prioritization / scheduling (simple pluggable ranker)
- Batched inference calls (simulated here; you can swap in real LLM API)
- Aggregation into document-level and global-level memory
- Throughput / backpressure control

No magical feel—just particle-like chunk streams and quantum-inspired state
aggregation (implemented as probability-weighted updates).
"""

from __future__ import annotations

import asyncio
import math
import os
import random
import time
from dataclasses import dataclass, field
from typing import (
    Any,
    AsyncIterator,
    Callable,
    Dict,
    Iterable,
    List,
    Optional,
    Tuple,
)


# ----------------------------
# Core data model
# ----------------------------

@dataclass(frozen=True)
class Chunk:
    doc_id: str
    chunk_id: int
    text: str
    start_char: int
    end_char: int


@dataclass
class DocState:
    """Aggregated state per document."""
    doc_id: str
    seen_chunks: int = 0
    # Probability-weighted “topic mass”
    topic_mass: Dict[str, float] = field(default_factory=dict)
    # Extracted keypoints / summaries (placeholder)
    keypoints: List[str] = field(default_factory=list)


@dataclass
class GlobalState:
    """Aggregated state across all documents."""
    seen_chunks: int = 0
    # Global topic distribution
    global_mass: Dict[str, float] = field(default_factory=dict)
    # Cross-document “links” discovered (placeholder)
    cross_links: List[Tuple[str, str]] = field(default_factory=list)


# ----------------------------
# Chunking & generation
# ----------------------------

def simple_chunk_text(
    text: str,
    doc_id: str,
    chunk_size: int = 800,
    overlap: int = 100,
) -> List[Chunk]:
    """Deterministically chunk text into overlapping windows."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap >= chunk_size:
        raise ValueError("overlap must be < chunk_size")

    chunks: List[Chunk] = []
    n = len(text)
    i = 0
    chunk_id = 0
    while i < n:
        j = min(n, i + chunk_size)
        chunk_text = text[i:j]
        if chunk_text.strip():
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    text=chunk_text,
                    start_char=i,
                    end_char=j,
                )
            )
            chunk_id += 1
        i = j - overlap
        if i < 0:  # just in case
            i = 0
    return chunks


def fabricate_corpus(
    doc_count: int,
    chunks_per_doc: int,
    vocab: Optional[List[str]] = None,
    seed: int = 7,
) -> Dict[str, List[Chunk]]:
    """
    Create a synthetic corpus with repeating “topic tokens”.
    This lets you simulate millions of chunks without real files.
    """
    rng = random.Random(seed)
    if vocab is None:
        vocab = [
            "quantum", "hyperdimensional", "attention", "retrieval", "alignment",
            "scheduler", "latent", "embedding", "constraint", "memory", "flux"
        ]

    corpus: Dict[str, List[Chunk]] = {}
    for d in range(doc_count):
        doc_id = f"doc_{d:05d}"
        # Create a long text then chunk it
        # Each chunk will contain topic tokens with noise.
        topic_tokens = rng.sample(vocab, k=min(5, len(vocab)))
        full_text_parts = []
        for c in range(chunks_per_doc):
            # fabricate a pseudo-sentence
            t = " ".join(
                rng.choice(topic_tokens) if rng.random() < 0.7 else rng.choice(vocab)
                for _ in range(rng.randint(18, 42))
            )
            full_text_parts.append(t + ".")
        full_text = " ".join(full_text_parts)
        # Chunk it into many pieces (but chunk_text uses chunk_size/overlap)
        # We'll instead just slice directly for more control:
        # We’ll convert each pseudo-sentence into “chunks” by re-chunking with small size.
        # For simplicity here, do fixed chunking into chunks_per_doc equal segments.
        # (For a real pipeline, replace with file reading + chunker.)
        chunk_len = max(1, len(full_text) // max(1, chunks_per_doc))
        chunks: List[Chunk] = []
        start = 0
        for ci in range(chunks_per_doc):
            end = start + chunk_len
            end = min(len(full_text), end)
            txt = full_text[start:end].strip()
            if not txt:
                txt = rng.choice(vocab)
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    chunk_id=ci,
                    text=txt,
                    start_char=start,
                    end_char=end,
                )
            )
            start = end
        corpus[doc_id] = chunks
    return corpus


# ----------------------------
# Ranking / scheduling
# ----------------------------

def default_ranker(chunk: Chunk) -> float:
    """
    A simplistic prioritizer:
    higher score if the chunk contains more “signal tokens”.
    Replace with embedding-based ranking in production.
    """
    signal = ("quantum", "hyperdimensional", "attention", "memory", "retrieval", "latent", "embedding")
    t = chunk.text.lower()
    score = sum(1 for s in signal if s in t) + 0.01 * (len(t) / 1000.0)
    # Add a tiny random jitter to avoid ties
    return float(score) + random.random() * 1e-3


@dataclass
class Scheduler:
    """
    Schedules chunks into a work queue using a priority heap.
    """
    ranker: Callable[[Chunk], float]
    max_queue: int = 200_000

    def schedule(
        self,
        corpus_chunks: Iterable[Chunk],
    ) -> List[Tuple[float, int, Chunk]]:
        items: List[Tuple[float, int, Chunk]] = []
        for idx, ch in enumerate(corpus_chunks):
            items.append((-self.ranker(ch), idx, ch))  # negative for max-heap behavior
        # Large corpora sorting can be heavy; in production use streaming + partial heaps.
        items.sort()
        return items


# ----------------------------
# Simulated LLM inference
# ----------------------------

TOPICS = [
    "quantum", "hyperdimensional", "attention", "retrieval",
    "alignment", "constraint", "memory", "embedding", "flux"
]

def simulate_llm(ch: Chunk) -> Dict[str, Any]:
    """
    Stand-in for an LLM call.
    Returns:
      - topic logits (soft evidence over topics)
      - extracted keypoint(s)
      - a lightweight “cross-link candidate”
    """
    text = ch.text.lower()
    # Convert token matches into pseudo-logits
    logits: Dict[str, float] = {}
    for t in TOPICS:
        base = 0.2
        if t in text:
            base += 2.0
        # Penalize if topic looks absent
        logits[t] = base + (random.random() - 0.5) * 0.05

    # Softmax
    m = max(logits.values())
    exps = {k: math.exp(v - m) for k, v in logits.items()}
    Z = sum(exps.values()) + 1e-9
    probs = {k: exps[k] / Z for k in exps}

    # “Keypoint” extraction placeholder
    # Pick top topic and create a short statement.
    best_topic = max(probs, key=probs.get)
    keypoint = f"{ch.doc_id}:{ch.chunk_id} evidence→{best_topic}"

    # Cross-link candidate: choose another topic if present patterns exist
    if probs.get("memory", 0) > 0.2 and "retrieval" in text:
        link = ("memory↔retrieval", ch.doc_id)
    else:
        link = ("local", ch.doc_id)

    return {
        "topic_probs": probs,
        "keypoint": keypoint,
        "link": link,
    }


# ----------------------------
# Quantum-ish aggregator (probability mass update)
# ----------------------------

def renormalize_mass(mass: Dict[str, float], temperature: float = 1.0) -> Dict[str, float]:
    """Apply temperature scaling + renormalize."""
    if not mass:
        return mass
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    # temperature scaling
    keys = list(mass.keys())
    vals = [mass[k] for k in keys]
    # convert to "log space" with floor
    floor = 1e-12
    logs = [math.log(max(v, floor)) / temperature for v in vals]
    mx = max(logs)
    exps = [math.exp(l - mx) for l in logs]
    Z = sum(exps) + 1e-12
    return {k: exps[i] / Z for i, k in enumerate(keys)}


def quantum_update(
    doc_state: DocState,
    global_state: GlobalState,
    topic_probs: Dict[str, float],
    strength: float = 1.0,
) -> None:
    """
    Quantum-inspired “interference” without magic:
    - interpret topic_probs as an amplitude-like distribution
    - update doc and global mass via additive evidence with normalization
    """
    # Strength is like measurement intensity; higher means more override.
    alpha = max(0.0, min(1.0, 0.15 + 0.85 * strength))

    # Update doc mass
    for t, p in topic_probs.items():
        doc_state.topic_mass[t] = (1 - alpha) * doc_state.topic_mass.get(t, 0.0) + alpha * p
        global_state.global_mass[t] = (1 - alpha) * global_state.global_mass.get(t, 0.0) + alpha * p

    # Occasionally renormalize to prevent drift
    if random.random() < 0.05:
        doc_state.topic_mass = renormalize_mass(doc_state.topic_mass, temperature=0.9)
        global_state.global_mass = renormalize_mass(global_state.global_mass, temperature=0.95)


# ----------------------------
# Swarm execution
# ----------------------------

class ChunkSwarmLLM:
    def __init__(
        self,
        corpus: Dict[str, List[Chunk]],
        *,
        workers: int = 64,
        batch_size: int = 16,
        strength: float = 1.0,
        queue_max_queue: int = 200_000,
        ranker: Callable[[Chunk], float] = default_ranker,
    ):
        self.corpus = corpus
        self.workers = workers
        self.batch_size = batch_size
        self.strength = strength
        self.ranker = ranker
        self.scheduler = Scheduler(ranker=ranker, max_queue=queue_max_queue)

        self.doc_states: Dict[str, DocState] = {
            doc_id: DocState(doc_id=doc_id) for doc_id in corpus.keys()
        }
        self.global_state = GlobalState()

        self._queue: asyncio.PriorityQueue[Tuple[float, int, Chunk]] = asyncio.PriorityQueue()
        self._stop = asyncio.Event()

        # Simple throughput stats
        self._t0 = time.time()
        self._processed = 0

    async def _producer(self) -> None:
        # Flatten all chunks from the corpus
        all_chunks: Iterable[Chunk] = (
            ch for chunks in self.corpus.values() for ch in chunks
        )
        scheduled = self.scheduler.schedule(all_chunks)

        # Bound the queue growth by pushing gradually.
        for item in scheduled:
            # PriorityQueue in asyncio is unbounded; emulate bounded queue via sleep/backpressure
            while self._queue.qsize() > self.scheduler.max_queue:
                await asyncio.sleep(0.01)
            await self._queue.put(item)

        # Signal completion by pushing sentinels
        for _ in range(self.workers):
            await self._queue.put((float("inf"), -1, Chunk("sentinel", -1, "", 0, 0)))

    async def _infer_batch(self, batch: List[Chunk]) -> List[Dict[str, Any]]:
        """
        Batch inference simulation.
        Replace this with real LLM calls using your favorite API.
        """
        # Simulate network/compute latency proportional to batch size
        await asyncio.sleep(0.001 + 0.0004 * len(batch))
        return [simulate_llm(ch) for ch in batch]

    async def _worker(self, wid: int) -> None:
        while True:
            prio, idx, first = await self._queue.get()
            if first.doc_id == "sentinel":
                self._queue.task_done()
                return

            # Gather up to batch_size-1 more chunks (greedy batching)
            batch = [first]
            while len(batch) < self.batch_size and not self._queue.empty():
                try:
                    _, _, ch = self._queue.get_nowait()
                except asyncio.QueueEmpty:
                    break
                if ch.doc_id == "sentinel":
                    # Put sentinel back for other workers
                    await self._queue.put((float("inf"), -1, ch))
                    break
                batch.append(ch)

            # “Measure” the batch
            outputs = await self._infer_batch(batch)

            # Update states
            for ch, out in zip(batch, outputs):
                doc_state = self.doc_states[ch.doc_id]
                doc_state.seen_chunks += 1
                self.global_state.seen_chunks += 1
                doc_state.keypoints.append(out["keypoint"])
                self.global_state.cross_links.append((out["link"][0], out["link"][1]))
                quantum_update(
                    doc_state,
                    self.global_state,
                    out["topic_probs"],
                    strength=self.strength,
                )

                self._processed += 1

            self._queue.task_done()

            # Lightweight progress indicator
            if self._processed % 50_000 == 0:
                dt = time.time() - self._t0
                rate = self._processed / max(1e-9, dt)
                print(f"[worker {wid}] processed={self._processed:,} chunks  rate={rate:,.1f}/s  queue={self._queue.qsize():,}")

    async def run(self) -> GlobalState:
        producer_task = asyncio.create_task(self._producer())

        worker_tasks = [asyncio.create_task(self._worker(wid=i)) for i in range(self.workers)]
        await producer_task
        await self._queue.join()  # wait until all chunks processed

        # Stop workers (they exit when they consume sentinel)
        await asyncio.gather(*worker_tasks)

        # Final renormalization
        self.global_state.global_mass = renormalize_mass(self.global_state.global_mass, temperature=0.95)
        return self.global_state


# ----------------------------
# Script entry point
# ----------------------------

def main():
    # Adjust these to scale up.
    # Example: doc_count * chunks_per_doc -> millions of chunks.
    doc_count = int(os.getenv("DOC_COUNT", "200"))          # 200 docs
    chunks_per_doc = int(os.getenv("CHUNKS_PER_DOC", "5000"))  # 200*5000=1,000,000 chunks

    workers = int(os.getenv("WORKERS", "64"))
    batch_size = int(os.getenv("BATCH_SIZE", "16"))

    print(f"Fabricating corpus: docs={doc_count} chunks/doc={chunks_per_doc} total={doc_count*chunks_per_doc:,}")
    corpus = fabricate_corpus(doc_count=doc_count, chunks_per_doc=chunks_per_doc, seed=7)

    swarm = ChunkSwarmLLM(
        corpus,
        workers=workers,
        batch_size=batch_size,
        strength=1.0,
        queue_max_queue=200_000,
        ranker=default_ranker,
    )

    async def runner():
        t0 = time.time()
        state = await swarm.run()
        dt = time.time() - t0

        top_topics = sorted(state.global_mass.items(), key=lambda kv: kv[1], reverse=True)[:5]
        print("\n=== Finished ===")
        print(f"Time: {dt:.2f}s")
        print(f"Total seen chunks: {state.seen_chunks:,}")
        print(f"Top global topics: {top_topics}")
        return state

    asyncio.run(runner())


if __name__ == "__main__":
    main()
