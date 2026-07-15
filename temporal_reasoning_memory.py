# temporal_reasoning_memory.py
# Conceptual prototype: "Temporal Reasoning Text Across Memory"
# Short-term (ns..hours) + long-term (hours..decades) over vast timeframes
# using ONLY text data. Designed for game/AI prototyping, not for claiming
# real-world physical timing—it's a computational time-embedding + retrieval system.

from __future__ import annotations

import math
import time
import hashlib
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional, Iterable
import random


# -----------------------------
# Utilities
# -----------------------------

def stable_hash(text: str) -> int:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(h[:16], 16)


def now_ns() -> int:
    return int(time.time() * 1e9)


def softmax(xs: List[float], tau: float = 1.0) -> List[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp((x - m) / max(tau, 1e-9)) for x in xs]
    s = sum(exps) + 1e-12
    return [e / s for e in exps]


def cosine_sim(a: List[float], b: List[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a)) + 1e-12
    nb = math.sqrt(sum(y*y for y in b)) + 1e-12
    return dot / (na * nb)


# -----------------------------
# Text-only Embedding (Conceptual)
# -----------------------------
# This is a lightweight, deterministic embedding so the file is runnable
# without external model dependencies.
#
# Replace with a real LLM embedding or transformer encoder for production.

@dataclass
class TextEmbedder:
    dim: int = 96

    def embed(self, text: str) -> List[float]:
        # "Quantum-ish" trick: use multiple hashed n-grams to distribute energy into basis.
        # Energy spreads across dimensions; deterministic by text.
        v = [0.0] * self.dim
        t = text.lower()
        ngrams = set()
        for n in (2, 3, 4):
            for i in range(max(0, len(t) - n + 1)):
                ngrams.add(t[i:i+n])
        if not ngrams:
            ngrams = {t}

        for g in ngrams:
            h = stable_hash(g)
            idx = h % self.dim
            # signed amplitude from another hash partition
            sign = 1.0 if (h >> 1) & 1 else -1.0
            # "phase" like multiplier (still deterministic): map to [-1,1]
            phase = ((h % 997) / 498.5) - 1.0
            v[idx] += sign * phase

        # normalize
        norm = math.sqrt(sum(x*x for x in v)) + 1e-12
        return [x / norm for x in v]


# -----------------------------
# Temporal Memory: The Core Concept
# -----------------------------
# We model each memory item with:
# - text embedding e
# - a time anchor t0 (when it was stored)
# - a "time-scale" mixture that supports:
#   short-term (fast decay) and long-term (slow decay)
# - a multi-horizon retrieval score that depends on:
#   similarity in embedding space + temporal alignment
#
# Retrieval computes:
#   score(q, m) = sim(q,m) * Π_h temporal_gate_h(Δt, h)
#
# where temporal_gate_h is a soft window centered on each horizon h.
#
# This yields "reasoning across temporal memory" using text only.

@dataclass
class MemoryItem:
    text: str
    embedding: List[float]
    stored_at_ns: int
    # additional metadata
    tags: Tuple[str, ...] = ()
    # precomputed signature / key for quick reuse
    key: str = ""


class TemporalMemoryBank:
    def __init__(
        self,
        embedder: TextEmbedder,
        dim: int = 96,
        short_horizons: Optional[List[float]] = None,  # ns..hours in ns units
        long_horizons: Optional[List[float]] = None,   # hours..decades in ns units
        capacity: int = 50_000,
    ):
        self.embedder = embedder
        self.dim = dim
        self.capacity = capacity

        # Horizons are time-scales (ns). Multiple horizons create a "temporal lattice."
        # Use log-spaced windows by default.
        # Example horizons: ns, us, ms, s, min, hour, day, month, year, decade
        ns = 1.0
        us = 1e3
        ms = 1e6
        s  = 1e9
        m  = 60*s
        h  = 60*m
        d  = 24*h
        mo = 30*d
        y  = 365*d
        dec = 10*y

        if short_horizons is None:
            short_horizons = [ns, us, ms, s, 10*s, m, 10*m, h]
        if long_horizons is None:
            long_horizons = [d, 3*d, 7*d, 30*d, mo, 2*y, 5*y, dec]

        self.short_horizons = short_horizons
        self.long_horizons = long_horizons

        self.items: List[MemoryItem] = []
        self.index: Dict[str, int] = {}  # key -> index

        # Cache for text->embedding reuse
        self._embed_cache: Dict[str, List[float]] = {}

        # Mixture weights: how strongly each horizon gates retrieval
        self.mix_short = [1.0 / len(self.short_horizons)] * len(self.short_horizons)
        self.mix_long = [1.0 / len(self.long_horizons)] * len(self.long_horizons)

    def _key(self, text: str, tags: Tuple[str, ...]) -> str:
        raw = "|".join(tags) + "::" + text
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]

    def _embed_cached(self, text: str) -> List[float]:
        if text not in self._embed_cache:
            self._embed_cache[text] = self.embedder.embed(text)
        return self._embed_cache[text]

    def add(self, text: str, tags: Iterable[str] = (), stored_at_ns: Optional[int] = None) -> None:
        tags_t = tuple(tags)
        key = self._key(text, tags_t)
        if key in self.index:
            return

        if stored_at_ns is None:
            stored_at_ns = now_ns()

        emb = self._embed_cached(text)
        item = MemoryItem(text=text, embedding=emb, stored_at_ns=stored_at_ns, tags=tags_t, key=key)

        if len(self.items) >= self.capacity:
            # Soft eviction: remove an item with low "importance"
            # importance proxy: very old + not referenced (no ref counts in this simple prototype).
            # We approximate by removing the oldest item.
            # (Replace with learned policy in a real system.)
            oldest_idx = min(range(len(self.items)), key=lambda i: self.items[i].stored_at_ns)
            old_key = self.items[oldest_idx].key
            del self.index[old_key]
            self.items.pop(oldest_idx)

            # index shift fix
            self.index = {it.key: i for i, it in enumerate(self.items)}

        self.items.append(item)
        self.index[key] = len(self.items) - 1

    # Temporal gating functions
    # We use "soft window" gating: exp(-(log(Δt/h))^2 / (2σ^2))
    # This creates retrieval sensitivity across log-time scales.
    def _temporal_gate(self, dt_ns: float, horizon_ns: float, sigma: float = 0.45) -> float:
        if dt_ns < 0:
            # In conceptual systems, treat negative dt as "before": allow retrieval but dampen heavily.
            dt_ns = abs(dt_ns) * 10.0
        if horizon_ns <= 0:
            return 0.0
        r = math.log((dt_ns + 1.0) / (horizon_ns + 1e-9))
        return math.exp(-(r * r) / (2.0 * sigma * sigma))

    def retrieve(
        self,
        query_text: str,
        t_query_ns: Optional[int] = None,
        k: int = 8,
        horizon_mix: float = 0.55,
        tags: Optional[Iterable[str]] = None,
    ) -> List[Tuple[MemoryItem, float]]:
        """
        horizon_mix: blend between short-term and long-term gating.
          0   -> only long-term horizons
          1   -> only short-term horizons
        """
        if t_query_ns is None:
            t_query_ns = now_ns()
        q_emb = self._embed_cached(query_text)
        tags_set = set(tags) if tags is not None else None

        scores: List[Tuple[int, float]] = []

        for i, it in enumerate(self.items):
            if tags_set is not None:
                if not (tags_set.intersection(set(it.tags))):
                    continue

            dt = float(t_query_ns - it.stored_at_ns)

            # Embedding similarity is the "text semantics overlap"
            sim = cosine_sim(q_emb, it.embedding)

            # Short-term gate mixture
            g_short = 0.0
            for w, h in zip(self.mix_short, self.short_horizons):
                g_short += w * self._temporal_gate(dt, h)

            # Long-term gate mixture
            g_long = 0.0
            for w, h in zip(self.mix_long, self.long_horizons):
                g_long += w * self._temporal_gate(dt, h)

            # Blend: short-term vs long-term horizons
            g = horizon_mix * g_short + (1.0 - horizon_mix) * g_long

            # Combine:
            # score = sim^α * (gate)^β
            # Here we keep it simple but stable.
            alpha = 1.2
            beta = 1.6
            sim_pos = max(sim, 0.0)  # for text-only semantic overlap
            score = (sim_pos ** alpha) * (g ** beta)

            scores.append((i, score))

        scores.sort(key=lambda x: x[1], reverse=True)
        top = scores[:k]
        return [(self.items[i], s) for i, s in top]

    def reason_across_time(
        self,
        problem_text: str,
        horizons_schedule: Optional[List[Tuple[float, float]]] = None,
        # list of (horizon_mix, t_offset_ns)
        # horizon_mix: 0..1 blend short vs long at each "time-slice"
        # t_offset_ns: how far in simulated "query time" to look (for contrast)
        n_passes: int = 4,
        k: int = 8,
    ) -> Dict[str, object]:
        """
        Conceptual "multi-temporal pass" reasoning:
          - do multiple retrievals with different horizon mixes
          - merge evidence snippets into a short "reasoning trace" (text-only)
        """
        t0 = now_ns()
        if horizons_schedule is None:
            # Example: start near short memory, then broaden to long horizons.
            # Offsets create an illusion of temporal questions.
            s = [0.85, 0.65, 0.4, 0.15]
            offsets = [0, int(5*60*1e9), int(7*24*3600*1e9), int(10*365*24*3600*1e9)]
            horizons_schedule = list(zip(s[:n_passes], offsets[:n_passes]))

        evidence: List[Tuple[str, float, int]] = []
        for pass_i in range(min(n_passes, len(horizons_schedule))):
            mix, offset = horizons_schedule[pass_i]
            t_query = t0 + int(offset)
            retrieved = self.retrieve(problem_text, t_query_ns=t_query, k=k, horizon_mix=mix)

            for it, sc in retrieved:
                evidence.append((it.text, sc, t_query))

        # Deduplicate by text, keep best score
        best: Dict[str, float] = {}
        for txt, sc, _ in evidence:
            best[txt] = max(best.get(txt, -1e9), sc)

        merged = sorted(best.items(), key=lambda x: x[1], reverse=True)[:k]

        # "Assemble" a reasoning prompt (text-only)
        trace = {
            "problem": problem_text,
            "evidence": [{"text": t, "score": float(sc)} for t, sc in merged],
            "temporal_note": (
                "Evidence assembled from multiple temporal horizons using text-embedding similarity "
                "and log-time soft gating across short+long term memory scales."
            ),
        }
        return trace


# -----------------------------
# Example usage (runnable)
# -----------------------------

def _demo():
    embedder = TextEmbedder(dim=96)
    bank = TemporalMemoryBank(embedder=embedder, capacity=10_000)

    # Seed memory with different "ages" (stored_at_ns).
    t_now = now_ns()
    ns = 1.0
    s = int(1e9)
    h = int(3600 * s)
    d = int(24 * h)
    y = int(365 * d)
    dec = int(10 * y)

    bank.add("A proof sketch: define objective, choose loss, optimize with gradient descent.", tags=["math", "reasoning"], stored_at_ns=t_now - 50 * ns)
    bank.add("Short-term: keep only the last few steps of a solution to reduce error accumulation.", tags=["memory", "short-term"], stored_at_ns=t_now - 2 * h)
    bank.add("Long-term: recurring themes should be consolidated into stable templates.", tags=["memory", "long-term"], stored_at_ns=t_now - 30 * d)
    bank.add("Decade memory: map old lessons to new contexts via semantic anchors.", tags=["memory", "long-term"], stored_at_ns=t_now - 3 * y)
    bank.add("Temporal reasoning: weigh evidence by similarity and by a log-time window gating.", tags=["temporal", "retrieval"], stored_at_ns=t_now - 12 * h)
    bank.add("If only text is available, embeddings become the surrogate for state.", tags=["text-only", "representation"], stored_at_ns=t_now - dec)

    query = "How can an agent reason using evidence stored from milliseconds to years when it only sees text?"
    result = bank.reason_across_time(query, n_passes=4, k=5)

    print("\n=== Temporal Reasoning Trace (Conceptual) ===")
    print("Problem:", result["problem"])
    for i, ev in enumerate(result["evidence"], 1):
        print(f"{i}. score={ev['score']:.4f} | {ev['text']}")
    print("\nNote:", result["temporal_note"])


if __name__ == "__main__":
    _demo()
