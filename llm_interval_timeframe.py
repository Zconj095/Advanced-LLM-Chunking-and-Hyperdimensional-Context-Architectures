# llm_interval_timeframe.py
"""
Concept: An LLM that references information across spoken intervals and time-frames
while the user is speaking.

Goal (game/AI design flavor):
- Maintain "episodic anchors" keyed by (speaker_time, utterance_interval).
- Retrieve and fuse snippets from nearby and distant time-frames.
- Update a streaming memory state as new audio/text tokens arrive.

This is a *research-style* prototype (no real speech model here).
Integrate with Whisper/VAD upstream and an LLM backend downstream.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

# =========================
# Core data structures
# =========================

@dataclass
class UtteranceChunk:
    """A chunk of user speech converted to text with timestamps."""
    start_ts: float
    end_ts: float
    interval_id: int               # e.g., VAD segment id
    text: str
    # Optional extracted features for retrieval
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MemoryItem:
    """A memory entry anchored in time."""
    id: str
    interval_id: int
    start_ts: float
    end_ts: float
    timeframe: str                 # e.g., "recent", "mid", "long"
    text: str
    embedding: Optional[List[float]] = None

    # Strength evolves while user keeps speaking
    salience: float = 1.0
    last_access_ts: float = 0.0
    access_count: int = 0


# =========================
# Lightweight "embedding"
# (replace with real embeddings)
# =========================

def pseudo_embedding(text: str, dim: int = 64) -> List[float]:
    """
    Fast deterministic embedding proxy.
    Replace with OpenAI/transformers embeddings in a real system.
    """
    v = [0.0] * dim
    for i, ch in enumerate(text):
        idx = (ord(ch) * (i + 1)) % dim
        v[idx] += 1.0
    # Normalize
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# =========================
# Timeframe / interval logic
# =========================

def timeframe_of(delta_seconds: float) -> str:
    """
    Partition memory by distance to current speaking time.
    Adjust thresholds for your domain/game design.
    """
    if delta_seconds <= 8.0:
        return "recent"
    if delta_seconds <= 25.0:
        return "mid"
    return "long"


def interval_weight(dt: float, interval_id: int, current_interval_id: int) -> float:
    """
    Weight for referencing across spoken intervals.
    dt: absolute time distance between current time and memory start.
    """
    interval_same = 1.5 if interval_id == current_interval_id else 1.0
    # Exponential decay by time distance
    return interval_same * math.exp(-dt / 12.0)


# =========================
# Memory system
# =========================

class TimeAwareMemory:
    def __init__(self):
        self.items: List[MemoryItem] = []

    def add_chunk(self, chunk: UtteranceChunk, now_ts: float, chunk_id: str):
        start, end = chunk.start_ts, chunk.end_ts
        delta = max(0.0, now_ts - start)
        tf = timeframe_of(delta)

        emb = pseudo_embedding(chunk.text) if chunk.text.strip() else None
        item = MemoryItem(
            id=chunk_id,
            interval_id=chunk.interval_id,
            start_ts=start,
            end_ts=end,
            timeframe=tf,
            text=chunk.text,
            embedding=emb,
            salience=1.0,
            last_access_ts=0.0,
            access_count=0,
        )
        self.items.append(item)

    def _score(
        self,
        query_text: str,
        now_ts: float,
        current_interval_id: int,
        target_timeframe: Optional[str] = None,
        top_k: int = 6,
    ) -> List[Tuple[MemoryItem, float]]:
        query_emb = pseudo_embedding(query_text)
        scored: List[Tuple[MemoryItem, float]] = []

        for it in self.items:
            # timeframe constraint (optional)
            if target_timeframe is not None and it.timeframe != target_timeframe:
                continue

            dt = max(0.0, now_ts - it.start_ts)
            w_time = interval_weight(dt, it.interval_id, current_interval_id)

            # relevance to query
            w_sem = 0.0
            if it.embedding is not None:
                sim = cosine(query_emb, it.embedding)
                # map similarity [-1,1] -> [0,1] softly
                w_sem = (sim + 1.0) * 0.5

            # salience boosts "things you've been circling"
            # while the user speaks (soft attention dynamics)
            recency_boost = math.exp(-dt / 35.0)
            salience_boost = 0.65 * it.salience + 0.35 * recency_boost

            # if interval differs, allow reference but with penalty already in interval_weight
            score = (0.45 * w_time) + (0.45 * w_sem) + (0.10 * salience_boost)

            scored.append((it, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]

    def retrieve(
        self,
        query_text: str,
        now_ts: float,
        current_interval_id: int,
        strategy: str = "adaptive",
    ) -> List[MemoryItem]:
        """
        strategy:
          - "recent": only recent timeframe
          - "mid": only mid
          - "long": only long
          - "adaptive": combine all with soft preference (done by not filtering)
        """
        target_tf = None
        if strategy == "recent":
            target_tf = "recent"
        elif strategy == "mid":
            target_tf = "mid"
        elif strategy == "long":
            target_tf = "long"

        top = self._score(query_text, now_ts, current_interval_id, target_timeframe=target_tf)

        # Update salience on access (streaming dynamics)
        for it, _ in top:
            it.last_access_ts = now_ts
            it.access_count += 1
            # gentle salience reinforcement
            it.salience = min(3.0, it.salience + 0.25)

        return [it for it, _ in top]


# =========================
# Streaming LLM "planner"
# =========================

class IntervalTimeframeLLM:
    """
    A conceptual streaming agent:
    - As user speaks: accumulate chunks (VAD intervals).
    - While generating: retrieve cross-interval memories keyed by timeframes.
    - Fuse into a prompt skeleton and call an LLM backend (stubbed here).
    """

    def __init__(self):
        self.memory = TimeAwareMemory()
        self.interval_counter = 0
        self.last_chunk_end: Optional[float] = None

    def observe_chunk(self, text: str, start_ts: float, end_ts: float) -> UtteranceChunk:
        # In a real pipeline, interval_id comes from VAD segmentation.
        # Here we simulate: increment when there is a gap.
        if self.last_chunk_end is None:
            self.interval_counter = 1
        else:
            gap = start_ts - self.last_chunk_end
            if gap > 0.8:  # threshold for "new spoken interval"
                self.interval_counter += 1

        self.last_chunk_end = end_ts
        chunk = UtteranceChunk(
            start_ts=start_ts,
            end_ts=end_ts,
            interval_id=self.interval_counter,
            text=text,
        )
        return chunk

    def _fuse_memories(self, items: List[MemoryItem], max_chars: int = 1100) -> str:
        # Create a compact "timeline" context.
        # Fictional tone intentionally removed; keep it engineering-like.
        parts = []
        used = 0
        for it in items:
            block = f"[{it.timeframe}|int={it.interval_id}|{it.start_ts:.1f}-{it.end_ts:.1f}] {it.text}"
            if used + len(block) > max_chars:
                break
            parts.append(block)
            used += len(block)
        return "\n".join(parts)

    def generate_streaming_response(
        self,
        user_query_text: str,
        now_ts: float,
        current_interval_id: int,
        backend: Optional[Any] = None,
    ) -> str:
        """
        backend:
          - If provided, must accept prompt -> response
          - Otherwise returns a structured mock response.
        """
        # Adaptive retrieval: recent + mid + long all considered.
        retrieved = self.memory.retrieve(
            query_text=user_query_text,
            now_ts=now_ts,
            current_interval_id=current_interval_id,
            strategy="adaptive",
        )
        mem_context = self._fuse_memories(retrieved)

        prompt = (
            "You are a time-aware streaming assistant.\n"
            "Reference information across spoken intervals and time-frames.\n\n"
            f"MEMORY_CONTEXT:\n{mem_context or '(none)'}\n\n"
            f"CURRENT_UTTERANCE:\n{user_query_text}\n\n"
            "TASK:\n"
            "- Use the current utterance to decide what to answer.\n"
            "- If relevant, cite/ground details in the MEMORY_CONTEXT.\n"
            "- If multiple time-frames conflict, prefer the most recent consistent thread.\n\n"
            "ANSWER:"
        )

        if backend is not None:
            return backend(prompt)

        # Mock response (so this file runs without an LLM)
        cited = "\n".join([f"- {it.timeframe} (int {it.interval_id}): {it.text}" for it in retrieved[:4]])
        return (
            "=== Mock Streaming Answer (no backend) ===\n"
            f"Query: {user_query_text}\n\n"
            "Retrieved anchors:\n"
            f"{cited or '- (none)'}\n\n"
            "Proposed answer: (stub) I'd integrate the most recent consistent detail from the anchors."
        )

    def stream_update_and_reply(
        self,
        chunks: List[Tuple[str, float, float]],
        backend: Optional[Any] = None,
    ) -> List[str]:
        """
        chunks: list of (text, start_ts, end_ts) arriving in time order.
        Returns assistant responses after each chunk.
        """
        outputs: List[str] = []
        for i, (text, start_ts, end_ts) in enumerate(chunks):
            now_ts = max(time.time(), end_ts)
            chunk = self.observe_chunk(text, start_ts, end_ts)
            chunk_id = f"c{i:04d}_int{chunk.interval_id}"

            # store memory
            self.memory.add_chunk(chunk, now_ts=now_ts, chunk_id=chunk_id)

            # "generate while speaking" (conceptual): use the cumulative utterance so far
            current_interval_id = chunk.interval_id
            user_query_text = text.strip()  # could also include rolling window
            reply = self.generate_streaming_response(
                user_query_text=user_query_text,
                now_ts=now_ts,
                current_interval_id=current_interval_id,
                backend=backend,
            )
            outputs.append(reply)
        return outputs


# =========================
# Example usage
# =========================

if __name__ == "__main__":
    agent = IntervalTimeframeLLM()

    # Simulated speech intervals (e.g., VAD segments).
    base = time.time()
    simulated = [
        ("I bought the sword last week and it broke on the third fight.", base + 0.0, base + 2.1),
        ("Then I traded it for a shield; the handle felt lighter.", base + 3.2, base + 6.0),
        ("By the way, the smith mentioned repairs use a ceramic sealant.", base + 9.5, base + 12.5),
    ]

    replies = agent.stream_update_and_reply(simulated, backend=None)
    for r in replies:
        print(r)
        print("\n" + "=" * 70 + "\n")
