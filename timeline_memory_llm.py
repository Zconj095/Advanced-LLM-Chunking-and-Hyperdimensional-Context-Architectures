# timeline_memory_llm.py
"""
Concept: Timeline Memory for an LLM
------------------------------------
An LLM that can "recall events" from multiple timelines of conversations/texts.

Core idea:
- Every message belongs to one or more "timelines" (causal / alternative histories).
- We store "events" extracted from texts.
- Retrieval is done by querying for an event concept, then scoring it using:
  (1) semantic similarity,
  (2) timeline coherence,
  (3) temporal alignment,
  (4) "counterfactual distance" from the current branch.

This file is intentionally self-contained and lightweight:
- Uses simple hashing-based embeddings (no external deps).
- Demonstrates the architecture and algorithms for timeline-aware recall.
"""

from __future__ import annotations

import math
import json
import time
import hashlib
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple, Iterable


# -----------------------------
# Utility: tiny deterministic "embedding"
# -----------------------------
def _stable_hash(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16)


def embed(text: str, dim: int = 128) -> List[float]:
    """
    Toy embedding: map tokens to a small fixed vector via hashing.
    This is not meant to be SOTA; it's a deterministic placeholder.
    Replace with a real embedder (e.g., sentence-transformers) in production.
    """
    v = [0.0] * dim
    # crude tokenization
    tokens = [t.strip().lower() for t in text.replace("\n", " ").split(" ") if t.strip()]
    if not tokens:
        return v

    for tok in tokens[:512]:
        h = _stable_hash(tok)
        idx = h % dim
        sign = 1.0 if (h >> 8) & 1 else -1.0
        v[idx] += sign * 1.0

    # normalize
    norm = math.sqrt(sum(x * x for x in v)) or 1.0
    return [x / norm for x in v]


def cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# -----------------------------
# Timeline / Branch Model
# -----------------------------
@dataclass(frozen=True)
class TimelineRef:
    timeline_id: str
    branch_id: str

    def key(self) -> str:
        return f"{self.timeline_id}:{self.branch_id}"


@dataclass
class Event:
    """
    An "event" is an extracted semantic unit from a message/text.
    """
    event_id: str
    timeline: TimelineRef
    t: float  # timestamp / order index
    text: str  # original text span or synthesized event text
    embedding: List[float]

    # Optional structured attributes (game/LLM-friendly)
    tags: List[str]
    # A "causal vector" that helps timeline coherence scoring.
    causal_signature: List[float]


# -----------------------------
# Extractor: event creation (toy)
# -----------------------------
def make_event_id(timeline: TimelineRef, t: float, text: str) -> str:
    payload = f"{timeline.key()}|{t}|{text}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def extract_events(message_text: str, timeline: TimelineRef, t: float) -> List[Event]:
    """
    Toy event extractor:
    - Splits into sentences-ish
    - Treats each chunk as a candidate event
    """
    chunks = [c.strip() for c in message_text.replace("\n", ". ").split(".") if c.strip()]
    if not chunks:
        chunks = [message_text.strip()]

    events: List[Event] = []
    for i, chunk in enumerate(chunks[:6]):  # cap
        ev_text = chunk
        emb = embed(ev_text)
        tags = [tok for tok in ev_text.lower().split() if tok.isalpha()][:8]
        # causal_signature: just reusing embedding as placeholder
        causal_sig = embed(f"cause:{ev_text}")
        ev_id = make_event_id(timeline, t + i * 0.001, ev_text)
        events.append(
            Event(
                event_id=ev_id,
                timeline=timeline,
                t=t + i * 0.001,
                text=ev_text,
                embedding=emb,
                tags=tags,
                causal_signature=causal_sig,
            )
        )
    return events


# -----------------------------
# Timeline memory store
# -----------------------------
class TimelineMemory:
    """
    Stores events and supports timeline-aware recall.

    Hyperparameters:
    - alpha: semantic similarity weight
    - beta: timeline coherence weight
    - gamma: temporal alignment weight
    - delta: counterfactual distance penalty
    """

    def __init__(
        self,
        dim: int = 128,
        alpha: float = 0.55,
        beta: float = 0.20,
        gamma: float = 0.20,
        delta: float = 0.05,
        time_decay: float = 0.07,
    ):
        self.dim = dim
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.delta = delta
        self.time_decay = time_decay
        self.events: Dict[str, Event] = {}  # event_id -> Event

        # adjacency / branch relations to define counterfactual distance
        # Example structure:
        # branch_graph["t0:b1"] = [("t0:b2", distance), ("t0:b3", distance)]
        self.branch_graph: Dict[str, List[Tuple[str, float]]] = {}

    def upsert_event(self, ev: Event) -> None:
        self.events[ev.event_id] = ev

    def add_branch_edge(self, a: TimelineRef, b: TimelineRef, distance: float) -> None:
        ak, bk = a.key(), b.key()
        self.branch_graph.setdefault(ak, []).append((bk, distance))
        self.branch_graph.setdefault(bk, []).append((ak, distance))

    def _counterfactual_distance(self, current: TimelineRef, candidate: TimelineRef) -> float:
        """
        Distance between branches in the branch_graph.
        If unknown, fallback to large distance when branch_id differs,
        and small distance when same branch.
        """
        if current.key() == candidate.key():
            return 0.0
        # BFS-ish limited Dijkstra
        start = current.key()
        goal = candidate.key()
        if start not in self.branch_graph or not self.branch_graph:
            return 3.0

        import heapq

        pq = [(0.0, start)]
        best = {start: 0.0}
        while pq:
            dist, node = heapq.heappop(pq)
            if node == goal:
                return dist
            if dist > best.get(node, float("inf")):
                continue
            for nxt, w in self.branch_graph.get(node, []):
                nd = dist + w
                if nd < best.get(nxt, float("inf")) and nd < 10.0:
                    best[nxt] = nd
                    heapq.heappush(pq, (nd, nxt))
        return 3.0  # fallback

    def add_message(
        self,
        message_text: str,
        timeline: TimelineRef,
        t: Optional[float] = None,
    ) -> List[Event]:
        """
        Ingest a message, extract events, store them.
        """
        t = t if t is not None else time.time()
        events = extract_events(message_text, timeline, t=t)
        for ev in events:
            self.upsert_event(ev)
        return events

    def recall(
        self,
        query: str,
        current_timeline: TimelineRef,
        current_time: float,
        k: int = 5,
        tag_bias: Optional[List[str]] = None,
    ) -> List[Dict]:
        """
        Timeline-aware retrieval.
        Returns ranked event dicts.
        """
        q_emb = embed(query, dim=self.dim)
        tag_bias = [tb.lower() for tb in (tag_bias or [])]

        scored: List[Tuple[float, Event]] = []

        for ev in self.events.values():
            # 1) semantic similarity
            sim = cosine(q_emb, ev.embedding)  # [-1,1]
            sim01 = (sim + 1.0) / 2.0         # [0,1]

            # 2) timeline coherence
            # coherence = overlap of timeline ids + causal signature similarity
            timeline_match = 1.0 if ev.timeline.timeline_id == current_timeline.timeline_id else 0.0
            causal_sim = (cosine(embed(query + "|cause"), ev.causal_signature) + 1.0) / 2.0
            coherence = 0.6 * timeline_match + 0.4 * causal_sim

            # 3) temporal alignment
            dt = abs(current_time - ev.t)
            # higher score when closer in time
            temporal = math.exp(-self.time_decay * dt)

            # 4) counterfactual distance penalty
            cdist = self._counterfactual_distance(current_timeline, ev.timeline)
            counterfactual = math.exp(-cdist)  # [0,1], lower when far

            # Optional tag bias to prefer events containing certain tags
            if tag_bias:
                tag_hit = 0.0
                ev_tag_set = set(t.lower() for t in ev.tags)
                for tb in tag_bias:
                    if tb in ev_tag_set:
                        tag_hit += 1.0
                tag_factor = 1.0 + 0.15 * min(3.0, tag_hit)
            else:
                tag_factor = 1.0

            score = tag_factor * (
                self.alpha * sim01 +
                self.beta * coherence +
                self.gamma * temporal +
                self.delta * counterfactual
            )
            scored.append((score, ev))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[:k]
        result = []
        for score, ev in top:
            result.append({
                "score": score,
                "event_id": ev.event_id,
                "timeline": ev.timeline.key(),
                "t": ev.t,
                "text": ev.text,
                "tags": ev.tags,
            })
        return result

    def export_json(self) -> str:
        payload = {
            "events": [asdict(ev) for ev in self.events.values()],
            "branch_graph": self.branch_graph,
            "params": {
                "dim": self.dim,
                "alpha": self.alpha,
                "beta": self.beta,
                "gamma": self.gamma,
                "delta": self.delta,
                "time_decay": self.time_decay,
            },
        }
        # embeddings are lists already; dataclasses asdict included them
        return json.dumps(payload)

    def load_json(self, s: str) -> None:
        payload = json.loads(s)
        self.dim = payload["params"]["dim"]
        self.alpha = payload["params"]["alpha"]
        self.beta = payload["params"]["beta"]
        self.gamma = payload["params"]["gamma"]
        self.delta = payload["params"]["delta"]
        self.time_decay = payload["params"]["time_decay"]
        self.branch_graph = payload.get("branch_graph", {})
        self.events = {}
        for ed in payload["events"]:
            ev = Event(
                event_id=ed["event_id"],
                timeline=TimelineRef(**ed["timeline"]),
                t=ed["t"],
                text=ed["text"],
                embedding=ed["embedding"],
                tags=ed["tags"],
                causal_signature=ed["causal_signature"],
            )
            self.events[ev.event_id] = ev


# -----------------------------
# Demo
# -----------------------------
if __name__ == "__main__":
    mem = TimelineMemory()

    t0 = TimelineRef("T0", "b1")
    t0_alt = TimelineRef("T0", "b2")
    t1 = TimelineRef("T1", "b1")

    # branch relations for counterfactual distance
    mem.add_branch_edge(t0, t0_alt, distance=1.2)
    mem.add_branch_edge(t0, t1, distance=2.8)
    mem.add_branch_edge(t0_alt, t1, distance=2.4)

    mem.add_message("We agreed to ship the feature on Friday. I remember the bug in the login flow.", t0, t=10.0)
    mem.add_message("Actually, we changed the schedule. The login bug was fixed earlier than expected.", t0_alt, t=11.0)
    mem.add_message("In another branch, the customer requested a rollback, so nothing shipped.", t1, t=12.0)

    query = "When was the login bug fixed and what happened to the schedule?"
    current_time = 12.5
    current_branch = t0_alt

    hits = mem.recall(query, current_branch, current_time, k=5, tag_bias=["login", "bug", "schedule"])
    print("=== Timeline Recall Hits ===")
    for h in hits:
        print(f"- {h['score']:.4f} | {h['timeline']} | t={h['t']:.2f} | {h['text']}")
