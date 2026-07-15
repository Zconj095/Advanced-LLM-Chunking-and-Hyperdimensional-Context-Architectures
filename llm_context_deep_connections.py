"""
llm_context_deep_connections.py

A game-design / quantum-cognition inspired simulation of an LLM-like system
that "understands deep connections in context" by:
  1) Building a context graph from tokens/segments
  2) Extracting latent relation patterns
  3) Running a hyperdimensional / quantum-inspired routing process to
     amplify consistent connections across the whole context
  4) Producing a compact "connection explanation" vector and retrieval hints

This is NOT a real LLM. It's a research-to-game utility module that models
the *mechanism* of deep contextual relation discovery.

Dependencies: only Python stdlib.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Iterable, Optional
import math
import random
import hashlib


# -----------------------------
# Utilities
# -----------------------------

def stable_hash(text: str) -> int:
    """Deterministic hash -> 64-bit int."""
    h = hashlib.blake2b(text.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big", signed=False)


def softmax(xs: List[float], temperature: float = 1.0) -> List[float]:
    if not xs:
        return []
    t = max(1e-9, temperature)
    m = max(xs)
    exps = [math.exp((x - m) / t) for x in xs]
    s = sum(exps) + 1e-12
    return [e / s for e in exps]


def cosine(a: List[float], b: List[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for i in range(min(len(a), len(b))):
        dot += a[i] * b[i]
        na += a[i] * a[i]
        nb += b[i] * b[i]
    return dot / (math.sqrt(na * nb) + 1e-12)


def normalize(v: List[float]) -> List[float]:
    s = math.sqrt(sum(x * x for x in v)) + 1e-12
    return [x / s for x in v]


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


# -----------------------------
# Hyperdimensional "Quantum-like" primitives
# -----------------------------

class HDVectorSpace:
    """
    Hyperdimensional encoding:
      - Each symbol (token/segment) is mapped to a random bipolar vector.
      - Binding/unbinding: elementwise multiply / circular shift-like operations.
      - Superposition: sum then normalize.

    Quantum-ish flavor:
      - We interpret probabilities via interference-like amplitudes.
    """

    def __init__(self, dim: int = 768, seed: int = 1337):
        self.dim = dim
        self.rng = random.Random(seed)
        self._cache: Dict[str, List[float]] = {}

    def symbol(self, s: str) -> List[float]:
        if s in self._cache:
            return self._cache[s]
        # Deterministic random from stable hash to avoid run-to-run drift.
        seed = stable_hash(s) ^ 0x9E3779B97F4A7C15
        r = random.Random(seed)
        v = [1.0 if r.random() < 0.5 else -1.0 for _ in range(self.dim)]
        v = normalize(v)
        self._cache[s] = v
        return v

    def bind(self, a: List[float], b: List[float]) -> List[float]:
        # Binding: elementwise multiplication yields a "phase-like" product.
        return [a[i] * b[i] for i in range(self.dim)]

    def unbind(self, a: List[float], b: List[float]) -> List[float]:
        # For bipolar multiply, unbind is same as bind.
        return self.bind(a, b)

    def superpose(self, vectors: Iterable[List[float]]) -> List[float]:
        acc = [0.0] * self.dim
        n = 0
        for v in vectors:
            for i in range(self.dim):
                acc[i] += v[i]
            n += 1
        if n == 0:
            return [0.0] * self.dim
        return normalize(acc)


# -----------------------------
# Context graph & deep relation extraction
# -----------------------------

@dataclass
class Segment:
    idx: int
    text: str
    tokens: List[str]


def tokenize(text: str) -> List[str]:
    # Simple tokenizer: lower + split on whitespace, strip punctuation-ish.
    # Replace with a real tokenizer if desired.
    t = text.lower()
    out = []
    cur = []
    for ch in t:
        if ch.isalnum() or ch in ("_",):
            cur.append(ch)
        else:
            if cur:
                out.append("".join(cur))
                cur = []
    if cur:
        out.append("".join(cur))
    return out


def segment_text(text: str, seg_len: int = 12) -> List[Segment]:
    toks = tokenize(text)
    if not toks:
        return []
    segs = []
    for i in range(0, len(toks), seg_len):
        chunk = toks[i:i + seg_len]
        segs.append(Segment(idx=len(segs), text=" ".join(chunk), tokens=chunk))
    return segs


@dataclass
class Edge:
    a: int
    b: int
    weight: float
    relation_label: str


class ContextGraphBuilder:
    """
    Builds a graph of segment-to-segment relations.
    Deep connections are modeled as:
      - lexical overlap (surface)
      - semantic-ish overlap via shared "topics" (HD embeddings)
      - directed coherence (order)
    """

    def __init__(self, hd: HDVectorSpace):
        self.hd = hd

    def _topic_vec(self, seg: Segment) -> List[float]:
        # Topic is HD superposition of token symbols.
        token_vecs = [self.hd.symbol(tok) for tok in seg.tokens[:24]]
        return self.hd.superpose(token_vecs)

    def _relation_label(self, seg_a: Segment, seg_b: Segment) -> str:
        # Heuristic relation label based on shared keywords.
        set_a = set(seg_a.tokens)
        set_b = set(seg_b.tokens)
        shared = set_a.intersection(set_b)
        if not shared:
            # temporal-ish / narrative-ish guess
            if seg_a.idx < seg_b.idx:
                return "cohere_forward"
            return "cohere_backward"
        if len(shared) >= 3:
            return "shared_theme"
        return "echo_phrase"

    def build(self, segs: List[Segment]) -> Tuple[List[Segment], List[Edge]]:
        if len(segs) <= 1:
            return segs, []

        topic_vecs = [self._topic_vec(s) for s in segs]

        edges: List[Edge] = []
        for i in range(len(segs)):
            for j in range(i + 1, len(segs)):
                a = segs[i]
                b = segs[j]

                # Surface overlap
                set_a = set(a.tokens)
                set_b = set(b.tokens)
                shared = set_a.intersection(set_b)
                overlap = len(shared) / (len(set_a.union(set_b)) + 1e-12)

                # HD similarity
                sim = cosine(topic_vecs[i], topic_vecs[j])
                # Order coherence (stronger if closer)
                dist = (j - i)
                order = math.exp(-0.35 * dist)

                label = self._relation_label(a, b)
                w = (0.55 * (sim + 1) / 2.0) + (0.35 * overlap) + (0.10 * order)
                w = clamp(w, 0.0, 1.0)

                edges.append(Edge(a=i, b=j, weight=w, relation_label=label))
        return segs, edges


# -----------------------------
# Quantum-ish routing to amplify deep connections
# -----------------------------

@dataclass
class ConnectionResult:
    connection_vector: List[float]
    top_edges: List[Edge]
    explanation: List[str]


class DeepConnectionRouter:
    """
    Quantum-inspired routing:
      - Each edge acts like an "interaction amplitude" between segments.
      - We convert weights -> amplitudes, then aggregate into an HD connection vector.
      - Consistency across the context increases signal (interference-like amplification).

    Core idea:
      connection_vec = Σ_{edges} amp(edge) * bind(topic(a), topic(b))
    then measure similarity against candidate queries.
    """

    def __init__(self, hd: HDVectorSpace):
        self.hd = hd

    def _amp(self, w: float, temperature: float = 0.7) -> float:
        # Map [0,1] -> amplitude in [0,1] emphasizing strong edges.
        # amplitude ~ exp( logit(w)/T ) normalized later by softmax-like logic.
        w = clamp(w, 1e-6, 1 - 1e-6)
        logit = math.log(w / (1 - w))
        return math.tanh(logit / max(1e-9, temperature)) * 0.5 + 0.5

    def route(
        self,
        segs: List[Segment],
        edges: List[Edge],
        query_text: Optional[str] = None,
        top_k: int = 6,
        explain: bool = True,
    ) -> ConnectionResult:
        n = len(segs)
        if n == 0:
            return ConnectionResult(connection_vector=[0.0] * self.hd.dim, top_edges=[], explanation=[])

        # Precompute topic vectors
        topic_vecs = []
        for s in segs:
            token_vecs = [self.hd.symbol(tok) for tok in s.tokens[:24]]
            topic_vecs.append(self.hd.superpose(token_vecs))

        # Choose top edges to "collapse" attention.
        sorted_edges = sorted(edges, key=lambda e: e.weight, reverse=True)
        top_edges = sorted_edges[: min(top_k, len(sorted_edges))]

        # Create a set of amplitudes for interference-like superposition.
        amps = [self._amp(e.weight) for e in top_edges]
        # Normalize to keep magnitude stable.
        amps = softmax(amps, temperature=0.85)

        # Build connection vector by binding topics of edge endpoints.
        bound_terms: List[List[float]] = []
        for (e, a) in zip(top_edges, amps):
            term = self.hd.bind(topic_vecs[e.a], topic_vecs[e.b])
            term = [a * x for x in term]
            bound_terms.append(term)

        connection_vector = self.hd.superpose(bound_terms)

        explanation: List[str] = []
        if explain:
            # Make a compact explanation grounded in edge labels and local segment phrases.
            for e in top_edges:
                sa = " ".join(segs[e.a].tokens[:8])
                sb = " ".join(segs[e.b].tokens[:8])
                explanation.append(
                    f"[{e.relation_label}] w={e.weight:.3f}: ({e.a}) '{sa}' ↔ ({e.b}) '{sb}'"
                )

            if query_text:
                q_toks = tokenize(query_text)
                q_tokens = q_toks[:24] if q_toks else ["<empty>"]
                q_vec = self.hd.superpose([self.hd.symbol(t) for t in q_tokens])
                score = cosine(connection_vector, q_vec)
                explanation.append(f"query_match_score≈{score:.3f} (HD cosine with connection vector)")

        return ConnectionResult(
            connection_vector=connection_vector,
            top_edges=top_edges,
            explanation=explanation,
        )


# -----------------------------
# Orchestrator: "LLM-like deep connection understanding"
# -----------------------------

class DeepConnectionLLMLike:
    """
    A pipeline that approximates:
      "Given context, infer deep connections and produce a structured understanding."

    Methods:
      - analyze(context, query=None)
      - return deep connections, top graph edges, and a connection vector
    """

    def __init__(self, hd_dim: int = 768, seed: int = 1337):
        self.hd = HDVectorSpace(dim=hd_dim, seed=seed)
        self.graph_builder = ContextGraphBuilder(self.hd)
        self.router = DeepConnectionRouter(self.hd)

    def analyze(
        self,
        context: str,
        query: Optional[str] = None,
        seg_len: int = 12,
        top_k: int = 6,
    ) -> ConnectionResult:
        segs = segment_text(context, seg_len=seg_len)
        segs, edges = self.graph_builder.build(segs)
        return self.router.route(segs, edges, query_text=query, top_k=top_k, explain=True)


# -----------------------------
# Demo / CLI
# -----------------------------

def main():
    engine = DeepConnectionLLMLike(hd_dim=768, seed=2026)

    context = (
        "A system learns by mapping meanings to symbols. "
        "When the same theme repeats, the model connects distant statements. "
        "In context, earlier definitions change the interpretation of later phrases. "
        "The most important links are consistent across the full passage."
    )

    query = "How does context affect interpretation of later phrases?"

    result = engine.analyze(context, query=query, seg_len=12, top_k=7)

    print("Top deep connections (quantum-ish routed edges):")
    for line in result.explanation:
        print(" -", line)


if __name__ == "__main__":
    main()
