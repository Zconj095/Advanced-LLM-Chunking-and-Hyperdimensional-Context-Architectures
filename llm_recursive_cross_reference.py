# llm_recursive_cross_reference.py
# Concept: LLM cross-referencing across multiple text documents recursively/dynamically
# via "intermediate shifts of calculation" (context transitions).
#
# This is a framework file (no external LLM calls by default). It is designed so you can
# plug in your own embedder / reranker / generator model. It implements:
#   - Recursive cross-document linking
#   - Dynamic intermediate “shift” computation
#   - A hypergraph-style index of claims/entities/phrases
#   - Iterative refinement (multi-hop)
#
# If you want, tell me your target embedding model + LLM provider and I’ll wire it in.

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple
from collections import defaultdict
import numpy as np


# ----------------------------
# Text utilities
# ----------------------------

_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+")

def split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text.strip())
    if not text:
        return []
    return _SENT_SPLIT.split(text)


def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[^a-z0-9\s\-]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def simple_fingerprint(s: str, k: int = 3) -> str:
    """
    Cheap "claim-ish" fingerprint:
    - token trigrams from normalized text
    - hashed bucket string for approximate matching
    """
    t = normalize_text(s).split()
    if len(t) < k:
        return " ".join(t)
    grams = ["_".join(t[i:i+k]) for i in range(len(t) - k + 1)]
    return "|".join(grams[:20])


# ----------------------------
# Data structures
# ----------------------------

@dataclass
class Span:
    doc_id: str
    sent_id: int
    text: str
    norm: str = field(init=False)
    fp: str = field(init=False)

    def __post_init__(self):
        self.norm = normalize_text(self.text)
        self.fp = simple_fingerprint(self.text)


@dataclass
class Node:
    """
    Node corresponds to a "unit of meaning".
    We can treat:
      - a sentence-span as a node, OR
      - a extracted claim/entity as a node.
    This implementation starts from sentence spans.
    """
    key: str                    # unique key (doc_id:sent_id or claim key)
    span: Optional[Span] = None
    text: str = ""
    vector: Optional[np.ndarray] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Edge:
    """
    Hyperedge between nodes representing a relationship type,
    with a score that can be refined during recursive shifts.
    """
    src: str
    dst: str
    rel: str                    # e.g., "contradicts", "supports", "same_topic", "shares_terms"
    score: float               # base score
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ShiftState:
    """
    "Intermediate shifts of calculation":
    as we recurse, we change the scoring regime / weighting between:
      - semantic similarity
      - lexical overlap
      - structural/graph traversal bias
      - novelty/coverage
    """
    hop: int
    alpha_sem: float
    alpha_lex: float
    alpha_graph: float
    alpha_novelty: float
    temperature: float = 1.0

    def normalize(self) -> "ShiftState":
        s = self.alpha_sem + self.alpha_lex + self.alpha_graph + self.alpha_novelty
        if s <= 0:
            return self
        self.alpha_sem /= s
        self.alpha_lex /= s
        self.alpha_graph /= s
        self.alpha_novelty /= s
        return self


# ----------------------------
# Pluggable components
# ----------------------------

class Embedder:
    """
    Minimal interface. Replace with your favorite embeddings.
    """
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        raise NotImplementedError


class DummyEmbedder(Embedder):
    """
    A deterministic, lightweight embedder for demo/testing.
    Not meaningful semantically, but keeps the pipeline working.
    """
    def encode(self, texts: Sequence[str]) -> np.ndarray:
        vecs = []
        for t in texts:
            t = normalize_text(t)
            h = hash(t) % (10**8)
            rng = np.random.default_rng(h)
            v = rng.normal(size=(384,))
            v = v / (np.linalg.norm(v) + 1e-9)
            vecs.append(v.astype(np.float32))
        return np.vstack(vecs)


# ----------------------------
# Core: Recursive Cross-Reference Engine
# ----------------------------

class RecursiveCrossReferenceEngine:
    """
    Conceptual engine:
      - Build a cross-document index (nodes + initial edges).
      - Answer a query by recursively selecting evidence spans across documents.
      - Each recursion step uses an "intermediate shift state" to reweight signals.
      - The traversal forms multi-hop cross-references.
    """

    def __init__(
        self,
        embedder: Embedder,
        chunk_sentences: bool = True,
        max_sents_per_doc: int = 300,
        lex_overlap_fn: Optional[Callable[[str, str], float]] = None,
    ):
        self.embedder = embedder
        self.chunk_sentences = chunk_sentences
        self.max_sents_per_doc = max_sents_per_doc
        self.lex_overlap_fn = lex_overlap_fn or self._default_lex_overlap

        # Knowledge graph
        self.nodes: Dict[str, Node] = {}
        self.edges: Dict[Tuple[str, str, str], Edge] = {}

        # For fast retrieval
        self.doc_to_spankeys: Dict[str, List[str]] = defaultdict(list)

        # Sentence spans registry
        self.spans: Dict[str, Span] = {}

    @staticmethod
    def _default_lex_overlap(a: str, b: str) -> float:
        a_set = set(normalize_text(a).split())
        b_set = set(normalize_text(b).split())
        if not a_set or not b_set:
            return 0.0
        inter = len(a_set & b_set)
        union = len(a_set | b_set)
        return inter / (union + 1e-9)

    def ingest_documents(self, docs: Dict[str, str]) -> None:
        """
        docs: {doc_id: text}
        """
        # 1) Build spans (sentence nodes)
        all_nodes_texts: List[str] = []
        all_node_keys: List[str] = []

        for doc_id, text in docs.items():
            sents = split_sentences(text)
            sents = sents[: self.max_sents_per_doc]
            keys = []

            for sid, sent in enumerate(sents):
                span = Span(doc_id=doc_id, sent_id=sid, text=sent)
                key = f"{doc_id}:{sid}"
                self.spans[key] = span

                node = Node(key=key, span=span, text=sent)
                self.nodes[key] = node
                keys.append(key)

                all_nodes_texts.append(sent)
                all_node_keys.append(key)

            self.doc_to_spankeys[doc_id] = keys

        # 2) Embed nodes
        vectors = self.embedder.encode(all_nodes_texts)
        for key, vec in zip(all_node_keys, vectors):
            self.nodes[key].vector = vec

        # 3) Create initial edges using coarse retrieval heuristics
        self._build_initial_edges()

    def _build_initial_edges(self, top_k: int = 8, min_score: float = 0.10) -> None:
        """
        Build edges by:
          - semantic similarity (cosine)
          - lexical overlap
        We do it pairwise in a somewhat naive way (for clarity). For large corpora,
        switch to ANN indexing.
        """
        keys = list(self.nodes.keys())
        if not keys:
            return

        # Stack vectors for quick operations
        mat = np.vstack([self.nodes[k].vector for k in keys if self.nodes[k].vector is not None])
        key_to_index = {k: i for i, k in enumerate(keys)}

        # Cosine matrix via dot-products since vectors are normalized
        # Beware O(n^2); this is intended for conceptual use.
        n = len(keys)
        # If huge, you can disable edge building and do on-demand retrieval.
        if n > 2000:
            return

        sims = mat @ mat.T  # (n,n)
        for i in range(n):
            # candidates excluding self
            candidate_scores = sims[i].copy()
            candidate_scores[i] = -1.0
            idxs = np.argpartition(candidate_scores, -top_k)[-top_k:]
            idxs = idxs[np.argsort(-candidate_scores[idxs])]

            for j in idxs:
                if j == i:
                    continue
                sem = float(sims[i, j])
                src = keys[i]
                dst = keys[j]
                if sem < min_score:
                    continue

                src_text = self.nodes[src].text
                dst_text = self.nodes[dst].text
                lex = self.lex_overlap_fn(src_text, dst_text)

                # Relationship label heuristic:
                # - strong lex + sem => "shares_terms" / "same_topic"
                # - weak sem but lex => "shares_terms"
                rel = "same_topic" if sem > 0.35 and lex > 0.20 else "shares_terms"

                score = 0.65 * sem + 0.35 * lex
                self._add_edge(src, dst, rel, score, meta={"sem": sem, "lex": lex})

    def _add_edge(self, src: str, dst: str, rel: str, score: float, meta: Dict[str, Any] = None) -> None:
        meta = meta or {}
        k = (src, dst, rel)
        if k in self.edges:
            # keep best score
            self.edges[k].score = max(self.edges[k].score, score)
            self.edges[k].meta.update(meta)
        else:
            self.edges[k] = Edge(src=src, dst=dst, rel=rel, score=score, meta=meta)

    def _top_neighbors(self, node_key: str, rel_whitelist: Optional[List[str]] = None, k: int = 12) -> List[Edge]:
        nbrs = []
        for (src, dst, rel), edge in self.edges.items():
            if src != node_key:
                continue
            if rel_whitelist is not None and rel not in rel_whitelist:
                continue
            nbrs.append(edge)
        nbrs.sort(key=lambda e: e.score, reverse=True)
        return nbrs[:k]

    def _vector_sim(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(a @ b)

    def _rank_candidates(
        self,
        query: str,
        candidates: List[str],
        prev_selected: List[str],
        shift: ShiftState,
        query_vector: Optional[np.ndarray] = None,
    ) -> List[Tuple[str, float]]:
        """
        Dynamic intermediate shift scoring:
          Score = α_sem * semantic(query, cand)
                + α_lex * lexical(query, cand)
                + α_graph * (graph affinity to previous selections)
                + α_novelty * novelty penalty/bonus
        """
        qnorm = normalize_text(query)

        if query_vector is None:
            qv = self.embedder.encode([query])[0]
        else:
            qv = query_vector

        selected_set = set(prev_selected)
        out = []

        # Graph affinity: sum edge weights from any prev-selected to candidate
        for ck in candidates:
            node = self.nodes[ck]
            if node.vector is None:
                continue
            sem = self._vector_sim(qv, node.vector)

            lex = self.lex_overlap_fn(query, node.text)

            # Graph: prefer candidates linked from already chosen nodes
            graph = 0.0
            for pk in prev_selected:
                # consider multiple relation types
                # take best edge per relation
                for rel in ("same_topic", "shares_terms"):
                    ekey = (pk, ck, rel)
                    if ekey in self.edges:
                        graph = max(graph, self.edges[ekey].score)
            # Novelty: reward candidates not seen; optional soft bonus by fingerprint novelty
            novelty = 0.0
            if ck not in selected_set:
                novelty = 1.0

            # "Intermediate shifts of calculation":
            # temperature can be used to soften argmax by exponentiation.
            raw = (
                shift.alpha_sem * sem
                + shift.alpha_lex * lex
                + shift.alpha_graph * graph
                + shift.alpha_novelty * novelty
            )
            out.append((ck, raw))

        out.sort(key=lambda x: x[1], reverse=True)
        return out

    def cross_reference(
        self,
        query: str,
        seed_doc_ids: Optional[List[str]] = None,
        max_hops: int = 4,
        beam_width: int = 8,
        top_k_final: int = 10,
        shift_schedule: Optional[Callable[[int], ShiftState]] = None,
    ) -> Dict[str, Any]:
        """
        Perform recursive cross-document referencing.

        Returns:
          {
            "query": ...,
            "selected": [node_keys...],
            "trace": [ {hop, shift, candidates_sample, chosen} ... ],
            "neighbors": {node_key: [edge summaries...] }
          }
        """
        if not self.nodes:
            raise ValueError("No documents ingested. Call ingest_documents(docs) first.")

        if shift_schedule is None:
            shift_schedule = self._default_shift_schedule

        # Initial seeds:
        # - if seed_doc_ids provided, restrict candidates to those docs
        # - else allow all
        all_keys = list(self.nodes.keys())
        if seed_doc_ids:
            allowed = set()
            for d in seed_doc_ids:
                allowed |= set(self.doc_to_spankeys.get(d, []))
            all_keys = [k for k in all_keys if k in allowed]

        if not all_keys:
            all_keys = list(self.nodes.keys())

        # Initial candidate pool: top semantic to query
        qv = self.embedder.encode([query])[0]
        scored = []
        for k in all_keys:
            v = self.nodes[k].vector
            if v is None:
                continue
            scored.append((k, self._vector_sim(qv, v)))
        scored.sort(key=lambda x: x[1], reverse=True)
        pool = [k for k, _ in scored[: max(50, beam_width * 6)]]

        beam: List[List[str]] = [[]]  # list of beams, each beam is selected node keys
        trace = []

        for hop in range(max_hops):
            shift = shift_schedule(hop).normalize()
            new_beam: List[List[str]] = []

            for b in beam:
                prev = b[:]
                # dynamic intermediate shift:
                # expand candidates by neighbors of prev selections + some from pool
                candidates_set = set(pool[: max(60, beam_width * 8)])

                # hypergraph traversal bias
                if prev:
                    for pk in prev[-1:]:
                        for edge in self._top_neighbors(pk, k=beam_width * 2):
                            candidates_set.add(edge.dst)

                # remove already selected
                candidates = [c for c in candidates_set if c not in set(prev)]
                if not candidates:
                    continue

                ranked = self._rank_candidates(
                    query=query,
                    candidates=candidates[: max(200, len(candidates))],
                    prev_selected=prev,
                    shift=shift,
                    query_vector=qv,
                )

                chosen = [ck for ck, _ in ranked[:beam_width]]
                for ck in chosen:
                    new_beam.append(prev + [ck])

            # merge beams and keep top by final score heuristic
            # (we score each beam by last chosen’s ranking raw score)
            def beam_score(b: List[str]) -> float:
                if not b:
                    return -1e9
                last = b[-1]
                # score against query sem+lex with current hop shift, plus small novelty
                node = self.nodes[last]
                sem = self._vector_sim(qv, node.vector) if node.vector is not None else 0.0
                lex = self.lex_overlap_fn(query, node.text)
                novelty = 1.0 if len(set(b)) == len(b) else 0.5
                return sem + 0.6 * lex + 0.2 * novelty

            # Deduplicate beams by tuple
            uniq = {}
            for b in new_beam:
                uniq[tuple(b)] = b
            new_beam = list(uniq.values())

            new_beam.sort(key=beam_score, reverse=True)
            beam = new_beam[:beam_width]

            # Trace: take best beam
            best = beam[0] if beam else []
            trace.append({
                "hop": hop,
                "shift": {
                    "alpha_sem": shift.alpha_sem,
                    "alpha_lex": shift.alpha_lex,
                    "alpha_graph": shift.alpha_graph,
                    "alpha_novelty": shift.alpha_novelty,
                    "temperature": shift.temperature,
                },
                "chosen": best[-1] if best else None,
                "beam_size": len(beam),
            })

            if hop >= 1 and beam and len(set(beam[0])) < hop + 1:
                # early stop if beams don't add diversity
                pass

        # Final selection: flatten beams, rank by semantic+lex and coverage
        flat = []
        seen = set()
        for b in beam:
            for k in b:
                if k not in seen:
                    seen.add(k)
                    flat.append(k)

        ranked_final = []
        for k in flat:
            node = self.nodes[k]
            sem = self._vector_sim(qv, node.vector) if node.vector is not None else 0.0
            lex = self.lex_overlap_fn(query, node.text)
            ranked_final.append((k, 0.7 * sem + 0.3 * lex))
        ranked_final.sort(key=lambda x: x[1], reverse=True)

        selected = [k for k, _ in ranked_final[:top_k_final]]

        neighbors = {}
        for k in selected:
            edges = self._top_neighbors(k, k=6)
            neighbors[k] = [{"dst": e.dst, "rel": e.rel, "score": e.score} for e in edges]

        return {
            "query": query,
            "selected": selected,
            "selected_text": [self.nodes[k].text for k in selected],
            "trace": trace,
            "neighbors": neighbors,
        }

    @staticmethod
    def _default_shift_schedule(hop: int) -> ShiftState:
        """
        A gentle schedule:
          - hop 0: semantic-first
          - hop 1: add lexical
          - hop 2+: increase graph affinity
          - always include novelty to avoid collapse
        """
        # These are just tunable coefficients for the "intermediate shifts"
        if hop == 0:
            return ShiftState(hop=hop, alpha_sem=0.60, alpha_lex=0.25, alpha_graph=0.10, alpha_novelty=0.05, temperature=1.0)
        if hop == 1:
            return ShiftState(hop=hop, alpha_sem=0.50, alpha_lex=0.30, alpha_graph=0.15, alpha_novelty=0.05, temperature=1.0)
        if hop == 2:
            return ShiftState(hop=hop, alpha_sem=0.35, alpha_lex=0.20, alpha_graph=0.35, alpha_novelty=0.10, temperature=0.95)
        return ShiftState(hop=hop, alpha_sem=0.25, alpha_lex=0.15, alpha_graph=0.50, alpha_novelty=0.10, temperature=0.9)


# ----------------------------
# Example usage (safe/demo)
# ----------------------------

if __name__ == "__main__":
    docs = {
        "docA": "Quantum reasoning benefits from intermediate representations. Cross-document links can improve coherence. Claims should be verified across sources.",
        "docB": "In information retrieval, multi-hop evidence reduces ambiguity. Dynamic weighting during ranking helps. Recursive cross-referencing can connect related passages.",
        "docC": "Graph traversal over text nodes supports query answering. Semantic similarity and lexical overlap both matter. Novelty prevents redundant selection."
    }

    engine = RecursiveCrossReferenceEngine(embedder=DummyEmbedder())
    engine.ingest_documents(docs)

    result = engine.cross_reference(
        query="How does recursive cross-document evidence improve coherence and reduce ambiguity?",
        seed_doc_ids=None,
        max_hops=4,
        beam_width=6,
        top_k_final=6,
    )

    print("Query:", result["query"])
    print("\nSelected Evidence:")
    for i, (k, t) in enumerate(zip(result["selected"], result["selected_text"]), 1):
        print(f"{i}. {k} :: {t}")

    print("\nTrace:")
    for step in result["trace"]:
        print(step)
