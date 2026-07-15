# llm_unitize_harmonize.py
"""
Concept: LLM Unitizing + Harmonizing Information Across Multiple Contexts
within Multiple Documents Simultaneously.

Goal (game/quantum-style, but implemented pragmatically):
- "Unitize": segment and represent each document/context into compact, comparable
  units (facts/claims/frames).
- "Harmonize": find compatibility/incompatibility across units from different documents
  and contexts; build a coherent shared representation.
- "Simultaneous": compute across all docs at once (batch + pairwise constraints),
  then iteratively refine a unified latent "schema".

This file provides a reference implementation scaffold using:
- deterministic embeddings (hash-based placeholder)
- unitization via heuristic chunking
- harmonization via graph constraints + contradiction scoring
- optional LLM hook points (leave as stubs; plug your provider)

No magical dependencies; just Python stdlib + optional numpy.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple


# -----------------------------
# Utilities
# -----------------------------

def normalize_text(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s

def stable_hash(text: str) -> int:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(h[:16], 16)

def cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) + 1e-12
    nb = math.sqrt(sum(y * y for y in b)) + 1e-12
    return dot / (na * nb)

def softmax(xs: List[float], temp: float = 1.0) -> List[float]:
    t = temp if temp != 0 else 1e-6
    exps = [math.exp(x / t) for x in xs]
    Z = sum(exps) + 1e-12
    return [e / Z for e in exps]

def jaccard(a: str, b: str) -> float:
    sa = set(re.findall(r"\w+", a.lower()))
    sb = set(re.findall(r"\w+", b.lower()))
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / (len(sa | sb) + 1e-12)


# -----------------------------
# Embedding placeholder (unit-friendly)
# -----------------------------

def embed_stub(text: str, dim: int = 64, salt: str = "") -> List[float]:
    """
    A deterministic "embedding" so this module runs without external services.
    Replace with real embeddings for production.
    """
    seed = stable_hash(salt + "|" + text)
    # Create dim pseudo-random directions but deterministic.
    vec = []
    for i in range(dim):
        # Linear congruential-ish to get stable distribution
        x = (seed + i * 2654435761) & 0xFFFFFFFFFFFFFFFF
        # map to [-1,1]
        vec.append(((x % 10000) / 5000.0) - 1.0)
    # normalize
    norm = math.sqrt(sum(v * v for v in vec)) + 1e-12
    return [v / norm for v in vec]


# -----------------------------
# Core data structures
# -----------------------------

@dataclass
class Unit:
    """
    A "unit" is a compact representation of a claim/frame extracted from text.
    In a real system, these would be LLM-extracted (e.g., subject-predicate-object,
    or structured frames). Here we use heuristic chunk sentences.

    Quantum-cognition metaphor:
    - Each Unit carries a latent vector v_u and an "amplitude" a_u (confidence).
    """
    doc_id: str
    context_id: str
    text: str
    unit_id: str
    embedding: List[float]
    amplitude: float = 1.0  # confidence / prior weight
    tags: List[str] = field(default_factory=list)

@dataclass
class HarmEdge:
    """
    Constraint between two units from different contexts/documents.
    - compat: how consistent the units are
    - contr: how contradictory they are
    - strength: total influence weight
    """
    u_i: int
    u_j: int
    compat: float
    contr: float
    strength: float

@dataclass
class HarmonizationResult:
    """
    Outputs:
    - unified latent "schema" over all unit sets
    - per-unit assignments to schema nodes
    """
    schema_nodes: List[str]
    node_weights: List[float]
    unit_to_node: Dict[int, int]
    harmony_score: float
    contradiction_score: float
    debug: Dict[str, Any] = field(default_factory=dict)


# -----------------------------
# Unitizing: chunk -> units
# -----------------------------

def heuristic_unitize(
    documents: List[Tuple[str, str, str]],
    # each item: (doc_id, context_id, text)
    max_units_per_doc: int = 24
) -> List[Unit]:
    """
    Heuristic sentence-based unitization.
    Replace with LLM extraction for higher fidelity.
    """
    units: List[Unit] = []
    for doc_id, context_id, text in documents:
        cleaned = normalize_text(text)
        # Split into sentence-like segments
        parts = re.split(r"(?<=[.!?])\s+", cleaned)
        parts = [p.strip() for p in parts if p.strip()]
        # Fallback: if too few, split by clauses
        if len(parts) < 3:
            parts = re.split(r";|,|—|-", cleaned)
            parts = [p.strip() for p in parts if p.strip()]
        # Cap units
        parts = parts[:max_units_per_doc]

        for idx, p in enumerate(parts):
            # "Tags" are minimal: key nouns proxy via tokens
            tokens = re.findall(r"[A-Za-z]{3,}", p.lower())
            # Select a few stable tags
            tags = sorted(set(tokens))[:6]

            unit_text = p
            unit_id = f"{doc_id}:{context_id}:{idx}"
            emb = embed_stub(unit_text, salt=f"{doc_id}|{context_id}|unit")
            # Prior amplitude: longer units slightly lower due to noise; simple prior
            amp = 1.0 / (1.0 + 0.02 * max(len(unit_text), 1))
            units.append(Unit(
                doc_id=doc_id,
                context_id=context_id,
                text=unit_text,
                unit_id=unit_id,
                embedding=emb,
                amplitude=amp,
                tags=tags
            ))
    return units


# -----------------------------
# Harmonizing: constraints + graph influence
# -----------------------------

def compute_harm_edges(
    units: List[Unit],
    compat_threshold: float = 0.12,
    contr_threshold: float = 0.35
) -> List[HarmEdge]:
    """
    Build pairwise constraints across all units simultaneously.
    compat: embeddings + lexical overlap
    contr: crude contradiction detector based on negation & antonym-ish heuristics
    """
    edges: List[HarmEdge] = []
    n = len(units)

    for i, j in itertools.combinations(range(n), 2):
        u_i = units[i]
        u_j = units[j]

        # Similarity signals
        emb_sim = cosine(u_i.embedding, u_j.embedding)  # [-1,1] approx
        tok_sim = jaccard(u_i.text, u_j.text)

        # Normalize to [0,1]
        compat = 0.5 * (emb_sim + 1.0) * 0.6 + 0.4 * tok_sim

        # Contradiction heuristic:
        # - presence of negation patterns
        neg_i = bool(re.search(r"\b(not|no|never|none|without|cannot|can't)\b", u_i.text.lower()))
        neg_j = bool(re.search(r"\b(not|no|never|none|without|cannot|can't)\b", u_j.text.lower()))

        # - opposite polarity guess: if both contain negation, maybe compatible; if one has negation,
        #   treat as higher contradiction when topics overlap.
        topic_overlap = tok_sim

        if neg_i != neg_j and topic_overlap > 0.05:
            contr = 0.55 * topic_overlap + 0.25 * (abs(emb_sim))
        else:
            # also consider "but"/"however" structure as potential contradiction
            if re.search(r"\b(but|however|though|yet)\b", u_i.text.lower()) or re.search(r"\b(but|however|though|yet)\b", u_j.text.lower()):
                contr = 0.20 * topic_overlap
            else:
                contr = 0.05 * topic_overlap

        # Strength: amplitude-weighted influence, and penalize contradiction
        # (we keep both values; conflict is resolved in schema assignment)
        strength = (u_i.amplitude + u_j.amplitude) * (0.6 + 0.4 * compat) * (1.0 - 0.3 * contr)

        if compat >= compat_threshold or contr >= contr_threshold:
            edges.append(HarmEdge(
                u_i=i, u_j=j,
                compat=max(0.0, min(1.0, compat)),
                contr=max(0.0, min(1.0, contr)),
                strength=max(0.0, strength)
            ))

    return edges

def build_schema_nodes(units: List[Unit], k: int = 8) -> List[str]:
    """
    Create k "schema nodes" as topic prototypes.
    Here: pick top-k by tag frequency proxy, fallback to unique tag tokens.
    Replace with clustering over embeddings in production.
    """
    tag_counts: Dict[str, int] = {}
    for u in units:
        for t in u.tags:
            tag_counts[t] = tag_counts.get(t, 0) + 1
    candidates = sorted(tag_counts.items(), key=lambda x: (-x[1], x[0]))
    nodes = [c[0] for c in candidates[:k]]
    if not nodes:
        nodes = [f"schema_{i}" for i in range(k)]
    return nodes

def assign_units_to_nodes(
    units: List[Unit],
    schema_nodes: List[str],
    edges: List[HarmEdge],
    steps: int = 5
) -> Tuple[Dict[int, int], List[float]]:
    """
    Iteratively assign each unit to a schema node.
    - Base preference: lexical embedding similarity to node (stub)
    - Constraint propagation: encourage assignments consistent with compat edges
      and discourage contradictions.

    This is the "simultaneous harmonization" loop: global edges drive local assignments.
    """
    n = len(units)
    m = len(schema_nodes)
    # Initialize: assign by similarity to node token
    # node embedding is stub of node token
    node_emb = [embed_stub(node, salt="node") for node in schema_nodes]

    # Soft initial beliefs
    beliefs = [[0.0 for _ in range(m)] for __ in range(n)]
    for i, u in enumerate(units):
        sims = [max(0.0, cosine(u.embedding, node_emb[j]) * 0.5 + 0.5) for j in range(m)]
        # amplify with amplitude and light entropy smoothing
        sims = [s * (0.7 + 0.3 * u.amplitude) for s in sims]
        probs = softmax(sims, temp=0.7)
        for j in range(m):
            beliefs[i][j] = probs[j]

    # Pre-index edges for propagation
    compat_sum = [[0.0 for _ in range(m)] for _ in range(n)]  # not used directly; keep structure flexible
    # We'll propagate using current assignments only (discrete) but update via expected edge payoff.
    # Convert beliefs to assignment
    assign = {i: int(max(range(m), key=lambda j: beliefs[i][j])) for i in range(n)}

    # Make adjacency lists for faster constraint computation
    edge_list = edges
    adj: Dict[int, List[HarmEdge]] = {i: [] for i in range(n)}
    for e in edge_list:
        adj[e.u_i].append(e)
        adj[e.u_j].append(e)

    for _ in range(steps):
        # Update assignments by scoring each node option
        for i, u in enumerate(units):
            scores = [0.0 for _ in range(m)]
            # Base node preference from belief
            for j in range(m):
                scores[j] += beliefs[i][j] * 0.8

            # Add edge-consistency reward/punishment based on current other assignments
            for e in adj[i]:
                j_edge = e.u_j if e.u_i == i else e.u_i
                node_other = assign[j_edge]

                # If assign(i) == node_other, add compat; if contradiction, subtract.
                # If nodes differ, contradictions hurt less, compat hurts less.
                # This is a tunable "quantum potential" style resolution.
                for k_node in range(m):
                    same = 1.0 if k_node == node_other else 0.0
                    # expected payoff
                    payoff = same * (e.compat * 1.2) - same * (e.contr * 1.4) + (1.0 - same) * (e.contr * 0.35)
                    scores[k_node] += payoff * e.strength

            # Soft update -> beliefs and new assign
            probs = softmax(scores, temp=0.6)
            for j in range(m):
                beliefs[i][j] = 0.85 * beliefs[i][j] + 0.15 * probs[j]
            assign[i] = int(max(range(m), key=lambda j: beliefs[i][j]))

    # Compute node weights
    node_weights = [0.0 for _ in range(m)]
    for i, node_i in assign.items():
        node_weights[node_i] += units[i].amplitude
    # Normalize
    s = sum(node_weights) + 1e-12
    node_weights = [w / s for w in node_weights]
    return assign, node_weights

def harmonize(
    documents: List[Tuple[str, str, str]],
    schema_k: int = 8,
    max_units_per_doc: int = 24,
    compat_threshold: float = 0.12,
    contr_threshold: float = 0.35,
    steps: int = 5
) -> HarmonizationResult:
    """
    Orchestrates:
    1) Unitizing across multiple docs/contexts
    2) Building global constraints (compat/contr edges)
    3) Harmonizing into shared schema nodes (simultaneous refinement)
    """
    units = heuristic_unitize(documents, max_units_per_doc=max_units_per_doc)
    edges = compute_harm_edges(units, compat_threshold=compat_threshold, contr_threshold=contr_threshold)
    schema_nodes = build_schema_nodes(units, k=schema_k)

    unit_to_node, node_weights = assign_units_to_nodes(
        units=units,
        schema_nodes=schema_nodes,
        edges=edges,
        steps=steps
    )

    # Score
    harmony = 0.0
    contradiction = 0.0
    for e in edges:
        node_i = unit_to_node[e.u_i]
        node_j = unit_to_node[e.u_j]
        same = 1.0 if node_i == node_j else 0.0
        harmony += same * e.compat * e.strength
        contradiction += same * e.contr * e.strength

    total = harmony + (1e-12)
    harmony_score = harmony / total
    contradiction_score = contradiction / (total + 1e-12)

    return HarmonizationResult(
        schema_nodes=schema_nodes,
        node_weights=node_weights,
        unit_to_node=unit_to_node,
        harmony_score=harmony_score,
        contradiction_score=contradiction_score,
        debug={
            "num_units": len(units),
            "num_edges": len(edges),
            "units": [{
                "unit_id": u.unit_id,
                "doc_id": u.doc_id,
                "context_id": u.context_id,
                "text": u.text,
                "amplitude": u.amplitude,
                "tags": u.tags
            } for u in units],
            "edges_sample": [{
                "u_i": e.u_i,
                "u_j": e.u_j,
                "compat": e.compat,
                "contr": e.contr,
                "strength": e.strength
            } for e in edges[:30]]
        }
    )


# -----------------------------
# Optional LLM hooks (stub)
# -----------------------------

class LLMExtractor:
    """
    Plug-in point:
    Replace heuristic_unitize with structured extraction from your LLM.
    """
    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model

    def extract_units(self, doc_id: str, context_id: str, text: str) -> List[Dict[str, Any]]:
        # STUB: should return list of dicts: {"text":..., "tags":[...], "confidence":...}
        raise NotImplementedError("LLMExtractor is a stub. Plug into your provider.")


# -----------------------------
# Demo
# -----------------------------

if __name__ == "__main__":
    docs = [
        ("docA", "policy", "We allow data sharing with partners. We do not share private keys. "
                           "However, data may be anonymized and used for analytics."),
        ("docB", "engineering", "Private keys are never transmitted. We may share anonymized datasets "
                                "for monitoring and performance. No secrets are included."),
        ("docC", "legal", "Partners receive only anonymized information. We cannot disclose restricted "
                           "credentials. Yet, analytics derived from logs are permitted.")
    ]

    result = harmonize(docs, schema_k=6, max_units_per_doc=12, steps=6)
    print("Schema nodes:", result.schema_nodes)
    print("Node weights:", [round(w, 4) for w in result.node_weights])
    print("Harmony score:", round(result.harmony_score, 4))
    print("Contradiction score:", round(result.contradiction_score, 4))
    print("\nUnit assignments (unit_id -> node):")
    # show subset for readability
    for i in sorted(result.unit_to_node.keys()):
        print(result.debug["units"][i]["unit_id"], "->", result.schema_nodes[result.unit_to_node[i]])
