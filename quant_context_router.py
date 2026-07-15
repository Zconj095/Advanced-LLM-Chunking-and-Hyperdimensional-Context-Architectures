"""
quant_context_router.py

Concept: A multi-document, multi-context LLM correlation engine that:
- accesses many documents at the same time
- references multiple sections within each document
- correlates/interprets AND/OR combinations of evidence
- reasons over sets of heterogeneous context-shapes (different lengths/types/sizes)
- supports "intermediary cross-dimensionality" + cross-referentiation across contexts
- performs multi-context simultaneous processing (parallel graph + tensor projections)

This is a *game-design / quantum-inspired* architecture scaffold.
It is runnable without external frameworks (pure Python + numpy optional).
Replace the stubbed "embed/attend" steps with your real LLM or embedding model.
"""

from __future__ import annotations

import math
import json
import hashlib
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple, Iterable

try:
    import numpy as np
except ImportError:
    np = None


# ----------------------------
# Utilities
# ----------------------------

def stable_hash(text: str) -> int:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(h[:16], 16)

def cosine_similarity(a: List[float], b: List[float]) -> float:
    if np is None:
        # fallback
        dot = sum(x*y for x, y in zip(a, b))
        na = math.sqrt(sum(x*x for x in a)) + 1e-12
        nb = math.sqrt(sum(x*x for x in b)) + 1e-12
        return dot / (na * nb)
    a_np = np.array(a, dtype=np.float32)
    b_np = np.array(b, dtype=np.float32)
    return float((a_np @ b_np) / ((np.linalg.norm(a_np) * np.linalg.norm(b_np)) + 1e-12))


# ----------------------------
# Core data models
# ----------------------------

@dataclass
class DocumentSection:
    doc_id: str
    section_id: str              # e.g., "doc2:sec17"
    content: str
    meta: Dict[str, Any]
    # "shape" can encode size/type; e.g., token count bin, modality tag, etc.
    shape_signature: Tuple[str, int]  # (shape_type, size_bin)


@dataclass
class EvidenceClause:
    # Evidence from a section that can participate in AND/OR reasoning
    section_ref: str             # e.g., "doc2:sec17"
    span: Tuple[int, int]       # (start_char, end_char)
    text_snippet: str
    clause_type: str            # "fact", "quote", "constraint", "rule", ...
    weight: float = 1.0


@dataclass
class ContextSpec:
    # A "context" is a structured query/evidence request
    context_id: str
    mode: str                    # "AND", "OR", "ANY", or "MIXED"
    query: str
    # lists can be different shapes/sizes; we treat them as heterogeneous
    expected_types: List[str]
    evidence: List[EvidenceClause]


@dataclass
class CrossDimensionalState:
    # Cross-dimensional embedding/state of a context
    context_id: str
    # intermediate latent tensors (conceptually)
    latent: Any
    # per-evidence attention scores
    evidence_scores: Dict[str, float]
    # per-section retrieval scores (soft)
    section_scores: Dict[str, float]
    # cross-reference links learned/constructed between contexts
    cross_links: Dict[str, float]


@dataclass
class ReasoningResult:
    output: Dict[str, Any]
    final_score: float
    provenance: Dict[str, Any]


# ----------------------------
# Embedding/attention stubs
# ----------------------------

def simple_embed(text: str, dim: int = 64) -> List[float]:
    """
    Deterministic "toy embedding" to keep this file runnable without models.
    Replace with real embeddings from your LLM/encoder.
    """
    # Create a pseudo-random vector from hash
    seed = stable_hash(text) & 0xFFFFFFFF
    rng = (np.random.default_rng(seed) if np is not None else None)

    if np is None:
        # fallback: bag-of-hashed features
        v = [0.0] * dim
        for i, ch in enumerate(text):
            idx = (stable_hash(ch + str(i)) % dim)
            v[idx] += 1.0
        # normalize
        norm = math.sqrt(sum(x*x for x in v)) + 1e-12
        return [x / norm for x in v]

    vec = rng.normal(0, 1, size=(dim,)).astype(np.float32)
    # add slight structure from text length
    vec *= (1.0 + (len(text) % 31) / 31.0)
    # normalize
    vec /= (np.linalg.norm(vec) + 1e-12)
    return vec.tolist()

def attend(query_vec: List[float], key_vecs: List[List[float]]) -> List[float]:
    """
    Soft attention weights = softmax(similarity).
    """
    sims = [cosine_similarity(query_vec, kv) for kv in key_vecs]
    # softmax
    m = max(sims) if sims else 0.0
    exps = [math.exp(s - m) for s in sims]
    ssum = sum(exps) + 1e-12
    return [e / ssum for e in exps]


# ----------------------------
# Quantum-ish cross-dimensional correlation core
# ----------------------------

class QuantumCrossDimensionalContextRouter:
    """
    Multi-document, multi-context correlator.

    Conceptual mechanics:
    1) Retrieve many sections concurrently.
    2) Project each section into "shape-conditioned" latent subspaces.
    3) Build evidence clauses as weighted "quasi-states".
    4) Compute cross-dimensional intermediary state via tensor-like contraction
       (implemented here as weighted fusion + pairwise cross-links).
    5) Apply logic aggregation:
        - AND: product-like "agreement"
        - OR/ANY: probabilistic "union"
        - MIXED: differentiable soft logic blend
    """

    def __init__(self, latent_dim: int = 64, shape_vocab: int = 16, temperature: float = 0.7):
        self.latent_dim = latent_dim
        self.shape_vocab = shape_vocab
        self.temperature = temperature

    # --- Shape-conditioned projection (toy) ---

    def shape_to_basis(self, shape_signature: Tuple[str, int]) -> List[float]:
        shape_type, size_bin = shape_signature
        # One-hot-ish basis vector from hashes
        idx = (stable_hash(shape_type) + size_bin) % self.shape_vocab
        basis = [0.0] * self.latent_dim
        # spread idx into embedding dim
        basis[idx % self.latent_dim] = 1.0
        return basis

    def project(self, text: str, shape_signature: Tuple[str, int]) -> List[float]:
        """
        Project text embedding into a shape-conditioned latent subspace:
          z = normalize( embed(text) ⊙ basis(shape) + small phase term )
        """
        e = simple_embed(text, dim=self.latent_dim)
        b = self.shape_to_basis(shape_signature)

        if np is not None:
            z = np.array(e, dtype=np.float32) * np.array(b, dtype=np.float32)
            # add a "phase" term (toy) from hash
            phase = (stable_hash(text + str(shape_signature)) % 997) / 997.0
            z = z + (phase * 0.05)
            z = z / (np.linalg.norm(z) + 1e-12)
            return z.tolist()

        # fallback no numpy
        z = [e[i] * b[i] for i in range(self.latent_dim)]
        phase = (stable_hash(text + str(shape_signature)) % 997) / 997.0
        z = [z[i] + (phase * 0.05) for i in range(self.latent_dim)]
        norm = math.sqrt(sum(x*x for x in z)) + 1e-12
        return [x / norm for x in z]

    # --- Retrieval over many documents/sections simultaneously (toy) ---

    def retrieve_section_scores(
        self,
        query: str,
        sections: List[DocumentSection],
        expected_types: List[str],
    ) -> Dict[str, float]:
        """
        Score each section by similarity(query, section_text) and metadata prior.
        """
        qv = simple_embed(query, dim=self.latent_dim)
        key_vecs = [self.project(s.content, s.shape_signature) for s in sections]
        attn = attend(qv, key_vecs)

        scores: Dict[str, float] = {}
        for s, w in zip(sections, attn):
            # Prior boosts by clause types expected (very toy)
            # If section meta indicates type tags, boost.
            tags = set(s.meta.get("tags", []))
            boost = 1.0
            if expected_types:
                if any(t in tags for t in expected_types):
                    boost = 1.15
            scores[s.section_id] = float(w * boost)

        return scores

    # --- Evidence aggregation logic (AND/OR/ANY) ---

    def soft_and(self, xs: List[float]) -> float:
        # product-like agreement; clamp to avoid 0
        p = 1.0
        for x in xs:
            p *= max(1e-9, x)
        return float(p)

    def soft_or(self, xs: List[float]) -> float:
        # probabilistic union: 1 - Π(1-x)
        prod = 1.0
        for x in xs:
            prod *= (1.0 - max(0.0, min(1.0, x)))
        return float(1.0 - prod)

    def soft_any(self, xs: List[float]) -> float:
        # max-like via log-sum-exp
        if not xs:
            return 0.0
        tau = self.temperature
        scaled = [x / (tau + 1e-12) for x in xs]
        m = max(scaled)
        return float((tau) * (m + math.log(sum(math.exp(s - m) for s in scaled) + 1e-12) / 1.0))

    def aggregate_logic(self, mode: str, evidence_strengths: List[float]) -> float:
        """
        mode:
          - "AND"
          - "OR"
          - "ANY" (soft max)
          - "MIXED": blend AND and OR with learned-ish weight from distribution
        """
        xs = [max(0.0, min(1.0, float(x))) for x in evidence_strengths]
        if mode == "AND":
            return self.soft_and(xs)
        if mode == "OR":
            return self.soft_or(xs)
        if mode == "ANY":
            # normalize xs then softmax-ish; keep simple
            # map xs in [0,1], output in [0,1] using max-ish
            m = max(xs) if xs else 0.0
            return float(m)
        if mode == "MIXED":
            # Blend using "coherence" proxy: high when evidence are consistent (low variance).
            if not xs:
                return 0.0
            mean = sum(xs) / len(xs)
            var = sum((x - mean) ** 2 for x in xs) / len(xs)
            # coherence in (0,1]
            coherence = 1.0 / (1.0 + var * 8.0)
            andv = self.soft_and(xs)
            orv = self.soft_or(xs)
            # coherence -> favor AND when low variance, else favor OR
            return float(coherence * andv + (1.0 - coherence) * orv)

        raise ValueError(f"Unknown mode: {mode}")

    # --- Cross-dimensional intermediary state & cross-references ---

    def cross_link_strength(self, state_a: CrossDimensionalState, state_b: CrossDimensionalState) -> float:
        """
        Cross-reference between contexts = similarity of evidence score patterns
        (toy). Higher if they share high-scoring sections/evidence.
        """
        # Convert evidence_scores to vector over shared keys (sections/evidence refs)
        keys = set(state_a.evidence_scores.keys()) | set(state_b.evidence_scores.keys())
        if not keys:
            return 0.0

        a_vec = []
        b_vec = []
        for k in keys:
            a_vec.append(float(state_a.evidence_scores.get(k, 0.0)))
            b_vec.append(float(state_b.evidence_scores.get(k, 0.0)))

        return cosine_similarity(a_vec, b_vec)

    def fuse_cross_dimensional_states(
        self,
        context_states: List[CrossDimensionalState],
    ) -> Dict[str, Any]:
        """
        Intermediary cross-dimensional contraction:
          - build pairwise cross-links between context states
          - compute a fused "global latent" score/provenance
        """
        cross_links: Dict[Tuple[str, str], float] = {}
        for i in range(len(context_states)):
            for j in range(i + 1, len(context_states)):
                s_i = context_states[i]
                s_j = context_states[j]
                link = self.cross_link_strength(s_i, s_j)
                cross_links[(s_i.context_id, s_j.context_id)] = float(link)

        # Global coherence score = average of top-K links
        links = list(cross_links.values())
        links.sort(reverse=True)
        k = min(3, len(links))
        topk = links[:k] if k > 0 else [0.0]
        global_coherence = float(sum(topk) / len(topk))

        return {
            "pairwise_cross_links": {
                f"{a}__{b}": v for (a, b), v in cross_links.items()
            },
            "global_coherence": global_coherence
        }

    # --- Main run: process many contexts at once ---

    def run(
        self,
        documents: List[DocumentSection],
        contexts: List[ContextSpec],
        mode_global: str = "ALL",  # "ALL" means AND across contexts; "ANY" means OR across contexts
    ) -> ReasoningResult:
        """
        documents: flattened sections from many documents
        contexts: multiple independent context queries with potentially different shapes
        mode_global:
          - "ALL": final requires all contexts to be satisfied (soft-AND)
          - "ANY": final satisfied if any context is satisfied (soft-OR)
        """
        # 1) For each context, retrieve & score relevant sections (simultaneous in concept)
        context_states: List[CrossDimensionalState] = []

        for ctx in contexts:
            section_scores = self.retrieve_section_scores(ctx.query, documents, ctx.expected_types)

            # Evidence clause strengths: section score * clause weight * evidence "fit"
            # Evidence "fit" is toy: similarity between query and snippet projected by the section's shape.
            evidence_scores: Dict[str, float] = {}
            evidence_strengths: List[float] = []

            # Pre-map sections by id for fast lookup
            sec_map = {s.section_id: s for s in documents}

            for ev in ctx.evidence:
                if ev.section_ref not in sec_map:
                    # missing evidence => zero strength
                    evidence_scores[ev.section_ref] = 0.0
                    evidence_strengths.append(0.0)
                    continue

                sec = sec_map[ev.section_ref]
                sec_score = section_scores.get(ev.section_ref, 0.0)

                # snippet fit with query
                qv = simple_embed(ctx.query, dim=self.latent_dim)
                sv = self.project(ev.text_snippet, sec.shape_signature)
                fit = max(0.0, cosine_similarity(qv, sv))  # keep in [0,1-ish]

                strength = float(sec_score * ev.weight * fit)
                # squash to [0,1] using logistic-like
                strength = 1.0 / (1.0 + math.exp(-6.0 * (strength - 0.2)))

                evidence_scores[ev.section_ref] = strength
                evidence_strengths.append(strength)

            # 2) Aggregate within context using AND/OR/ANY logic
            context_score = self.aggregate_logic(ctx.mode, evidence_strengths)

            # 3) Create an intermediary "latent state" (toy) as weighted sum of projected evidence
            #    (heterogeneous shapes handled by projection conditioned on each section's shape_signature).
            latent_vec = [0.0] * self.latent_dim
            total_w = 0.0
            for ev in ctx.evidence:
                if ev.section_ref not in sec_map:
                    continue
                sec = sec_map[ev.section_ref]
                w = evidence_scores.get(ev.section_ref, 0.0)
                zv = self.project(ev.text_snippet, sec.shape_signature)
                for i in range(self.latent_dim):
                    latent_vec[i] += w * zv[i]
                total_w += w
            if total_w < 1e-12:
                # no evidence => near-zero latent
                latent_vec = [0.0] * self.latent_dim
            else:
                latent_vec = [x / (total_w + 1e-12) for x in latent_vec]

            context_states.append(
                CrossDimensionalState(
                    context_id=ctx.context_id,
                    latent=latent_vec,
                    evidence_scores=evidence_scores,
                    section_scores=section_scores,
                    cross_links={}
                )
            )

            # store per-context score into output later via provenance

            # Keep score inside latent state via attribute hack? We'll just attach in output.

        # 4) Fuse cross-dimensional intermediary state across contexts
        fusion = self.fuse_cross_dimensional_states(context_states)

        # 5) Compute final global score across contexts using mode_global
        # Use context_scores computed again quickly from evidence aggregation (recompute from evidence_scores).
        context_scores: List[float] = []
        for ctx, st in zip(contexts, context_states):
            # reconstruct evidence strengths in consistent order
            strengths = [st.evidence_scores.get(ev.section_ref, 0.0) for ev in ctx.evidence]
            context_score = self.aggregate_logic(ctx.mode, strengths)
            context_scores.append(context_score)

        if mode_global == "ALL":
            final = self.soft_and([max(0.0, min(1.0, x)) for x in context_scores])
        elif mode_global == "ANY":
            final = self.soft_or([max(0.0, min(1.0, x)) for x in context_scores])
        else:
            raise ValueError("mode_global must be 'ALL' or 'ANY'")

        provenance = {
            "context_scores": {ctx.context_id: sc for ctx, sc in zip(contexts, context_scores)},
            "cross_dimensional_fusion": fusion,
            "evidence_per_context": {
                st.context_id: st.evidence_scores for st in context_states
            }
        }

        return ReasoningResult(
            output={
                "final_reasoning_score": final,
                "mode_global": mode_global,
                "contexts": [asdict(ctx) for ctx in contexts],
            },
            final_score=final,
            provenance=provenance
        )


# ----------------------------
# Example usage (toy)
# ----------------------------

def build_demo():
    # Multi-document sections with heterogeneous "shapes"
    docs = [
        DocumentSection(
            doc_id="A",
            section_id="A:sec1",
            content="Clause A: Payment due within 30 days of invoice date.",
            meta={"tags": ["contract", "payment"]},
            shape_signature=("short", 1),
        ),
        DocumentSection(
            doc_id="A",
            section_id="A:sec2",
            content="Clause B: Late fees apply at 1% per month after the grace period.",
            meta={"tags": ["contract", "late_fees"]},
            shape_signature=("medium", 3),
        ),
        DocumentSection(
            doc_id="B",
            section_id="B:sec17",
            content="Policy: Any disputes must be resolved in writing before escalation.",
            meta={"tags": ["policy", "dispute"]},
            shape_signature=("long", 7),
        ),
        DocumentSection(
            doc_id="C",
            section_id="C:sec9",
            content="Rule: Grace period is 10 days, then standard terms begin.",
            meta={"tags": ["rule", "timing"]},
            shape_signature=("medium", 4),
        ),
    ]

    contexts = [
        ContextSpec(
            context_id="ctx_payment",
            mode="AND",
            query="When do payments become late and what penalties begin?",
            expected_types=["payment", "late_fees", "timing", "rule"],
            evidence=[
                EvidenceClause(
                    section_ref="A:sec1",
                    span=(0, 60),
                    text_snippet="Payment due within 30 days of invoice date.",
                    clause_type="fact",
                    weight=1.0,
                ),
                EvidenceClause(
                    section_ref="C:sec9",
                    span=(0, 70),
                    text_snippet="Grace period is 10 days, then standard terms begin.",
                    clause_type="constraint",
                    weight=1.1,
                ),
                EvidenceClause(
                    section_ref="A:sec2",
                    span=(0, 90),
                    text_snippet="Late fees apply at 1% per month after the grace period.",
                    clause_type="rule",
                    weight=1.0,
                ),
            ],
        ),
        ContextSpec(
            context_id="ctx_dispute",
            mode="OR",
            query="How must disputes be handled before escalation?",
            expected_types=["policy", "dispute"],
            evidence=[
                EvidenceClause(
                    section_ref="B:sec17",
                    span=(0, 90),
                    text_snippet="Any disputes must be resolved in writing before escalation.",
                    clause_type="rule",
                    weight=1.2,
                ),
            ],
        ),
    ]

    return docs, contexts


if __name__ == "__main__":
    docs, contexts = build_demo()
    router = QuantumCrossDimensionalContextRouter(latent_dim=64, temperature=0.7)
    result = router.run(docs, contexts, mode_global="ALL")
    print(json.dumps(result.output, indent=2))
    print("\nProvenance:")
    print(json.dumps(result.provenance, indent=2))
