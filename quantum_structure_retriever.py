# quantum_structure_retriever.py
# Concept: an LLM retriever that “searches” through MANY document-structure manifolds
# (hierarchical, web-like, intersection/cross/overlap, and thousands more),
# using quantum-inspired routing + hyperdimensional navigation.
#
# This is a *simulation* scaffold: you plug in your own encoder and vector store.
#
# Style: “sacred-art” programming for structured retrieval, without magical assumptions.
# Output: ranked documents + trace of which manifold(s) and gates were activated.

from __future__ import annotations

import math
import random
import heapq
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple, Protocol
import numpy as np


# ----------------------------
# Interfaces (plug in real stuff)
# ----------------------------

class Embedder(Protocol):
    def embed_query(self, text: str) -> np.ndarray: ...
    def embed_doc(self, text: str) -> np.ndarray: ...


class VectorIndex(Protocol):
    def search(self, query_vec: np.ndarray, k: int) -> List[Tuple[str, float]]: ...
    def get_doc(self, doc_id: str) -> Dict[str, Any]: ...


# ----------------------------
# Data model
# ----------------------------

@dataclass
class Doc:
    doc_id: str
    text: str
    meta: Dict[str, Any]


@dataclass
class RetrievalResult:
    doc: Doc
    score: float
    trace: Dict[str, Any]


# ----------------------------
# Quantum-inspired primitives
# ----------------------------

def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    x = x / max(temperature, 1e-9)
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / (np.sum(ex) + 1e-12)

def l2norm(x: np.ndarray) -> float:
    return float(np.sqrt(np.sum(x * x) + 1e-12))

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = (l2norm(a) * l2norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)

def gate_weight(sim: float, beta: float) -> float:
    # Smooth “amplitude-to-probability” mapping
    # beta controls sharpness.
    return float(1.0 / (1.0 + math.exp(-beta * sim)))


# ----------------------------
# Structure manifold definitions
# ----------------------------

class Manifold(Protocol):
    name: str
    def route(self, query_vec: np.ndarray, scratch: Dict[str, Any]) -> Dict[str, Any]:
        """
        Returns:
          routing info including:
            - nodes to visit (optional)
            - path weights
            - expected subspace mask / transformation parameters
        """
        ...

    def score(self, query_vec: np.ndarray, doc_vec: np.ndarray, scratch: Dict[str, Any]) -> float:
        """Manifold-specific scoring function (quantum-hyperdimensional style)."""
        ...


@dataclass
class ManifoldParams:
    # Hyperdimensional “keys”
    key: np.ndarray              # HD key vector
    mask: np.ndarray             # subspace mask
    rot: np.ndarray              # linear transform approximation
    bias: float                  # manifold bias


def random_hd_key(dim: int, rng: random.Random) -> np.ndarray:
    # bipolar random {-1, +1}
    return np.array([rng.choice([-1.0, 1.0]) for _ in range(dim)], dtype=np.float32)

def random_mask(dim: int, density: float, rng: random.Random) -> np.ndarray:
    # mask {0,1} with given density
    m = (rng.random() < density for _ in range(dim))
    return np.array([1.0 if next(m) else 0.0 for _ in range(dim)], dtype=np.float32)

def random_rotation_approx(dim: int, rng: random.Random) -> np.ndarray:
    # Not a true orthogonal rotation; a lightweight linear transform for scoring.
    # Build as (I + small skew) then normalize-ish.
    A = rng.normalvariate(0.0, 0.05) * np.random.randn(dim, dim).astype(np.float32)
    I = np.eye(dim, dtype=np.float32)
    M = I + A
    return M

class HierarchicalManifold:
    name = "hierarchical-tree-like"
    def __init__(self, params: ManifoldParams, beta: float = 6.0):
        self.params = params
        self.beta = beta

    def route(self, query_vec: np.ndarray, scratch: Dict[str, Any]) -> Dict[str, Any]:
        # “Depth preference” via similarity to key in masked subspace
        q = query_vec * self.params.mask
        sim = cosine(q, self.params.key)
        depth = int(max(1, min(6, round((sim + 1.0) * 2.5))))
        # path weights: biased decay
        path_weights = np.array([math.exp(-0.55 * i) for i in range(depth)], dtype=np.float32)
        path_weights = path_weights / (np.sum(path_weights) + 1e-12)
        return {"depth": depth, "path_weights": path_weights, "sim": sim}

    def score(self, query_vec: np.ndarray, doc_vec: np.ndarray, scratch: Dict[str, Any]) -> float:
        # Interference-like mix:
        # - content similarity in masked space
        # - “level alignment” via key projection
        p = self.params
        qh = (query_vec * p.mask)
        dh = (doc_vec * p.mask)
        content = cosine(qh, dh)
        level = cosine(dh @ p.rot, p.key)
        sim = 0.65 * content + 0.35 * level
        # gate
        return gate_weight(sim, self.beta)


class WebManifold:
    name = "web-graph-like"
    def __init__(self, params: ManifoldParams, beta: float = 5.5, hops: int = 4):
        self.params = params
        self.beta = beta
        self.hops = hops

    def route(self, query_vec: np.ndarray, scratch: Dict[str, Any]) -> Dict[str, Any]:
        # “hub selection” via entropy-ish measure of masked similarities
        p = self.params
        q = query_vec * p.mask
        key_align = cosine(q, p.key)  # [-1,1]
        # choose number of hops based on alignment magnitude
        n = int(max(2, min(self.hops, round(2 + abs(key_align) * 2))))
        return {"hops": n, "hub_align": key_align}

    def score(self, query_vec: np.ndarray, doc_vec: np.ndarray, scratch: Dict[str, Any]) -> float:
        p = self.params
        q = query_vec * p.mask
        d = doc_vec * p.mask
        # approximate multi-hop traversal by mixing multiple projections
        p1 = cosine(q, d)
        p2 = cosine(q @ p.rot, d)
        p3 = cosine(q, d @ p.rot)
        sim = 0.5 * p1 + 0.3 * p2 + 0.2 * p3
        # gate: encourages documents matching multiple projections
        return gate_weight(0.7 * sim + 0.3 * (p1 * p2), self.beta)


class IntersectionCrossManifold:
    name = "intersection-dimension-cross-overlap"
    def __init__(self, params: ManifoldParams, beta: float = 7.0):
        self.params = params
        self.beta = beta

    def route(self, query_vec: np.ndarray, scratch: Dict[str, Any]) -> Dict[str, Any]:
        p = self.params
        # Cross/overlap preference:
        # Determine how much query occupies the masked subspace.
        q = query_vec
        masked_energy = float(np.mean((q * p.mask) ** 2))
        density = masked_energy / (float(np.mean(q ** 2)) + 1e-12)
        # "intersection depth" = rounded density, bounded
        inter = int(max(1, min(6, round(1 + density * 4))))
        return {"intersection": inter, "density": density}

    def score(self, query_vec: np.ndarray, doc_vec: np.ndarray, scratch: Dict[str, Any]) -> float:
        p = self.params
        # intersection score: product-of-experts in masked space
        q = query_vec * p.mask
        d = doc_vec * p.mask
        s1 = cosine(q, d)
        # cross dimension: compare doc in transformed space
        s2 = cosine(q, d @ p.rot)
        # overlap = similarity between projected key and doc projection
        s3 = cosine(p.key, (d @ p.rot))
        # product-of-experts style (strong only when all agree)
        sim = (s1 + 1.0) * (s2 + 1.0) * (0.5 + 0.5 * (s3 + 1.0) / 2.0) - 1.0
        # squash
        return gate_weight(sim / 2.2, self.beta)


# ----------------------------
# Quantum structure router (mixture over manifolds)
# ----------------------------

class QuantumStructureRetriever:
    """
    Given a query, routes it across multiple structured manifolds and retrieves docs
    via a vector index. Uses a quantum-inspired “amplitude” weighting over manifolds,
    then re-scores docs with manifold-specific scoring.
    """

    def __init__(
        self,
        embedder: Embedder,
        index: VectorIndex,
        embedding_dim: int,
        seed: int = 42,
        num_manifolds: int = 24,
        hd_density: float = 0.35,
        manifold_beta: float = 6.0,
        candidate_k_per_manifold: int = 50,
        final_k: int = 10,
    ):
        self.embedder = embedder
        self.index = index
        self.embedding_dim = embedding_dim
        self.rng = random.Random(seed)

        self.num_manifolds = num_manifolds
        self.hd_density = hd_density
        self.manifold_beta = manifold_beta
        self.candidate_k_per_manifold = candidate_k_per_manifold
        self.final_k = final_k

        self.manifolds: List[Manifold] = self._build_manifolds()

    def _build_manifolds(self) -> List[Manifold]:
        dim = self.embedding_dim
        rng = self.rng
        manifolds: List[Manifold] = []

        # You asked for "few examples", but also "thousands of structures".
        # Here we generate a batch of distinct manifolds; you can scale it up.
        types = ["hier", "web", "x"]
        for i in range(self.num_manifolds):
            key = random_hd_key(dim, rng)
            mask = random_mask(dim, self.hd_density + (rng.random() - 0.5) * 0.2, rng)
            rot = random_rotation_approx(dim, rng)
            bias = (rng.random() - 0.5) * 0.2

            params = ManifoldParams(key=key, mask=mask, rot=rot, bias=bias)
            t = types[i % len(types)]
            if t == "hier":
                manifolds.append(HierarchicalManifold(params, beta=self.manifold_beta))
            elif t == "web":
                manifolds.append(WebManifold(params, beta=self.manifold_beta - 0.5))
            else:
                manifolds.append(IntersectionCrossManifold(params, beta=self.manifold_beta + 1.0))

        return manifolds

    def _quantum_amplitudes(self, query_vec: np.ndarray) -> np.ndarray:
        """
        Quantum-inspired amplitude weights across manifolds:
        amplitude ~ exp( similarity(key, query_masked) + bias ) then softmax.
        """
        scores = []
        for m in self.manifolds:
            # Each manifold has params with key/mask; we access safely.
            if hasattr(m, "params"):
                p: ManifoldParams = getattr(m, "params")
                q = query_vec * p.mask
                s = cosine(q, p.key) + p.bias
            else:
                s = cosine(query_vec, query_vec)  # fallback
            scores.append(s)
        scores_arr = np.array(scores, dtype=np.float32)
        # More “quantum”: lower temperature makes routing sharper
        amps = softmax(scores_arr, temperature=0.6)
        return amps

    def retrieve(self, query: str, k: Optional[int] = None) -> List[RetrievalResult]:
        k = k or self.final_k
        qvec = self.embedder.embed_query(query)

        amps = self._quantum_amplitudes(qvec)  # manifold mixture weights
        # Select manifolds to “activate” (like measurement branches).
        # We’ll keep top-N to limit compute.
        topN = min(len(self.manifolds), max(6, int(0.45 * len(self.manifolds))))
        top_idx = np.argsort(amps)[-topN:][::-1]

        heap: List[Tuple[float, str, Dict[str, Any]]] = []  # (score, doc_id, trace)

        for idx in top_idx:
            m = self.manifolds[int(idx)]
            amp = float(amps[int(idx)])

            scratch: Dict[str, Any] = {}
            route_info = m.route(qvec, scratch)

            # Retrieve candidates from vector index (coarse step).
            # Optionally you could transform query_vec per manifold for better candidate recall.
            # Here we do a mild transform in masked space.
            if hasattr(m, "params"):
                p: ManifoldParams = getattr(m, "params")
                q_m = qvec * p.mask
                q_m = (q_m @ p.rot).astype(np.float32)
            else:
                q_m = qvec

            cand = self.index.search(q_m, k=self.candidate_k_per_manifold)

            # Re-score with manifold-specific scoring function (fine step).
            for doc_id, base_sim in cand:
                doc_obj = self.index.get_doc(doc_id)
                doc_text = doc_obj["text"]
                # compute doc embedding on demand OR store it in index
                dvec = self.embedder.embed_doc(doc_text)

                manifold_score = m.score(qvec, dvec, scratch)
                # Interference: manifold_score modulates base similarity and amplitude.
                # This is deliberately “not just cosine”; it’s gated mixing.
                # You can tune these weights for your game’s feel.
                final_score = amp * (0.55 * manifold_score + 0.45 * (base_sim * 0.5 + 0.5))

                trace = {
                    "manifold": m.name,
                    "amp": amp,
                    "route": route_info,
                    "base_sim": base_sim,
                    "manifold_score": manifold_score,
                    "bias": getattr(getattr(m, "params", None), "bias", None),
                }

                # Keep a max-heap of size up to 5k or so; here k*50 max
                # (simple truncation)
                heapq.heappush(heap, (final_score, doc_id, trace))

        # take best k unique docs
        heap.sort(key=lambda x: x[0], reverse=True)
        seen = set()
        results: List[RetrievalResult] = []
        for score, doc_id, trace in heap:
            if doc_id in seen:
                continue
            seen.add(doc_id)
            doc_obj = self.index.get_doc(doc_id)
            doc = Doc(doc_id=doc_id, text=doc_obj["text"], meta=doc_obj.get("meta", {}))
            results.append(RetrievalResult(doc=doc, score=score, trace=trace))
            if len(results) >= k:
                break

        return results


# ----------------------------
# Example stub implementations
# ----------------------------

class DummyEmbedder:
    """Toy embedder for demonstration only. Replace with real embedding model."""
    def __init__(self, dim: int = 384, seed: int = 123):
        self.dim = dim
        self.rng = np.random.default_rng(seed)

    def embed_query(self, text: str) -> np.ndarray:
        return self._embed(text)

    def embed_doc(self, text: str) -> np.ndarray:
        return self._embed(text)

    def _embed(self, text: str) -> np.ndarray:
        # Deterministic-ish pseudo-embedding
        h = abs(hash(text)) % (10**9)
        local_rng = np.random.default_rng(h)
        v = local_rng.normal(0.0, 1.0, size=self.dim).astype(np.float32)
        v /= (np.linalg.norm(v) + 1e-12)
        return v


class DummyIndex:
    """
    Toy vector index:
    - stores docs with embeddings precomputed using DummyEmbedder
    - returns top-k by cosine similarity
    """
    def __init__(self, docs: List[Dict[str, Any]], embedder: DummyEmbedder):
        self.docs = docs
        self.embedder = embedder
        self.doc_vecs: Dict[str, np.ndarray] = {}
        for d in docs:
            did = d["id"]
            self.doc_vecs[did] = embedder.embed_doc(d["text"])

    def search(self, query_vec: np.ndarray, k: int) -> List[Tuple[str, float]]:
        scored = []
        for did, dv in self.doc_vecs.items():
            s = cosine(query_vec, dv)
            scored.append((did, s))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:k]

    def get_doc(self, doc_id: str) -> Dict[str, Any]:
        for d in self.docs:
            if d["id"] == doc_id:
                return {"text": d["text"], "meta": d.get("meta", {})}
        raise KeyError(doc_id)


# ----------------------------
# Demo usage
# ----------------------------

if __name__ == "__main__":
    # Minimal demonstration dataset
    docs = [
        {"id": "d1", "text": "Quantum retrieval across manifolds improves ranking.", "meta": {"type": "paper"}},
        {"id": "d2", "text": "A hierarchical index can prune search effectively.", "meta": {"type": "note"}},
        {"id": "d3", "text": "Web-like graphs enable multi-hop document connections.", "meta": {"type": "paper"}},
        {"id": "d4", "text": "Intersection dimensions model overlap of semantic subspaces.", "meta": {"type": "blog"}},
        {"id": "d5", "text": "Cross-overlap structures boost recall when queries match multiple facets.", "meta": {"type": "tech"}},
    ]

    dim = 128
    embedder = DummyEmbedder(dim=dim)
    index = DummyIndex(docs=docs, embedder=embedder)

    retriever = QuantumStructureRetriever(
        embedder=embedder,
        index=index,
        embedding_dim=dim,
        num_manifolds=18,                 # scale this to hundreds/thousands in real use
        hd_density=0.35,
        manifold_beta=6.0,
        candidate_k_per_manifold=5,      # keep small for demo
        final_k=3,
        seed=7
    )

    query = "retrieval through cross-overlap and web graphs"
    results = retriever.retrieve(query)

    for r in results:
        print(f"\nDOC: {r.doc.doc_id} | score={r.score:.4f} | type={r.doc.meta.get('type')}")
        print("TRACE:", {k: r.trace[k] for k in ["manifold", "amp", "base_sim", "manifold_score"]})
