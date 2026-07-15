# llm_hypercontext_engine.py
# Concept demo: an LLM-like system that (1) ingests many documents at once,
# (2) builds dense multi-context “reasoning fields”, and
# (3) routes work across processes using hyperdimensional sketches + quantum-inspired
# gating/mixture layers.
#
# NOTE: This is a *system* architecture + simulation scaffold (not a real LLM).
# It’s designed to feel like “dense layers of context and reasoning across processes”
# using vector space + retrieval + mixture-of-experts style routing.

from __future__ import annotations

import math
import os
import queue
import re
import sys
import time
import hashlib
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
from multiprocessing import Process, Queue, cpu_count

import numpy as np

# -----------------------------
# Utilities
# -----------------------------

def normalize_text(s: str) -> str:
    s = s.replace("\n", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s

def stable_hash_to_int(s: str) -> int:
    h = hashlib.sha256(s.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little", signed=False)

def softmax(x: np.ndarray, axis: int = -1, temperature: float = 1.0) -> np.ndarray:
    x = x / max(temperature, 1e-9)
    x = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(x)
    return ex / (np.sum(ex, axis=axis, keepdims=True) + 1e-12)

# -----------------------------
# Hyperdimensional Sketching
# -----------------------------

@dataclass
class HDConfig:
    dim: int = 2048                # hypervector dimensionality
    seed: int = 1337               # RNG seed for determinism
    ngram: int = 3                # n-gram size for token sketches
    sign_scale: float = 1.0       # amplitude control

class HyperSketcher:
    """
    Creates dense hypervector sketches from text.
    Each n-gram maps to a pseudo-random ± basis; we sum and normalize.
    """
    def __init__(self, cfg: HDConfig):
        self.cfg = cfg
        self.rng = np.random.default_rng(cfg.seed)

    def _ngramize(self, text: str) -> List[str]:
        tokens = re.findall(r"[A-Za-z0-9_]+", text.lower())
        n = self.cfg.ngram
        if len(tokens) < n:
            return ["<short>"] + tokens
        return [" ".join(tokens[i:i+n]) for i in range(len(tokens) - n + 1)]

    def _ngram_to_vec(self, ng: str) -> np.ndarray:
        # Deterministic mapping using hash as seed perturbation
        h = stable_hash_to_int(ng) % (2**32 - 1)
        local_rng = np.random.default_rng(h)
        # ±1 sparse-ish distribution
        v = local_rng.integers(0, 2, size=(self.cfg.dim,), dtype=np.int8)
        v = (v * 2 - 1).astype(np.float32)
        return v * self.cfg.sign_scale

    def sketch(self, text: str) -> np.ndarray:
        ngs = self._ngramize(text)
        vec = np.zeros((self.cfg.dim,), dtype=np.float32)
        for ng in ngs:
            vec += self._ngram_to_vec(ng)
        # normalize
        norm = np.linalg.norm(vec) + 1e-12
        return (vec / norm).astype(np.float32)

# -----------------------------
# Dense layers + Hypercontext reasoning field
# -----------------------------

@dataclass
class DenseReasonConfig:
    ctx_dim: int = 2048     # must match HDConfig.dim
    proj_dim: int = 1024
    hidden_dim: int = 1024
    k_experts: int = 6
    temperature: float = 0.8
    dropout_p: float = 0.0  # scaffold; no real dropout

class ReasoningField:
    """
    A “dense reasoning field” that compresses many document sketches into:
    - a latent state (global)
    - document-specific residuals (local)
    - routed mixture components (hyperdimensional routing).
    """
    def __init__(self, cfg: DenseReasonConfig, rng_seed: int = 42):
        self.cfg = cfg
        rng = np.random.default_rng(rng_seed)

        # Parameters (simulation weights)
        self.W_in = rng.normal(0, 1/np.sqrt(cfg.ctx_dim), size=(cfg.proj_dim, cfg.ctx_dim)).astype(np.float32)
        self.b_in = np.zeros((cfg.proj_dim,), dtype=np.float32)

        self.W_h = rng.normal(0, 1/np.sqrt(cfg.proj_dim), size=(cfg.hidden_dim, cfg.proj_dim)).astype(np.float32)
        self.b_h = np.zeros((cfg.hidden_dim,), dtype=np.float32)

        self.W_out = rng.normal(0, 1/np.sqrt(cfg.hidden_dim), size=(cfg.proj_dim, cfg.hidden_dim)).astype(np.float32)
        self.b_out = np.zeros((cfg.proj_dim,), dtype=np.float32)

        # Expert routing
        self.W_gate = rng.normal(0, 1/np.sqrt(cfg.proj_dim), size=(cfg.k_experts, cfg.proj_dim)).astype(np.float32)
        self.b_gate = np.zeros((cfg.k_experts,), dtype=np.float32)

        # Expert transforms
        self.W_exp = rng.normal(0, 1/np.sqrt(cfg.hidden_dim), size=(cfg.k_experts, cfg.hidden_dim, cfg.hidden_dim)).astype(np.float32)
        self.b_exp = np.zeros((cfg.k_experts, cfg.hidden_dim), dtype=np.float32)

    def gelu(self, x: np.ndarray) -> np.ndarray:
        # fast approximation
        return 0.5 * x * (1 + np.tanh(np.sqrt(2/np.pi) * (x + 0.044715*np.power(x, 3))))

    def forward(self, doc_vecs: np.ndarray, query_vec: np.ndarray) -> Dict[str, np.ndarray]:
        """
        doc_vecs: (N, ctx_dim)
        query_vec: (ctx_dim,)
        returns: dict with global_latent, routed_latent, per_doc_residual
        """
        N = doc_vecs.shape[0]
        assert doc_vecs.shape[1] == self.cfg.ctx_dim

        # Dense projection of query to condition gating
        q = query_vec.astype(np.float32)
        q_proj = (self.W_in @ q) + self.b_in  # (proj_dim,)
        q_state = self.gelu(q_proj)

        # Project each doc
        doc_proj = (doc_vecs @ self.W_in.T) + self.b_in  # (N, proj_dim)
        doc_state = self.gelu(doc_proj)                  # (N, proj_dim)

        # Combine query+docs into “attention-like” weighting (cosine-ish)
        # similarity in latent space
        sim = doc_state @ q_state / (np.linalg.norm(doc_state, axis=1) * np.linalg.norm(q_state) + 1e-12)  # (N,)
        # temperature-scaled soft routing weights for docs
        doc_w = softmax(sim, axis=0, temperature=self.cfg.temperature)  # (N,)

        # Global latent = weighted sum across docs
        global_latent = np.sum((doc_w[:, None] * doc_state), axis=0)  # (proj_dim,)

        # Router: compute expert weights conditioned on global_latent
        gate_logits = (self.W_gate @ global_latent) + self.b_gate  # (k_experts,)
        expert_w = softmax(gate_logits, axis=0, temperature=self.cfg.temperature)  # (k_experts,)

        # Expert mixture in hidden space
        hidden = self.gelu(self.W_h @ global_latent + self.b_h)  # (hidden_dim,)
        # Apply expert transforms weighted by expert_w
        mixed_hidden = np.zeros((self.cfg.hidden_dim,), dtype=np.float32)
        for e in range(self.cfg.k_experts):
            mixed_hidden += expert_w[e] * (self.gelu(self.W_exp[e] @ hidden + self.b_exp[e]))

        routed_latent = self.gelu(self.W_out @ mixed_hidden + self.b_out)  # (proj_dim,)

        # Per-doc residual field: doc-local difference from global
        # Residual in projected space then compress
        residuals = doc_state - global_latent[None, :]  # (N, proj_dim)
        # A small linear “re-synthesis” to show cross-process context diffusion
        per_doc_residual = residuals @ (self.W_out.T / math.sqrt(self.cfg.hidden_dim))  # (N, hidden_dim approx)

        return {
            "global_latent": global_latent,
            "routed_latent": routed_latent,
            "expert_w": expert_w,
            "doc_weights": doc_w,
            "per_doc_residual": per_doc_residual,
        }

# -----------------------------
# Multi-process orchestration
# -----------------------------

def worker_ingest_and_sketch(
    in_queue: Queue,
    out_queue: Queue,
    hd_cfg: HDConfig,
):
    sketcher = HyperSketcher(hd_cfg)
    while True:
        item = in_queue.get()
        if item is None:
            break
        doc_id, text = item
        vec = sketcher.sketch(normalize_text(text))
        out_queue.put((doc_id, vec, len(text)))

def chunk_text(text: str, chunk_size: int = 1200, overlap: int = 150) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
        if end == len(text):
            break
    return chunks

# -----------------------------
# The “LLM-like” engine scaffold
# -----------------------------

@dataclass
class EngineConfig:
    hd_dim: int = 2048
    proj_dim: int = 1024
    hidden_dim: int = 1024
    k_experts: int = 6
    temperature: float = 0.8
    n_docs_max: int = 256
    topk_docs: int = 24
    chunking: bool = True
    chunk_size: int = 1200
    overlap: int = 150
    n_workers: int = max(1, min(8, cpu_count() or 4))

class HyperContextEngine:
    """
    Pipeline:
    1) Chunk docs (optional)
    2) Sketch each chunk and aggregate to doc-level vectors (sum + normalize)
    3) Build query sketch
    4) ReasoningField forward pass over top-K doc vectors
    5) Produce a structured "answer state" (simulated)
    """

    def __init__(self, cfg: EngineConfig, seed: int = 42):
        self.cfg = cfg
        self.hd_cfg = HDConfig(dim=cfg.hd_dim)
        self.reason_cfg = DenseReasonConfig(
            ctx_dim=cfg.hd_dim,
            proj_dim=cfg.proj_dim,
            hidden_dim=cfg.hidden_dim,
            k_experts=cfg.k_experts,
            temperature=cfg.temperature,
        )
        self.reasoner = ReasoningField(self.reason_cfg, rng_seed=seed)

    def _aggregate_doc_vector(self, chunk_vecs: List[np.ndarray]) -> np.ndarray:
        if not chunk_vecs:
            return np.zeros((self.cfg.hd_dim,), dtype=np.float32)
        v = np.sum(np.stack(chunk_vecs, axis=0), axis=0)
        n = np.linalg.norm(v) + 1e-12
        return (v / n).astype(np.float32)

    def ingest_documents(self, documents: List[Tuple[str, str]]) -> Dict[str, np.ndarray]:
        """
        documents: list of (doc_id, text)
        returns doc_vectors: {doc_id: vec}
        """
        documents = documents[: self.cfg.n_docs_max]

        manager_in: Queue = Queue(maxsize=512)
        manager_out: Queue = Queue(maxsize=512)

        workers: List[Process] = []
        for _ in range(self.cfg.n_workers):
            p = Process(
                target=worker_ingest_and_sketch,
                args=(manager_in, manager_out, self.hd_cfg),
                daemon=True,
            )
            p.start()
            workers.append(p)

        # Send tasks: either whole doc or chunks
        tasks = []
        for doc_id, text in documents:
            if self.cfg.chunking:
                chunks = chunk_text(text, self.cfg.chunk_size, self.cfg.overlap)
            else:
                chunks = [normalize_text(text)]
            for i, ch in enumerate(chunks):
                chunk_id = f"{doc_id}::chunk{i}"
                tasks.append((chunk_id, ch))

        for t in tasks:
            manager_in.put(t)

        # Collect vectors
        chunk_vecs_by_doc: Dict[str, List[np.ndarray]] = {}
        lengths: Dict[str, List[int]] = {}

        for chunk_id, _ in tasks:
            doc_id = chunk_id.split("::chunk")[0]
            chunk_vecs_by_doc.setdefault(doc_id, [])
            lengths.setdefault(doc_id, [])

        for _ in range(len(tasks)):
            chunk_id, vec, L = manager_out.get()
            doc_id = chunk_id.split("::chunk")[0]
            chunk_vecs_by_doc[doc_id].append(vec)
            lengths[doc_id].append(L)

        # Stop workers
        for _ in workers:
            manager_in.put(None)
        for p in workers:
            p.join(timeout=2.0)

        # Aggregate to doc-level
        doc_vectors = {}
        for doc_id, vecs in chunk_vecs_by_doc.items():
            doc_vectors[doc_id] = self._aggregate_doc_vector(vecs)

        return doc_vectors

    def _select_topk(self, doc_vectors: Dict[str, np.ndarray], query_vec: np.ndarray) -> Tuple[List[str], np.ndarray]:
        items = list(doc_vectors.items())
        ids = []
        vecs = []
        for doc_id, v in items:
            ids.append(doc_id)
            vecs.append(v)
        D = np.stack(vecs, axis=0)  # (N, dim)
        # cosine similarity
        qn = query_vec / (np.linalg.norm(query_vec) + 1e-12)
        Dn = D / (np.linalg.norm(D, axis=1, keepdims=True) + 1e-12)
        sim = Dn @ qn  # (N,)

        k = min(self.cfg.topk_docs, len(ids))
        idx = np.argpartition(sim, -k)[-k:]
        # sort selected by similarity
        idx = idx[np.argsort(sim[idx])[::-1]]

        top_ids = [ids[i] for i in idx]
        top_vecs = D[idx]
        return top_ids, top_vecs

    def answer(self, query: str, documents: List[Tuple[str, str]]) -> Dict[str, object]:
        """
        Returns a structured "reasoned answer state" (simulation),
        showing cross-document dense context fusion.
        """
        sketcher = HyperSketcher(self.hd_cfg)
        q_vec = sketcher.sketch(normalize_text(query))

        doc_vectors = self.ingest_documents(documents)
        top_ids, top_vecs = self._select_topk(doc_vectors, q_vec)

        # Forward pass through dense reasoning field (hyperdim + mixture routing)
        out = self.reasoner.forward(top_vecs, q_vec)

        # Produce a lightweight “summary” string (not an actual LLM completion)
        # We synthesize from routing weights & top docs ordering.
        expert_w = out["expert_w"]
        doc_w = out["doc_weights"]

        top_doc_preview = [
            (top_ids[i], float(doc_w[i]))
            for i in range(min(len(top_ids), 8))
        ]
        expert_preview = [(int(i), float(expert_w[i])) for i in np.argsort(expert_w)[::-1][:min(4, len(expert_w))]]

        answer_text = (
            "ReasoningState(quantum-inspired, hypercontext fusion):\n"
            f"- QuerySketch: {len(query)} chars -> q_vec ∈ R^{self.cfg.hd_dim}\n"
            f"- Selected docs: {len(top_ids)} (topk)\n"
            f"- Routing: expert_w (top) = {expert_preview}\n"
            f"- DocWeights (top) = {top_doc_preview}\n"
            f"- GlobalLatent norm = {float(np.linalg.norm(out['global_latent'])):.4f}\n"
            f"- RoutedLatent norm = {float(np.linalg.norm(out['routed_latent'])):.4f}\n"
            "Interpretation: dense layers compressed many simultaneous documents into a routed latent field, "
            "then diffused residual context via a per-document field."
        )

        return {
            "query": query,
            "top_docs": top_ids,
            "expert_w": expert_w,
            "doc_weights": doc_w,
            "global_latent": out["global_latent"],
            "routed_latent": out["routed_latent"],
            "per_doc_residual": out["per_doc_residual"],
            "answer_text": answer_text,
        }

# -----------------------------
# Example usage
# -----------------------------

if __name__ == "__main__":
    engine = HyperContextEngine(EngineConfig(n_workers=4, topk_docs=10))

    docs = [
        ("d1", "Transformers scale well, but long-context reasoning needs retrieval, routing, and dense memory."),
        ("d2", "We present a multi-document comprehension pipeline using chunking, sketches, and mixture-of-experts routing."),
        ("d3", "Quantum-inspired gating can concentrate probability mass on the most relevant hypotheses."),
        ("d4", "Dense layers of context unify global semantics while preserving local residual signals."),
        ("d5", "Multi-processing accelerates ingestion and feature extraction for large document corpora."),
    ]

    q = "How can an LLM-like system read many documents at once and do dense reasoning across processes?"

    result = engine.answer(q, docs)
    print(result["answer_text"])
