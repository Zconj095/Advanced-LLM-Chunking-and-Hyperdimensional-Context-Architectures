"""
multidoc_quantum_cognition.py

A game-design / quantum-style orchestration skeleton for:
- simultaneous processing across many documents
- reasoning + comprehension
- dense contextual understanding across deep layers of meaning
- retrieval-like grounding between documents
- “transpiled/assembled” intermediate representations (IR) that get updated

NOTE:
This is an implementation-focused scaffold. It does not require a quantum
library; it uses quantum-inspired constructs (amplitude vectors,
entanglement-like coupling, phase-weighted fusion) to drive the pipeline.
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


# -----------------------------
# Utilities
# -----------------------------

def _stable_hash(s: str) -> int:
    h = hashlib.blake2b(s.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(h, "big", signed=False)


def tokenize(text: str) -> List[str]:
    """
    Minimal tokenizer (replace with your favorite tokenizer).
    """
    text = text.lower()
    # keep alphanum + apostrophes
    tokens = re.findall(r"[a-z0-9']+", text)
    return tokens


def cosine(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + eps
    return float(np.dot(a, b) / denom)


# -----------------------------
# Dense contextual embedding (toy)
# -----------------------------

class DenseEmbedder:
    """
    Quantum-flavored dense contextual embedding:
    - bag-of-ngrams -> dense vectors
    - optional “phase” from token order for shallow sequence semantics
    """

    def __init__(self, dim: int = 256, seed: int = 42, ngram: int = 3):
        self.dim = dim
        self.seed = seed
        self.ngram = ngram

    def _vocab_vec(self, token: str) -> np.ndarray:
        # deterministic pseudo-random vector from token
        h = _stable_hash(f"{self.seed}:{token}")
        rng = np.random.default_rng(h % (2**32))
        v = rng.normal(0.0, 1.0, size=(self.dim,))
        # normalize
        v /= (np.linalg.norm(v) + 1e-12)
        return v

    def embed(self, text: str) -> np.ndarray:
        toks = tokenize(text)
        if not toks:
            return np.zeros(self.dim, dtype=np.float32)

        # Build ngram features for dense context.
        feats = []
        for i in range(len(toks)):
            # unigram always
            feats.append(toks[i])
            # ngrams up to ngram size
            for k in range(2, self.ngram + 1):
                if i + k <= len(toks):
                    feats.append("_".join(toks[i:i+k]))

        v = np.zeros(self.dim, dtype=np.float32)

        # phase-like weighting by position (order awareness)
        # (quantum-inspired: treat each feature as an amplitude with a phase)
        for idx, f in enumerate(feats):
            amp = 1.0 / math.sqrt(1.0 + idx)
            phase = 2.0 * math.pi * (idx % 97) / 97.0
            fv = self._vocab_vec(f)
            # amplitude + phase fusion projected into real vector
            v += amp * (math.cos(phase) * fv)

        # normalize
        v /= (np.linalg.norm(v) + 1e-12)
        return v


# -----------------------------
# “Quantum” core concepts (inspired)
# -----------------------------

@dataclass
class HyperState:
    """
    Hyperdimensional state of a document set.
    - psi_real/psi_imag: amplitude components
    - meaning_vector: dense latent "semantic" direction
    - layer_gates: controls how deep contextual layers influence fusion
    """
    psi_real: np.ndarray
    psi_imag: np.ndarray
    meaning_vector: np.ndarray
    layer_gates: np.ndarray  # shape: [L]


@dataclass
class DocArtifact:
    """
    Intermediate representation for a document.
    """
    doc_id: str
    text: str
    embedding: np.ndarray
    local_state: HyperState
    summary: str
    keyclaims: List[str]
    reasoning_trace: List[str]


class QuantumFusionEngine:
    """
    Multi-document fusion via:
    - hyperdimensional amplitude updates
    - entanglement-like coupling between documents
    - phase-weighted integration of layer-wise contextual meaning
    """

    def __init__(
        self,
        embedder: DenseEmbedder,
        layers: int = 6,
        coupling: float = 0.35,
        phase_sensitivity: float = 1.2,
        temperature: float = 0.9,
        seed: int = 7
    ):
        self.embedder = embedder
        self.layers = layers
        self.coupling = coupling
        self.phase_sensitivity = phase_sensitivity
        self.temperature = temperature
        self.seed = seed

    def _make_layer_gates(self) -> np.ndarray:
        # Deep layer gates: softly decreasing influence with depth
        # but not monotonic (toy: add a gentle oscillation).
        L = self.layers
        t = np.arange(L, dtype=np.float32)
        base = np.exp(-t / (0.9 * L))
        oscillation = 0.65 + 0.35 * np.cos(2.0 * math.pi * t / max(1, L-1))
        gates = base * oscillation
        gates /= (gates.sum() + 1e-12)
        return gates

    def _local_hyper_state(self, doc_vec: np.ndarray) -> HyperState:
        # psi amplitude from embedding; meaning_vector parallels embedding
        dim = doc_vec.shape[0]
        # Create a complex-ish representation using deterministic transforms.
        phase = 2.0 * math.pi * (doc_vec * self.phase_sensitivity)
        psi_real = np.cos(phase) * doc_vec
        psi_imag = np.sin(phase) * doc_vec

        meaning_vector = doc_vec.astype(np.float32)
        layer_gates = self._make_layer_gates()
        return HyperState(
            psi_real=psi_real.astype(np.float32),
            psi_imag=psi_imag.astype(np.float32),
            meaning_vector=meaning_vector,
            layer_gates=layer_gates.astype(np.float32),
        )

    def _summarize_and_claims(self, text: str, max_claims: int = 5) -> Tuple[str, List[str]]:
        """
        Heuristic summary/claims extraction placeholder.
        Replace with your own NLP.
        """
        # Split into sentences.
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
        if not sents:
            return ("", [])

        # Pick top sentences by heuristic keyword density.
        keywords = set(tokenize(text))  # crude
        scored = []
        for s in sents:
            toks = set(tokenize(s))
            score = len(toks & keywords) / (1 + len(toks))
            scored.append((score, s))
        scored.sort(key=lambda x: x[0], reverse=True)

        chosen = [x[1] for x in scored[: min(len(scored), 3)]]
        summary = " ".join(chosen)

        # Claims: take short fragments from best sentences.
        keyclaims = []
        for s in chosen:
            # extract clause-like fragments
            parts = re.split(r"[,;:]\s*|\s+and\s+|\s+but\s+|\s+or\s+", s)
            for p in parts:
                p = p.strip()
                if len(p) < 10:
                    continue
                if p not in keyclaims:
                    keyclaims.append(p)
                if len(keyclaims) >= max_claims:
                    break
            if len(keyclaims) >= max_claims:
                break

        return (summary, keyclaims)

    def _reason_local(self, doc_text: str, doc_id: str, depth: int = 4) -> List[str]:
        """
        Toy reasoning trace that demonstrates layered comprehension.
        Replace with your reasoning engine / LLM / symbolic system.
        """
        tokens = tokenize(doc_text)
        unique = list(dict.fromkeys(tokens))[:40]

        trace = []
        trace.append(f"[{doc_id}] Layer-0 comprehension: extracted {len(tokens)} tokens, {len(set(tokens))} unique signals.")
        if unique:
            trace.append(f"[{doc_id}] Layer-1 abstraction: anchor tokens = {unique[:12]}.")
        trace.append(f"[{doc_id}] Layer-2 structure: infer likely topic facets from sentence boundaries and key phrases.")
        trace.append(f"[{doc_id}] Layer-3 reasoning: propose internal hypotheses consistent with the strongest sentence fragments.")
        # Add extra depth lines
        for d in range(4, depth):
            trace.append(f"[{doc_id}] Layer-{d} inference: refine hypotheses by cross-checking internal co-occurrences.")
        return trace[:depth]

    def process_document(self, doc_id: str, text: str) -> DocArtifact:
        doc_vec = self.embedder.embed(text)
        local_state = self._local_hyper_state(doc_vec)
        summary, keyclaims = self._summarize_and_claims(text)
        reasoning_trace = self._reason_local(text, doc_id, depth=self.layers if self.layers >= 4 else 4)

        return DocArtifact(
            doc_id=doc_id,
            text=text,
            embedding=doc_vec,
            local_state=local_state,
            summary=summary,
            keyclaims=keyclaims,
            reasoning_trace=reasoning_trace,
        )

    def _softmax(self, x: np.ndarray) -> np.ndarray:
        x = x / (np.max(x) + 1e-12)
        ex = np.exp(x / max(self.temperature, 1e-6))
        return ex / (np.sum(ex) + 1e-12)

    def fuse_set(self, artifacts: List[DocArtifact]) -> Dict[str, Any]:
        """
        Returns a fused “global reasoning” payload.
        """
        if not artifacts:
            return {"global_summary": "", "global_keyclaims": [], "fused_state": None}

        # embeddings matrix
        E = np.stack([a.embedding for a in artifacts], axis=0)  # [N, D]
        N, D = E.shape

        # similarity matrix
        S = np.zeros((N, N), dtype=np.float32)
        for i in range(N):
            for j in range(N):
                S[i, j] = cosine(E[i], E[j])

        # entanglement-like coupling: emphasize mutual support.
        # For each doc i, compute coupling distribution over others:
        #   w_i = softmax(coupling * S_i) where diagonal handled.
        S_adj = S.copy()
        np.fill_diagonal(S_adj, -1e6)  # discourage self
        W = np.zeros_like(S_adj)
        for i in range(N):
            W[i] = self._softmax(self.coupling * S_adj[i])

        # Global amplitude update:
        # psi_global = sum_i (alpha_i * psi_i) + sum_{i!=j} beta_{ij} * (psi_i ⊙ conj(psi_j))_phase
        # We approximate by:
        # - alpha_i from overall support (row sum of S)
        # - pair coupling from W
        support = S.sum(axis=1)  # [N]
        alpha = self._softmax(support)

        psi_real = np.zeros((D,), dtype=np.float32)
        psi_imag = np.zeros((D,), dtype=np.float32)

        # Prepare layer-gated fusion
        layer_gates = artifacts[0].local_state.layer_gates  # shared
        fused_meaning = np.zeros((D,), dtype=np.float32)

        for i, a in enumerate(artifacts):
            # local contribution
            psi_real += float(alpha[i]) * a.local_state.psi_real
            psi_imag += float(alpha[i]) * a.local_state.psi_imag
            fused_meaning += float(alpha[i]) * a.local_state.meaning_vector

        # Entanglement coupling term (toy)
        # Use weighted outer-ish mixing via similarity:
        # global_meaning += Σ_i Σ_j W[i,j] * E[i] * phase(E[j]) projected
        phase_term = np.cos(2.0 * math.pi * E)  # [N, D]
        for i in range(N):
            for j in range(N):
                if i == j:
                    continue
                wij = float(W[i, j])
                fused_meaning += wij * (E[i] * phase_term[j]).astype(np.float32)

        # Layer-gated “deep meaning” (toy)
        # Create progressively transformed meanings as "layers"
        deep_mean = np.zeros((D,), dtype=np.float32)
        for l in range(self.layers):
            gate = float(layer_gates[l])
            # layer transform: alternating nonlinearity and normalization-like scaling
            if l % 2 == 0:
                transformed = np.tanh(fused_meaning * (1.0 + 0.35 * l))
            else:
                transformed = np.sin(fused_meaning * (0.7 + 0.2 * l))
            # gate + accumulate
            deep_mean += gate * transformed.astype(np.float32)

        fused_state = HyperState(
            psi_real=psi_real,
            psi_imag=psi_imag,
            meaning_vector=deep_mean,
            layer_gates=layer_gates,
        )

        # Global textual fusion (heuristic)
        # Pick keyclaims that appear in the most semantically similar docs.
        # Here: select from top summaries by support.
        idx_sorted = list(np.argsort(-support))
        global_summary = " ".join([artifacts[i].summary for i in idx_sorted[: min(3, N)] if artifacts[i].summary])

        # Consolidate claims: keep unique-ish by hashing normalized string
        claim_bank: Dict[str, int] = {}
        claim_text: Dict[str, str] = {}
        for a in artifacts:
            for c in a.keyclaims:
                cc = re.sub(r"\s+", " ", c.strip().lower())
                if not cc:
                    continue
                key = str(_stable_hash(cc))
                claim_text[key] = c if key not in claim_text else claim_text[key]
                claim_bank[key] = claim_bank.get(key, 0) + 1

        # top claims by frequency
        top_keys = sorted(claim_bank.keys(), key=lambda k: claim_bank[k], reverse=True)[:7]
        global_keyclaims = [claim_text[k] for k in top_keys]

        return {
            "global_summary": global_summary,
            "global_keyclaims": global_keyclaims,
            "fused_state": fused_state,
            "support_scores": {art.doc_id: float(support[i]) for i, art in enumerate(artifacts)},
            "similarity_matrix": S,
        }


# -----------------------------
# Concurrent multi-document reasoning orchestration
# -----------------------------

async def _process_one(engine: QuantumFusionEngine, doc_id: str, text: str) -> DocArtifact:
    # Simulate asynchronous “simultaneous” reasoning.
    # In real usage, you might call an LLM here.
    await asyncio.sleep(0)  # yield
    return engine.process_document(doc_id, text)


async def multi_document_reason(
    docs: List[Tuple[str, str]],
    layers: int = 6,
    embed_dim: int = 256,
) -> Dict[str, Any]:
    """
    Orchestrate dense contextual understanding across many documents simultaneously.

    Args:
        docs: list of (doc_id, text)
    Returns:
        fused payload (global summary, claims, fused state, etc.)
    """
    embedder = DenseEmbedder(dim=embed_dim, seed=123, ngram=3)
    engine = QuantumFusionEngine(embedder=embedder, layers=layers)

    # Process documents concurrently
    tasks = [asyncio.create_task(_process_one(engine, doc_id, text)) for doc_id, text in docs]
    artifacts = await asyncio.gather(*tasks)

    # Fuse across documents
    fused = engine.fuse_set(list(artifacts))

    # Assemble a compact “reasoning packet” suitable for game logic.
    reasoning_packet = {
        "documents": [
            {
                "doc_id": a.doc_id,
                "summary": a.summary,
                "keyclaims": a.keyclaims,
                "reasoning_trace": a.reasoning_trace[: min(8, len(a.reasoning_trace))],
            }
            for a in artifacts
        ],
        "global": {
            "global_summary": fused["global_summary"],
            "global_keyclaims": fused["global_keyclaims"],
            "support_scores": fused["support_scores"],
        },
        "hyper": {
            "layer_gates": fused["fused_state"].layer_gates.tolist(),
            # store small slice to keep payload small
            "meaning_vector_head": fused["fused_state"].meaning_vector[:16].tolist(),
        },
    }
    return reasoning_packet


# -----------------------------
# Example usage (remove in production)
# -----------------------------

if __name__ == "__main__":
    # Quick demo with 3 docs
    example_docs = [
        ("docA", "Quantum cognition links perception to probability-like internal states. Reasoning refines hypotheses through constraint satisfaction."),
        ("docB", "Dense context means multiple signals interact: entities, relations, and latent intents. Multi-document comprehension aligns meanings via similarity and coupling."),
        ("docC", "Reasoning across documents simultaneously improves robustness. Entanglement-like fusion increases agreement while preserving phase-structured nuance."),
    ]

    result = asyncio.run(multi_document_reason(example_docs, layers=6, embed_dim=256))
    print("=== GLOBAL SUMMARY ===")
    print(result["global"]["global_summary"])
    print("\n=== GLOBAL KEY CLAIMS ===")
    for c in result["global"]["global_keyclaims"]:
        print("-", c)
    print("\n=== LAYER GATES ===")
    print(result["hyper"]["layer_gates"])
