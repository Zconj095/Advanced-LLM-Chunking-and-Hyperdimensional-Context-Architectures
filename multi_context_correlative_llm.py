# multi_context_correlative_llm.py
"""
A toy "LLM" concept implemented as a Python simulation:
- Correlation processing across multiple contexts
- Joint reasoning across multiple documents
- Cross-domain simultaneous inference (mixture + correlation + gating)
- "Transpile/assemble" style: we build a semantic state from token streams,
  then compute cross-context correlations, then update a hyperstate.

This is NOT a real LLM. It’s a research-style scaffold that demonstrates
the architecture idea using vector spaces and correlation operators.

Run:
    python multi_context_correlative_llm.py

Dependencies:
    pip install numpy
"""

from __future__ import annotations
import math
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

# -----------------------------
# Utilities: stable math
# -----------------------------

def softmax(x: np.ndarray, axis: int = -1, temperature: float = 1.0) -> np.ndarray:
    x = x / max(1e-9, temperature)
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)

def l2norm(v: np.ndarray, axis: int = -1, eps: float = 1e-9) -> np.ndarray:
    return v / (np.linalg.norm(v, axis=axis, keepdims=True) + eps)

# -----------------------------
# Embedding / "token" encoding
# -----------------------------

def char_ngram_hash(s: str, n: int = 3) -> int:
    # deterministic hash from character n-grams
    if len(s) < n:
        s = (s + " " * (n - len(s)))[:n]
    return sum((ord(c) * (i + 1)) for i, c in enumerate(s[:n])) % 2_147_483_647

def embed_text(text: str, dim: int, seed: int = 7) -> np.ndarray:
    """
    Map text -> vector using character n-gram hashing.
    This makes the scaffold deterministic, fast, and domain-agnostic.
    """
    v = np.zeros((dim,), dtype=np.float32)
    text = text.strip().lower()
    if not text:
        return v

    # Build a few n-grams
    for n in (2, 3, 4):
        for i in range(max(1, len(text) - n + 1)):
            ng = text[i : i + n]
            h = char_ngram_hash(ng + f"|{n}|{seed}")
            idx = h % dim
            sign = 1.0 if (h // dim) % 2 == 0 else -1.0
            # frequency weighting
            v[idx] += sign * (1.0 + 0.1 * math.log(1.0 + i + 1))

    return l2norm(v)

# -----------------------------
# Core model concept
# -----------------------------

@dataclass
class ContextDoc:
    doc_id: str
    domain: str
    text: str

@dataclass
class Query:
    user_id: str
    text: str

class MultiContextCorrelativeLLM:
    """
    Conceptual architecture:
    - Encode each document and the query into a shared "hypersemantic" space.
    - Create context tokens as a sequence of chunk embeddings.
    - Compute correlation matrices across:
        (query tokens) x (doc tokens) across multiple docs
        and also across documents (doc-doc correlation).
    - Use domain-aware gating (mixture of experts per domain).
    - Update a "hyperstate" that mixes evidence from all domains simultaneously.
    - Decode into an answer embedding and then synthesize a short response.
    """

    def __init__(
        self,
        dim: int = 256,
        token_chunk: int = 80,
        n_chunks_max: int = 8,
        seed: int = 7,
    ):
        self.dim = dim
        self.token_chunk = token_chunk
        self.n_chunks_max = n_chunks_max
        self.seed = seed

        # Learned-ish parameters (fixed random for the scaffold)
        rng = np.random.default_rng(seed)
        # Domain expert vectors (gating anchors)
        self.domain_anchors: Dict[str, np.ndarray] = {}
        # Correlation projection
        self.Wq = rng.normal(0, 0.3, size=(dim, dim)).astype(np.float32)
        self.Wk = rng.normal(0, 0.3, size=(dim, dim)).astype(np.float32)
        self.Wv = rng.normal(0, 0.3, size=(dim, dim)).astype(np.float32)
        # Hyperstate update gates
        self.Wg = rng.normal(0, 0.3, size=(dim, dim)).astype(np.float32)
        self.b_g = rng.normal(0, 0.1, size=(dim,)).astype(np.float32)

        # Output projection
        self.Wo = rng.normal(0, 0.25, size=(dim, dim)).astype(np.float32)

    def _get_domain_anchor(self, domain: str) -> np.ndarray:
        if domain not in self.domain_anchors:
            anchor = np.zeros((self.dim,), dtype=np.float32)
            # anchor is deterministic by domain string
            anchor[:] = embed_text(domain, self.dim, seed=self.seed + 17)
            self.domain_anchors[domain] = l2norm(anchor)
        return self.domain_anchors[domain]

    def _chunk_text(self, text: str) -> List[str]:
        text = text.strip()
        if not text:
            return [""]

        chunks: List[str] = []
        i = 0
        while i < len(text) and len(chunks) < self.n_chunks_max:
            chunks.append(text[i : i + self.token_chunk])
            i += self.token_chunk
        if not chunks:
            chunks = [text]
        return chunks

    def encode_query(self, query: Query) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns:
          q_tokens: (Tq, dim)
          q_global: (dim,)
        """
        chunks = self._chunk_text(query.text)
        q_tokens = np.stack([embed_text(c, self.dim, seed=self.seed + 3) for c in chunks], axis=0)
        q_tokens = l2norm(q_tokens, axis=-1)
        q_global = l2norm(embed_text(query.text, self.dim, seed=self.seed + 5), axis=-1)
        return q_tokens.astype(np.float32), q_global.astype(np.float32)

    def encode_doc(self, doc: ContextDoc) -> Tuple[np.ndarray, np.ndarray]:
        """
        Returns:
          d_tokens: (Td, dim)
          d_global: (dim,)
        """
        chunks = self._chunk_text(doc.text)
        d_tokens = np.stack([embed_text(c, self.dim, seed=self.seed + 11) for c in chunks], axis=0)
        d_tokens = l2norm(d_tokens, axis=-1)
        d_global = l2norm(embed_text(doc.text, self.dim, seed=self.seed + 13), axis=-1)
        return d_tokens.astype(np.float32), d_global.astype(np.float32)

    def _correlation_attention(
        self,
        q_tokens: np.ndarray,    # (Tq, dim)
        d_tokens: np.ndarray,    # (Td, dim)
        domain_anchor: np.ndarray # (dim,)
        ) -> np.ndarray:
        """
        Compute correlation-based aggregation:
          - project q and d into Q/K/V
          - attention weights from correlations
          - domain-aware scaling via anchor

        Output:
          context_vector: (dim,)
        """
        Q = q_tokens @ self.Wq
        K = d_tokens @ self.Wk
        V = d_tokens @ self.Wv

        # correlation logits: (Tq, Td)
        logits = (Q @ K.T) / math.sqrt(self.dim)

        # Domain-aware bias: align mean query to domain anchor
        # "domain relevance" scalar per query
        q_mean = l2norm(q_tokens.mean(axis=0, keepdims=False), axis=-1)
        domain_rel = float(np.dot(q_mean, domain_anchor))  # [-1,1]
        logits = logits + (0.75 * domain_rel)

        # Normalize across Td for each q token, then aggregate over q
        attn_q = softmax(logits, axis=-1, temperature=0.9)  # (Tq, Td)
        # aggregate for each q token: (Tq, dim)
        per_q = attn_q @ V
        # now correlate across q tokens into a single vector
        per_q_mean = per_q.mean(axis=0, keepdims=False)

        return l2norm(per_q_mean, axis=-1)

    def _doc_doc_correlation_gate(
        self,
        doc_globals: np.ndarray,     # (Nd, dim)
        domains: List[str],
        q_global: np.ndarray        # (dim,)
    ) -> np.ndarray:
        """
        Compute a doc-doc correlation-inspired gating:
        g_d = softmax( sim(doc_d, q) + corr(doc_d, other_docs) * beta )

        Returns:
          gates: (Nd,)
        """
        Nd = doc_globals.shape[0]
        # sim to query
        sim_to_q = doc_globals @ q_global  # (Nd,)

        # doc-doc correlation strength: how each doc correlates with the set
        # using mean similarity to others (centered).
        mean_doc = doc_globals.mean(axis=0, keepdims=True)
        centered = doc_globals - mean_doc
        corr_strength = np.einsum("nd,md->nm", centered, centered).mean(axis=1)  # (Nd,)
        corr_strength = corr_strength / (np.linalg.norm(centered, axis=1) + 1e-9)

        # domain-aware normalization
        domain_weight = np.zeros((Nd,), dtype=np.float32)
        for i, dom in enumerate(domains):
            anchor = self._get_domain_anchor(dom)
            domain_weight[i] = float(np.dot(doc_globals[i], anchor))  # alignment

        beta = 0.35
        gamma = 0.25
        scores = sim_to_q + beta * corr_strength + gamma * domain_weight
        gates = softmax(scores, axis=0, temperature=0.8).astype(np.float32)
        return gates

    def infer(
        self,
        query: Query,
        docs: List[ContextDoc],
        top_k_domains: Optional[int] = None
    ) -> Dict[str, object]:
        """
        Multi-document, multi-domain simultaneous correlation reasoning.

        Returns:
          dict with gates, selected evidence vectors, and generated "answer text".
        """
        # Encode query
        q_tokens, q_global = self.encode_query(query)

        # Encode docs
        d_tokens_list = []
        d_globals = []
        domains = []
        for doc in docs:
            d_tokens, d_global = self.encode_doc(doc)
            d_tokens_list.append(d_tokens)
            d_globals.append(d_global)
            domains.append(doc.domain)
        doc_globals = np.stack(d_globals, axis=0).astype(np.float32)
        d_tokens_list = [x.astype(np.float32) for x in d_tokens_list]

        # Optional domain selection
        if top_k_domains is not None and top_k_domains < len(set(domains)):
            # Keep docs from the most relevant domains via query alignment
            domain_scores: Dict[str, float] = {}
            for dom in set(domains):
                anchor = self._get_domain_anchor(dom)
                domain_scores[dom] = float(np.dot(anchor, q_global))
            ranked = sorted(domain_scores.items(), key=lambda kv: kv[1], reverse=True)
            keep = set([dom for dom, _ in ranked[:top_k_domains]])

            filtered = [(docs[i], d_tokens_list[i], d_globals[i], domains[i]) for i in range(len(docs)) if domains[i] in keep]
            docs = [t[0] for t in filtered]
            d_tokens_list = [t[1] for t in filtered]
            doc_globals = np.stack([t[2] for t in filtered], axis=0).astype(np.float32)
            domains = [t[3] for t in filtered]

        # Gate docs using doc-doc + query coupling
        gates = self._doc_doc_correlation_gate(doc_globals, domains, q_global)  # (Nd,)

        # For each doc, compute correlation-aggregated context vector
        evidence_vectors = []
        for i, doc in enumerate(docs):
            domain_anchor = self._get_domain_anchor(doc.domain)
            ctx_vec = self._correlation_attention(
                q_tokens=q_tokens,
                d_tokens=d_tokens_list[i],
                domain_anchor=domain_anchor
            )
            # Apply doc gate "weighting"
            evidence_vectors.append((gates[i] * ctx_vec).astype(np.float32))
        evidence_vectors = np.stack(evidence_vectors, axis=0)  # (Nd, dim)

        # Hyperstate update: combine evidence with a gated nonlinearity
        evidence_sum = evidence_vectors.sum(axis=0)  # (dim,)
        hyper_pre = (self.Wg @ evidence_sum.reshape(-1, 1)).reshape(-1) + self.b_g
        hyper_state = l2norm(np.tanh(hyper_pre), axis=-1)

        # Produce an "answer embedding"
        ans_embed = l2norm(self.Wo @ hyper_state, axis=-1)

        # Synthesize a compact response label from dominant domain + evidence strength
        # (toy "decoder": picks salient domain and formats it)
        dom_idx = int(np.argmax(gates)) if len(gates) else 0
        dom_best = domains[dom_idx] if domains else "general"
        strength = float(np.max(gates)) if len(gates) else 0.0

        response = (
            f"Correlative synthesis across {len(docs)} docs / ~{len(set(domains))} domains: "
            f"primary evidence domain ≈ '{dom_best}' (gate={strength:.3f}). "
            f"Joint hyperstate assembled; cross-context correlation reasoning applied."
        )

        return {
            "query": query.text,
            "domains": domains,
            "doc_gates": gates.tolist(),
            "hyper_state_norm": float(np.linalg.norm(hyper_state)),
            "answer_embedding_preview": ans_embed[:10].tolist(),
            "response": response,
        }


# -----------------------------
# Demo / Example usage
# -----------------------------

if __name__ == "__main__":
    model = MultiContextCorrelativeLLM(dim=256)

    query = Query(
        user_id="u1",
        text="How do different systems correlate over multiple contexts, and how can reasoning combine evidence from several domains at once?"
    )

    docs = [
        ContextDoc(
            doc_id="d1",
            domain="cognition",
            text="Human reasoning combines multiple pieces of evidence across contexts, weighting them by relevance and coherence."
        ),
        ContextDoc(
            doc_id="d2",
            domain="nlp",
            text="Transformers correlate token representations; attention computes similarity between query and key vectors and aggregates value vectors."
        ),
        ContextDoc(
            doc_id="d3",
            domain="systems",
            text="Multi-domain inference can be treated as a mixture of expert signals gated by global compatibility with the current goal."
        ),
        ContextDoc(
            doc_id="d4",
            domain="math",
            text="Correlation and bilinear similarity can be used to score relationships; gating can be derived from normalized scores and softmax mixtures."
        ),
    ]

    out = model.infer(query, docs, top_k_domains=None)
    print(out["response"])
    print("\nDoc gates:")
    for doc, g in zip(docs, out["doc_gates"]):
        print(f"  - {doc.doc_id} [{doc.domain}]: {g:.4f}")
