# multi_doc_quantum_llm.py
"""
Concept Demo: Multi-Document Simultaneous Q&A with Cross-Document Correlation

This file implements a practical architecture (not a real “quantum” model)
that *behaves* like a quantum/hyperdimensional correlator by:
- Ingesting multiple documents
- Segmenting and embedding them
- Retrieving relevant chunks from each document in parallel
- Correlating evidence across documents (pairwise/graph-like fusion)
- Producing answers grounded in citations from multiple documents

Run:
  python multi_doc_quantum_llm.py

Dependencies:
  pip install numpy

Notes:
  - Replace the mock LLM with your preferred provider (OpenAI/Anthropic/local).
  - Replace embeddings with a real embedding model.
"""

from __future__ import annotations
import math
import uuid
import re
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import numpy as np


# -----------------------------
# Utility: tiny text pipeline
# -----------------------------
def normalize_text(s: str) -> str:
    s = s.replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s).strip().lower()
    return s


def chunk_text(text: str, chunk_size: int = 400, overlap: int = 80) -> List[str]:
    """
    Simple character-based chunking for a lightweight demo.
    In production, use tokenizer-aware chunking.
    """
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start = end - overlap
        if start < 0:
            start = 0
        if end == len(text):
            break
    return chunks


# -----------------------------
# Embedding (mock)
# -----------------------------
def hash_embed(text: str, dim: int = 256, seed: int = 1337) -> np.ndarray:
    """
    Deterministic pseudo-embedding to keep this demo self-contained.
    Replace with real embeddings in production.
    """
    text = normalize_text(text)
    v = np.zeros(dim, dtype=np.float32)
    # hash n-grams
    for i in range(max(1, len(text) - 2)):
        tri = text[i : i + 3]
        h = (hash(tri) ^ seed) % dim
        v[h] += 1.0
    # L2 normalize
    n = float(np.linalg.norm(v) + 1e-12)
    return v / n


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


# -----------------------------
# Data structures
# -----------------------------
@dataclass
class DocChunk:
    doc_id: str
    chunk_id: str
    text: str
    embedding: np.ndarray
    start_offset: int = 0  # optional


@dataclass
class Document:
    doc_id: str
    title: str
    content: str
    chunks: List[DocChunk] = field(default_factory=list)


@dataclass
class EvidenceHit:
    doc_id: str
    chunk_id: str
    score: float
    text: str


@dataclass
class CorrelatedNode:
    """
    Represents a "correlation event" between two documents
    (or within the same document), indicating how evidence aligns.
    """
    left_doc_id: str
    right_doc_id: str
    left_chunk_id: str
    right_chunk_id: str
    weight: float
    rationale: str


# -----------------------------
# Retriever: per-doc retrieval
# -----------------------------
class MultiDocRetriever:
    def __init__(self, dim: int = 256):
        self.dim = dim

    def index_documents(
        self,
        docs: List[Document],
        chunk_size: int = 400,
        overlap: int = 80,
    ) -> List[Document]:
        for d in docs:
            chunks = chunk_text(d.content, chunk_size=chunk_size, overlap=overlap)
            indexed: List[DocChunk] = []
            offset = 0
            for i, ch in enumerate(chunks):
                emb = hash_embed(ch, dim=self.dim)
                indexed.append(
                    DocChunk(
                        doc_id=d.doc_id,
                        chunk_id=f"{d.doc_id}_c{i}",
                        text=ch,
                        embedding=emb,
                        start_offset=offset,
                    )
                )
                offset += len(ch)
            d.chunks = indexed
        return docs

    def retrieve_per_document(
        self,
        docs: List[Document],
        query: str,
        top_k: int = 4,
    ) -> Dict[str, List[EvidenceHit]]:
        q_emb = hash_embed(query, dim=self.dim)
        results: Dict[str, List[EvidenceHit]] = {}

        # "Simultaneous" in a conceptual sense: we compute all docs in one pass.
        # In production, parallelize retrieval across documents.
        for d in docs:
            scored = []
            for ch in d.chunks:
                s = cosine(q_emb, ch.embedding)
                scored.append((s, ch))
            scored.sort(key=lambda x: x[0], reverse=True)
            hits = []
            for s, ch in scored[:top_k]:
                hits.append(
                    EvidenceHit(
                        doc_id=ch.doc_id,
                        chunk_id=ch.chunk_id,
                        score=s,
                        text=ch.text,
                    )
                )
            results[d.doc_id] = hits
        return results


# -----------------------------
# Correlator: evidence fusion across docs
# -----------------------------
class EvidenceCorrelator:
    """
    Correlates evidence across document sets by:
      - Comparing the query-retrieved chunks against each other (chunk-chunk alignment)
      - Creating a weighted graph of doc-to-doc agreement
      - Producing a fused evidence plan
    """

    def __init__(self, dim: int = 256):
        self.dim = dim

    def _embed_text(self, text: str) -> np.ndarray:
        return hash_embed(text, dim=self.dim)

    def correlate(
        self,
        query: str,
        per_doc_hits: Dict[str, List[EvidenceHit]],
        max_pairs: int = 20,
        min_weight: float = 0.05,
    ) -> Tuple[List[CorrelatedNode], List[EvidenceHit]]:
        # Flatten hits
        all_hits: List[EvidenceHit] = []
        for doc_id, hits in per_doc_hits.items():
            all_hits.extend(hits)

        # Pre-embed hit texts for pairwise alignment
        hit_embs = {h.chunk_id: self._embed_text(h.text) for h in all_hits}

        # Create doc-to-doc correlation edges based on chunk alignment
        correlated: List[CorrelatedNode] = []
        pair_count = 0
        for i in range(len(all_hits)):
            for j in range(i, len(all_hits)):
                if pair_count >= max_pairs:
                    break
                a = all_hits[i]
                b = all_hits[j]
                pair_count += 1

                # Skip low-quality
                if a.score < 0.01 or b.score < 0.01:
                    continue

                # Alignment weight: semantic alignment * both retrieval strengths
                wa = a.score
                wb = b.score
                align = cosine(hit_embs[a.chunk_id], hit_embs[b.chunk_id])
                weight = align * math.sqrt(wa * wb)

                if weight < min_weight:
                    continue

                rationale = (
                    f"Chunk-to-chunk alignment suggests shared semantics "
                    f"(alignment={align:.3f}, retrieval-weight={math.sqrt(wa*wb):.3f})."
                )

                correlated.append(
                    CorrelatedNode(
                        left_doc_id=a.doc_id,
                        right_doc_id=b.doc_id,
                        left_chunk_id=a.chunk_id,
                        right_chunk_id=b.chunk_id,
                        weight=weight,
                        rationale=rationale,
                    )
                )
            if pair_count >= max_pairs:
                break

        # Fuse evidence by: base retrieval score + bonus from correlation weights
        # (This is the "hyperdimensional assembly" step in a practical form.)
        bonus: Dict[str, float] = {}
        for c in correlated:
            bonus[c.left_chunk_id] = bonus.get(c.left_chunk_id, 0.0) + c.weight
            bonus[c.right_chunk_id] = bonus.get(c.right_chunk_id, 0.0) + c.weight

        fused = all_hits[:]
        # Sort by fused score
        fused.sort(
            key=lambda h: h.score + 0.35 * bonus.get(h.chunk_id, 0.0),
            reverse=True
        )
        return correlated, fused


# -----------------------------
# Answer synthesizer (mock LLM)
# -----------------------------
class MockLLM:
    """
    Replace this with a real LLM call. This mock returns a structured explanation
    referencing the selected evidence.
    """

    def answer(
        self,
        question: str,
        query: str,
        selected_evidence: List[EvidenceHit],
        correlated: List[CorrelatedNode],
        max_citations: int = 6,
    ) -> str:
        # Build citations
        cited = selected_evidence[:max_citations]
        citations = ", ".join([f"{e.doc_id}:{e.chunk_id}" for e in cited])

        # Provide a “cross-document” response template
        doc_set = sorted({e.doc_id for e in cited})
        cross_doc_note = (
            f"Cross-document fusion used evidence from {', '.join(doc_set)} "
            f"(citations: {citations})."
        )

        # Give a lightweight synthesized response (mock)
        summary = []
        for e in cited:
            snippet = e.text
            snippet = snippet[:180].replace("\n", " ")
            summary.append(f"- From {e.doc_id} ({e.chunk_id}): {snippet}…")

        # Mention top correlations
        correlated_sorted = sorted(correlated, key=lambda c: c.weight, reverse=True)[:3]
        corr_text = []
        for c in correlated_sorted:
            corr_text.append(
                f"  * Correlation: {c.left_doc_id}:{c.left_chunk_id} ↔ {c.right_doc_id}:{c.right_chunk_id} "
                f"(weight={c.weight:.3f})"
            )

        return (
            f"Q: {question}\n"
            f"A (concept demo):\n"
            f"{cross_doc_note}\n\n"
            f"Evidence highlights:\n" + "\n".join(summary) + "\n\n"
            f"Correlation events (top):\n" + "\n".join(corr_text) + "\n\n"
            f"Answer reasoning:\n"
            f"- The system retrieved candidate facts per document, then correlated "
            f"overlapping semantics to assemble a unified explanation.\n"
            f"- Where documents agree, correlation weight boosts supporting evidence.\n"
            f"- The final answer should integrate the fused evidence that best satisfies the question.\n"
        )


# -----------------------------
# Orchestrator
# -----------------------------
class MultiDocQuantumStyleQA:
    def __init__(
        self,
        dim: int = 256,
        chunk_size: int = 400,
        overlap: int = 80,
    ):
        self.dim = dim
        self.chunk_size = chunk_size
        self.overlap = overlap

        self.retriever = MultiDocRetriever(dim=dim)
        self.correlator = EvidenceCorrelator(dim=dim)
        self.llm = MockLLM()

    def build_index(self, docs: List[Document]) -> List[Document]:
        return self.retriever.index_documents(
            docs, chunk_size=self.chunk_size, overlap=self.overlap
        )

    def answer_question(
        self,
        question: str,
        docs: List[Document],
        top_k_per_doc: int = 4,
    ) -> Dict[str, object]:
        # Step 1: per-doc retrieval (conceptually simultaneous)
        per_doc_hits = self.retriever.retrieve_per_document(
            docs=docs,
            query=question,
            top_k=top_k_per_doc,
        )

        # Step 2: cross-doc correlation / fusion
        correlated, fused_evidence = self.correlator.correlate(
            query=question,
            per_doc_hits=per_doc_hits,
        )

        # Step 3: synthesis grounded in fused evidence
        answer_text = self.llm.answer(
            question=question,
            query=question,
            selected_evidence=fused_evidence,
            correlated=correlated,
        )

        # Return a rich trace
        trace = {
            "question": question,
            "documents": [{ "doc_id": d.doc_id, "title": d.title } for d in docs],
            "per_doc_hits": {
                doc_id: [
                    {"chunk_id": h.chunk_id, "score": h.score, "text_preview": h.text[:120].replace("\n", " ")}
                    for h in hits
                ]
                for doc_id, hits in per_doc_hits.items()
            },
            "top_correlations": [
                {
                    "left": f"{c.left_doc_id}:{c.left_chunk_id}",
                    "right": f"{c.right_doc_id}:{c.right_chunk_id}",
                    "weight": c.weight,
                    "rationale": c.rationale,
                }
                for c in sorted(correlated, key=lambda x: x.weight, reverse=True)[:5]
            ],
            "fused_evidence_preview": [
                {"doc_id": h.doc_id, "chunk_id": h.chunk_id, "score": h.score}
                for h in fused_evidence[:6]
            ],
            "answer": answer_text,
        }
        return trace


# -----------------------------
# Demo
# -----------------------------
if __name__ == "__main__":
    # Example docs: two different sources about the same theme
    doc1 = Document(
        doc_id="D1",
        title="Doc A - Systems",
        content="""
        In distributed systems, consistency models define how replicas behave.
        Strong consistency guarantees that all reads reflect the most recent write.
        Eventual consistency allows temporary divergence, but ensures convergence
        when updates stop. Many systems combine both using techniques like quorum reads/writes.
        """
    )

    doc2 = Document(
        doc_id="D2",
        title="Doc B - Databases",
        content="""
        Quorum-based replication uses a subset of nodes to confirm writes.
        If a write is accepted by a quorum, then future quorums must overlap,
        allowing reasoning about data freshness. This supports strong guarantees
        in practice, though network partitions can still affect availability.
        """
    )

    doc3 = Document(
        doc_id="D3",
        title="Doc C - CAP",
        content="""
        The CAP theorem states that a distributed system cannot simultaneously guarantee
        Consistency, Availability, and Partition tolerance under network partitions.
        Eventual consistency is often chosen to improve availability.
        Strong consistency can reduce divergence but may reduce availability during partitions.
        """
    )

    qa = MultiDocQuantumStyleQA(dim=256, chunk_size=360, overlap=70)
    indexed_docs = qa.build_index([doc1, doc2, doc3])

    question = "How do quorum-based replication and CAP relate to consistency and availability?"
    result = qa.answer_question(question, indexed_docs, top_k_per_doc=3)

    # Print result answer
    print(result["answer"])
