# llm_cross_reference_multivdb.py
"""
Concept:
An LLM "cross-references" across multiple vector databases (VDBs), where each
stored document is treated as a single top-level chunk that internally contains
multiple sub-chunks. The system:
  1) Retrieves candidate documents from each VDB using embeddings.
  2) For each retrieved document, it expands into sub-chunks (logical spans).
  3) It embeds and scores sub-chunks against the query, then cross-references
     relevant sub-chunks across ALL VDBs.
  4) It produces an aggregated, citation-aware answer/context for the LLM.

This file is a working skeleton you can adapt to your actual vector DB SDKs.

Design goals (game/quantum flavored, but practical):
- Every retrieved "document" is a single chunk with hidden sub-structure.
- Embeddings are used to reference/sub-select within that sub-structure.
- Cross-VDB referencing is done via unified scoring and evidence fusion.
"""

from __future__ import annotations

import os
import json
import math
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple, Iterable

# --- You can swap this to your embedding provider ---
# Example using OpenAI embeddings:
try:
    from openai import OpenAI
except Exception:
    OpenAI = None


# -----------------------------
# Core data structures
# -----------------------------

@dataclass
class SubChunk:
    doc_id: str
    vdb_name: str
    sub_id: int
    text: str
    # optional cached embedding
    embedding: Optional[List[float]] = None

@dataclass
class DocumentChunk:
    doc_id: str
    vdb_name: str
    text: str
    # A document is treated as "single chunk containing multiple sub-chunks"
    sub_spans: List[Tuple[int, int]]  # (start_char, end_char)
    embedding: Optional[List[float]] = None

@dataclass
class RetrievedEvidence:
    vdb_name: str
    doc_id: str
    sub_id: int
    text: str
    score: float
    # For citation / traceability
    metadata: Dict[str, Any]


# -----------------------------
# Utility: text splitting into "sub chunks"
# -----------------------------

def make_sub_spans(text: str, *,
                    max_chars: int = 600,
                    overlap: int = 100) -> List[Tuple[int, int]]:
    """
    Convert a document into multiple sub spans (no magical feel; pure segmentation).
    Treat the *document* as one stored chunk, but we can later sub-select spans.
    """
    spans: List[Tuple[int, int]] = []
    if not text:
        return spans

    n = len(text)
    i = 0
    while i < n:
        j = min(n, i + max_chars)
        spans.append((i, j))
        if j >= n:
            break
        i = max(0, j - overlap)
    return spans

def extract_sub_text(text: str, span: Tuple[int, int]) -> str:
    s, e = span
    return text[s:e].strip()


# -----------------------------
# Embedding + similarity
# -----------------------------

def cosine_similarity(a: List[float], b: List[float]) -> float:
    # normalized cosine (safe for small vectors)
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))

class Embedder:
    """
    Wrapper over an embedding model.
    Replace this with your embedding backend.
    """
    def __init__(self, model: str, api_key: Optional[str] = None):
        if OpenAI is None:
            raise RuntimeError("openai package not available. Install openai or replace Embedder.")
        self.client = OpenAI(api_key=api_key or os.getenv("OPENAI_API_KEY"))
        self.model = model

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if not texts:
            return []
        resp = self.client.embeddings.create(
            model=self.model,
            input=texts
        )
        return [d.embedding for d in resp.data]

    def embed_text(self, text: str) -> List[float]:
        return self.embed_texts([text])[0]


# -----------------------------
# Abstract vector DB interface
# -----------------------------

class VectorDB:
    """
    You must implement retrieve_similar_documents(query_embedding, k).
    It should return candidate documents (single chunks) from that VDB.
    """
    def __init__(self, name: str):
        self.name = name

    def retrieve_similar_documents(self,
                                   query_embedding: List[float],
                                   k: int) -> List[DocumentChunk]:
        raise NotImplementedError

    # Optional helper if your DB can do server-side sub chunking.
    # We keep it client-side to match your requirement.
    # def get_document_text(self, doc_id: str) -> str:
    #     ...


# -----------------------------
# Example in-memory VDB (for demo)
# -----------------------------

class InMemoryVectorDB(VectorDB):
    """
    Demo-only: stores documents and their embeddings in memory.
    """
    def __init__(self, name: str, embedder: Embedder, docs: Dict[str, str]):
        super().__init__(name=name)
        self.embedder = embedder
        self.docs: Dict[str, str] = docs

        # Precompute document embeddings
        self.doc_embeddings: Dict[str, List[float]] = {}
        for doc_id, text in docs.items():
            self.doc_embeddings[doc_id] = self.embedder.embed_text(text)

    def retrieve_similar_documents(self,
                                   query_embedding: List[float],
                                   k: int) -> List[DocumentChunk]:
        scored: List[Tuple[float, str]] = []
        for doc_id, emb in self.doc_embeddings.items():
            s = cosine_similarity(query_embedding, emb)
            scored.append((s, doc_id))
        scored.sort(reverse=True, key=lambda x: x[0])
        top = scored[:k]

        results: List[DocumentChunk] = []
        for score, doc_id in top:
            text = self.docs[doc_id]
            spans = make_sub_spans(text)
            results.append(DocumentChunk(
                doc_id=doc_id,
                vdb_name=self.name,
                text=text,
                sub_spans=spans,
                embedding=None  # can store if you want
            ))
        return results


# -----------------------------
# Evidence extraction / cross-referencing
# -----------------------------

def embed_subchunks(embedder: Embedder,
                     doc: DocumentChunk,
                     limit_subchunks: Optional[int] = None) -> List[SubChunk]:
    sub_texts: List[str] = []
    spans = doc.sub_spans
    if limit_subchunks is not None:
        spans = spans[:limit_subchunks]

    subs: List[SubChunk] = []
    for sub_id, span in enumerate(spans):
        sub_text = extract_sub_text(doc.text, span)
        if not sub_text:
            continue
        sub_texts.append(sub_text)
        subs.append(SubChunk(
            doc_id=doc.doc_id,
            vdb_name=doc.vdb_name,
            sub_id=sub_id,
            text=sub_text,
            embedding=None
        ))

    if not subs:
        return []
    embs = embedder.embed_texts(sub_texts)
    for i, e in enumerate(embs):
        subs[i].embedding = e
    return subs

def select_evidence_for_query(embedder: Embedder,
                               query_embedding: List[float],
                               doc: DocumentChunk,
                               sub_k: int) -> List[RetrievedEvidence]:
    """
    Treat each retrieved document as a single chunk, but score internal sub-chunks.
    """
    subs = embed_subchunks(embedder, doc)
    if not subs:
        return []

    scored: List[Tuple[float, SubChunk]] = []
    for s in subs:
        if s.embedding is None:
            continue
        score = cosine_similarity(query_embedding, s.embedding)
        scored.append((score, s))
    scored.sort(reverse=True, key=lambda x: x[0])

    chosen = scored[:sub_k]
    evidences: List[RetrievedEvidence] = []
    for score, s in chosen:
        evidences.append(RetrievedEvidence(
            vdb_name=s.vdb_name,
            doc_id=s.doc_id,
            sub_id=s.sub_id,
            text=s.text,
            score=score,
            metadata={
                "sub_id": s.sub_id,
                "doc_id": s.doc_id,
                "vdb_name": s.vdb_name
            }
        ))
    return evidences

def fuse_evidence_across_vdb(evidence_lists: List[List[RetrievedEvidence]],
                              *,
                              top_k: int = 12,
                              score_temp: float = 8.0) -> List[RetrievedEvidence]:
    """
    Evidence fusion:
    - Concatenate evidence from all VDBs
    - Apply softmax-like temperature boosting then take top_k
    (stable, traceable ranking)
    """
    all_e: List[RetrievedEvidence] = []
    for lst in evidence_lists:
        all_e.extend(lst)

    if not all_e:
        return []

    # Convert scores to a probability distribution for a "quantum-like" fusion flavor.
    # (But mathematically it's just softmax weighting.)
    scores = [e.score for e in all_e]
    max_s = max(scores)
    exps = [math.exp((s - max_s) * score_temp) for s in scores]
    denom = sum(exps) if exps else 1.0

    # Reweight score as "expected relevance mass"
    fused: List[Tuple[float, RetrievedEvidence]] = []
    for e, w in zip(all_e, exps):
        fused_score = (w / denom) * (e.score)
        fused.append((fused_score, e))

    fused.sort(reverse=True, key=lambda x: x[0])
    return [e for _, e in fused[:top_k]]

def format_context_for_llm(query: str, evidences: List[RetrievedEvidence]) -> str:
    """
    Create a compact context block with citations.
    """
    lines = []
    lines.append("CROSS-REFERENCED EVIDENCE (by embeddings + sub-chunk scoring):")
    lines.append(f"Query: {query}")
    lines.append("")
    for i, e in enumerate(evidences, start=1):
        # Keep it concise; truncate if needed (optional)
        snippet = e.text
        if len(snippet) > 700:
            snippet = snippet[:700] + "…"
        lines.append(f"[{i}] ({e.vdb_name} | doc:{e.doc_id} | sub:{e.sub_id} | score:{e.score:.4f})")
        lines.append(snippet)
        lines.append("")
    return "\n".join(lines)


# -----------------------------
# LLM caller (stub)
# -----------------------------

class LLM:
    """
    Replace with your chat completion provider.
    """
    def __init__(self, model: str):
        self.model = model

    def generate(self, system: str, user: str) -> str:
        # Stub: replace with real API calls.
        # For example: OpenAI chat.completions.create(...)
        return json.dumps({
            "model": self.model,
            "system": system,
            "user": user,
            "note": "LLM integration stub — connect your provider here."
        }, indent=2)


# -----------------------------
# End-to-end pipeline
# -----------------------------

def cross_reference_pipeline(
    query: str,
    *,
    vdbs: List[VectorDB],
    embedder: Embedder,
    llm: LLM,
    doc_k: int = 4,
    sub_k: int = 3,
    evidence_top_k: int = 12,
) -> str:
    """
    Main orchestration:
      1) embed query
      2) retrieve similar documents from each VDB
      3) for each retrieved document, embed sub-chunks and select top sub_k
      4) fuse evidence across VDBs
      5) feed fused evidence to the LLM
    """
    query_embedding = embedder.embed_text(query)

    all_evidence_lists: List[List[RetrievedEvidence]] = []
    for vdb in vdbs:
        docs = vdb.retrieve_similar_documents(query_embedding, k=doc_k)
        # Each retrieved doc: single chunk that contains multiple sub chunks
        evidence_for_vdb: List[RetrievedEvidence] = []
        for doc in docs:
            evidences = select_evidence_for_query(
                embedder=embedder,
                query_embedding=query_embedding,
                doc=doc,
                sub_k=sub_k
            )
            evidence_for_vdb.extend(evidences)
        all_evidence_lists.append(evidence_for_vdb)

    fused = fuse_evidence_across_vdb(all_evidence_lists, top_k=evidence_top_k)

    context = format_context_for_llm(query, fused)

    system = (
        "You are a precise cross-referential assistant. "
        "Use the provided evidence snippets to answer the user's query. "
        "If evidence conflicts, mention it. Prefer higher-scored evidence. "
        "Include citations like (vdb_name, doc_id, sub_id) when you reference details."
    )
    user = (
        f"{context}\n\n"
        "Now answer:\n"
        f"{query}\n"
    )

    return llm.generate(system=system, user=user)


# -----------------------------
# Example usage
# -----------------------------

def main():
    """
    Minimal runnable demo with in-memory "vector DBs".
    Replace with real vector DB implementations for production.
    """
    # 1) Create an embedder (requires OPENAI_API_KEY and openai package)
    embed_model = os.getenv("EMBED_MODEL", "text-embedding-3-small")
    if OpenAI is None:
        raise SystemExit("Install `openai` and set OPENAI_API_KEY (or replace Embedder).")
    embedder = Embedder(model=embed_model)

    # 2) Mock documents across two separate VDBs
    docs_a = {
        "A1": "Quantum cognition connects decision-making to interference-like reasoning. "
              "We can model belief states as amplitudes and normalize evidence by likelihood.",
        "A2": "Vector databases store embeddings for retrieval. Sub-chunk evidence selection can improve grounding "
              "when the top document is too broad.",
    }
    docs_b = {
        "B7": "Cross referencing across corpora can be achieved by shared embeddings and fusion strategies. "
              "When multiple sources agree, confidence increases.",
        "B8": "Softmax fusion across evidence improves robustness against noisy retrieval scores.",
    }

    vdbs = [
        InMemoryVectorDB("vdb_alpha", embedder=embedder, docs=docs_a),
        InMemoryVectorDB("vdb_beta", embedder=embedder, docs=docs_b),
    ]

    llm = LLM(model="your-llm-model")

    query = "How does cross-referencing evidence across multiple vector databases work using embeddings?"

    out = cross_reference_pipeline(
        query,
        vdbs=vdbs,
        embedder=embedder,
        llm=llm,
        doc_k=2,
        sub_k=2,
        evidence_top_k=6
    )
    print(out)

if __name__ == "__main__":
    main()
