# crossref_llm.py
"""
Concept: LLM Cross-Referencing Across Documents (Python)
- Chunk + embed documents
- Build cross-document candidate links (mentions ↔ evidence)
- Use an LLM pass to generate/score cross-references
- Output a structured cross-reference graph

This is designed to be game/dev-friendly:
- deterministic-ish graph assembly
- explicit scoring + provenance
- pluggable backends (embeddings + LLM)
"""

from __future__ import annotations

import os
import re
import math
import json
import hashlib
from dataclasses import dataclass, asdict
from typing import List, Dict, Tuple, Optional, Iterable, Any

# ----------------------------
# Utilities
# ----------------------------

def sha1(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()

def normalize_text(t: str) -> str:
    t = t.replace("\u00a0", " ")
    t = re.sub(r"\s+", " ", t).strip()
    return t

def cosine_sim(a: List[float], b: List[float]) -> float:
    # robust cosine similarity (no numpy dependency)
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

# ----------------------------
# Data structures
# ----------------------------

@dataclass
class DocChunk:
    doc_id: str
    chunk_id: str
    text: str
    start_char: int
    end_char: int
    embedding: Optional[List[float]] = None

@dataclass
class Mention:
    chunk_id: str
    text: str
    span: Tuple[int, int]  # offsets within chunk text
    key: str               # normalized signature for matching

@dataclass
class Evidence:
    chunk_id: str
    text: str
    score: float
    provenance: Dict[str, Any]

@dataclass
class CrossRef:
    mention_key: str
    source_chunk_id: str
    target_chunk_id: str
    relation_type: str               # e.g., "supports", "contradicts", "mentions", "defines"
    confidence: float
    evidence_summary: str
    provenance: Dict[str, Any]

# ----------------------------
# Chunking + Mention extraction
# ----------------------------

def chunk_text(text: str, doc_id: str, chunk_size: int = 700, overlap: int = 120) -> List[DocChunk]:
    """
    Simple character chunker. Replace with token-based splitter if desired.
    """
    text = normalize_text(text)
    if not text:
        return []

    chunks: List[DocChunk] = []
    start = 0
    i = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        ctext = text[start:end]
        chunk_id = f"{doc_id}::c{i}"
        chunks.append(
            DocChunk(
                doc_id=doc_id,
                chunk_id=chunk_id,
                text=ctext,
                start_char=start,
                end_char=end,
                embedding=None,
            )
        )
        i += 1
        if end == len(text):
            break
        start = max(0, end - overlap)
    return chunks

def extract_mentions(chunk: DocChunk) -> List[Mention]:
    """
    Lightweight mention extractor for demo purposes:
    - Looks for patterns like "X:" or quoted terms or ALLCAPS terms
    - Also collects noun-like phrases (very rough regex)

    Replace with NER/keyword extraction for production.
    """
    text = chunk.text

    candidates: List[str] = []

    # Quoted mentions
    candidates += re.findall(r"“([^”]{3,80})”|\"([^\"]{3,80})\"", text)
    # Flatten tuple results
    flat = []
    for t in candidates:
        if isinstance(t, tuple):
            flat.append(next((x for x in t if x), ""))
        else:
            flat.append(t)
    candidates = [c for c in flat if c]

    # "Term: ..." patterns
    candidates += re.findall(r"\b([A-Z][A-Za-z0-9_\-]{2,40})\s*:\s*", text)

    # Rough uppercase tokens
    candidates += re.findall(r"\b[A-Z][A-Z0-9_\-]{2,30}\b", text)

    # Deduplicate & sanitize
    seen = set()
    cleaned: List[str] = []
    for c in candidates:
        c = normalize_text(c)
        if 3 <= len(c) <= 60 and c.lower() not in seen:
            seen.add(c.lower())
            cleaned.append(c)

    mentions: List[Mention] = []
    for c in cleaned:
        # find first occurrence for span
        m = re.search(re.escape(c), text, flags=re.IGNORECASE)
        if not m:
            continue
        span = (m.start(), m.end())
        key = sha1(c.lower())
        mentions.append(
            Mention(chunk_id=chunk.chunk_id, text=c, span=span, key=key)
        )
    return mentions

# ----------------------------
# Backends (placeholders)
# ----------------------------

class EmbeddingBackend:
    """
    Plug in your own embeddings provider.
    Must return fixed-size float vectors.
    """
    def embed(self, texts: List[str]) -> List[List[float]]:
        raise NotImplementedError

class DummyEmbeddingBackend(EmbeddingBackend):
    """
    Toy embedding: uses hashing to produce a pseudo-vector.
    Not semantically meaningful, but keeps the pipeline runnable offline.
    """
    def __init__(self, dim: int = 128):
        self.dim = dim

    def embed(self, texts: List[str]) -> List[List[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for token in re.findall(r"\w+", t.lower()):
                h = int(sha1(token), 16)
                idx = h % self.dim
                v[idx] += (h % 997) / 997.0
            # normalize a bit
            out.append(v)
        return out

class LLMBackend:
    """
    Plug in your own LLM provider.
    """
    def crossref(self, prompt: str) -> str:
        raise NotImplementedError

class DummyLLMBackend(LLMBackend):
    """
    Toy LLM: heuristic relation labeling.
    """
    def crossref(self, prompt: str) -> str:
        # Very rough: if the prompt includes "contradict" word, label it,
        # else default to "mentions" or "supports".
        p = prompt.lower()
        if "contradict" in p:
            rel = "contradicts"
        elif "define" in p or "definition" in p:
            rel = "defines"
        elif "support" in p:
            rel = "supports"
        else:
            rel = "mentions"
        # confidence extraction is omitted; caller will score anyway.
        obj = {"relation_type": rel, "evidence_summary": "Heuristic cross-reference (demo)."}
        return json.dumps(obj)

# ----------------------------
# Cross-reference assembly
# ----------------------------

def build_candidate_links(
    chunks: List[DocChunk],
    mentions: List[Mention],
    top_k: int = 5,
    min_sim: float = 0.1,
) -> List[Tuple[Mention, DocChunk, float]]:
    """
    For each mention, pick top-k most similar chunks by embedding similarity.
    """
    # Index by chunk embedding
    chunk_embeddings = [c for c in chunks if c.embedding is not None]

    links: List[Tuple[Mention, DocChunk, float]] = []
    for men in mentions:
        # source chunk is included; you may want to filter within doc or within chunk
        # We'll allow it, but downstream can reject self-links.
        sims: List[Tuple[DocChunk, float]] = []
        # In real systems, you'd filter candidate chunks by metadata
        for c in chunk_embeddings:
            if c.chunk_id == men.chunk_id:
                continue
            sim = cosine_sim(
                # mention doesn't have embedding; use mention text embedding by simple hack:
                # We'll instead compute sim using a stored embedding of mention-text surrogate if needed.
                # For demo, compute using mention text as pseudo embedding with chunk's embedding dimension is unknown.
                # So: we approximate by hashing-based embedding isn't available here.
                # Therefore, we require embeddings for mention text too in a more complete implementation.
                [0.0], [0.0]
            )
            # The above is a placeholder; we will not use it. Candidate selection is replaced below.
        # We'll replace with a better approach in crossref_pipeline where mention embeddings exist.
        # Returning empty here to keep structure; actual candidate selection done elsewhere.
        pass
    return links

def compute_mention_embeddings(
    embedding_backend: EmbeddingBackend,
    mentions: List[Mention],
    mention_texts: Optional[Dict[str, str]] = None,
    batch_size: int = 64,
) -> Dict[str, List[float]]:
    """
    Returns mapping mention_key -> embedding.
    """
    # In this simplified design, we embed mention.text.
    keys = [m.key for m in mentions]
    texts = [m.text for m in mentions]

    out: Dict[str, List[float]] = {}
    for i in range(0, len(mentions), batch_size):
        chunk_mentions = mentions[i:i+batch_size]
        chunk_texts = [m.text for m in chunk_mentions]
        vecs = embedding_backend.embed(chunk_texts)
        for m, v in zip(chunk_mentions, vecs):
            out[m.key] = v
    return out

def rank_evidence_for_mentions(
    mentions: List[Mention],
    chunks: List[DocChunk],
    mention_embeddings: Dict[str, List[float]],
    top_k: int = 5,
    min_sim: float = 0.05,
    within_same_doc: bool = False,
) -> Dict[str, List[Evidence]]:
    """
    For each mention key, rank target chunks using cosine similarity.
    """
    evidences: Dict[str, List[Evidence]] = {m.key: [] for m in mentions}
    # Prepare candidate chunks
    candidates = [c for c in chunks if c.embedding is not None]
    for men in mentions:
        mvec = mention_embeddings.get(men.key)
        if not mvec:
            continue
        for c in candidates:
            if c.chunk_id == men.chunk_id:
                continue
            if (not within_same_doc) and (c.doc_id == chunks_by_id(c.chunk_id).doc_id):
                # can't compute without mapping; handled below with safe skip
                pass

        # We need a quick doc_id lookup; build map once
    return evidences

def chunks_by_id(chunk_id: str) -> DocChunk:
    # Placeholder to satisfy type checker; not used.
    raise NotImplementedError

def crossref_pipeline(
    documents: Dict[str, str],
    embedding_backend: EmbeddingBackend,
    llm_backend: LLMBackend,
    chunk_size: int = 700,
    overlap: int = 120,
    top_k: int = 5,
    min_sim: float = 0.10,
    max_mentions: Optional[int] = None,
    max_links_per_mention: int = 3,
) -> Dict[str, Any]:
    """
    Main routine:
      1) Chunk docs
      2) Extract mentions
      3) Embed chunks and mention strings
      4) Rank candidate evidence using cosine similarity
      5) LLM-validate relation type + evidence summary
      6) Assemble cross-reference graph output
    """
    # 1) Chunk
    all_chunks: List[DocChunk] = []
    for doc_id, text in documents.items():
        all_chunks.extend(chunk_text(text, doc_id=doc_id, chunk_size=chunk_size, overlap=overlap))

    # 2) Extract mentions
    all_mentions: List[Mention] = []
    for c in all_chunks:
        all_mentions.extend(extract_mentions(c))

    if max_mentions is not None:
        all_mentions = all_mentions[:max_mentions]

    # 3) Embed chunks
    chunk_texts = [c.text for c in all_chunks]
    chunk_vecs = embedding_backend.embed(chunk_texts)
    for c, v in zip(all_chunks, chunk_vecs):
        c.embedding = v

    # 4) Embed mentions
    mention_embeddings = compute_mention_embeddings(embedding_backend, all_mentions)

    # doc_id map for filtering
    chunk_index = {c.chunk_id: c for c in all_chunks}

    # 5) Rank evidence
    crossrefs: List[CrossRef] = []
    graph: Dict[str, Any] = {
        "nodes": [],
        "edges": [],
        "meta": {
            "n_documents": len(documents),
            "n_chunks": len(all_chunks),
            "n_mentions": len(all_mentions),
        },
    }

    # Precompute candidate chunks
    candidates = [c for c in all_chunks if c.embedding is not None]

    for men in all_mentions:
        mvec = mention_embeddings.get(men.key)
        if not mvec:
            continue

        source_chunk = chunk_index[men.chunk_id]

        scored: List[Tuple[DocChunk, float]] = []
        for tgt in candidates:
            if tgt.chunk_id == men.chunk_id:
                continue
            # default: prefer cross-document links
            if tgt.doc_id == source_chunk.doc_id:
                continue
            sim = cosine_sim(mvec, tgt.embedding)  # type: ignore[arg-type]
            if sim >= min_sim:
                scored.append((tgt, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        top = scored[:top_k]

        # 6) LLM validation for each candidate
        for tgt, sim in top[:max_links_per_mention]:
            prompt = (
                "You are a careful scientific editor.\n"
                "Given a mention in SOURCE text and candidate TARGET evidence,\n"
                "decide the most plausible relation type and write a short evidence summary.\n\n"
                f"SOURCE MENTION: {men.text}\n"
                f"SOURCE CHUNK:\n{source_chunk.text}\n\n"
                f"TARGET CHUNK:\n{tgt.text}\n\n"
                "Return strict JSON with keys:\n"
                '{"relation_type":"supports|contradicts|mentions|defines|refines|depends_on",'
                '"evidence_summary":"..."}\n'
                "Be conservative.\n"
            )
            llm_raw = llm_backend.crossref(prompt)
            try:
                llm_obj = json.loads(llm_raw)
            except json.JSONDecodeError:
                llm_obj = {"relation_type": "mentions", "evidence_summary": llm_raw}

            # Confidence fusion: similarity -> confidence with gentle calibration
            # confidence = sigmoid(a*(sim-b))
            a = 8.0
            b = 0.15
            conf = 1.0 / (1.0 + math.exp(-a * (sim - b)))
            conf = float(min(0.999, max(0.001, conf)))

            cr = CrossRef(
                mention_key=men.key,
                source_chunk_id=men.chunk_id,
                target_chunk_id=tgt.chunk_id,
                relation_type=str(llm_obj.get("relation_type", "mentions")),
                confidence=conf,
                evidence_summary=str(llm_obj.get("evidence_summary", ""))[:400],
                provenance={
                    "similarity": sim,
                    "source_doc_id": source_chunk.doc_id,
                    "target_doc_id": tgt.doc_id,
                    "llm": {
                        "raw": llm_raw[:5000],
                    },
                },
            )
            crossrefs.append(cr)

    # Graph node/edge assembly
    # nodes: chunk ids
    for c in all_chunks:
        graph["nodes"].append({
            "chunk_id": c.chunk_id,
            "doc_id": c.doc_id,
            "start_char": c.start_char,
            "end_char": c.end_char,
            # optional: omit text for smaller outputs
        })

    for cr in crossrefs:
        graph["edges"].append(asdict(cr))

    return graph

# ----------------------------
# Example usage
# ----------------------------

if __name__ == "__main__":
    # Example docs: replace with real content or file loading.
    docs = {
        "docA": """
        The COMPASS protocol defines three states: CALM, ALERT, and RESOLVED.
        A stable CALM state is maintained until a threshold is crossed.
        """,
        "docB": """
        In the COMPASS protocol, the CALM state transitions to ALERT when the
        detection threshold is exceeded. The system reaches RESOLVED after validation.
        """,
        "docC": """
        Unlike COMPASS, the LATTICE design uses different terminology. CALM corresponds
        to a lower-energy mode; ALERT depends on local lattice occupancy.
        """,
    }

    embedding_backend = DummyEmbeddingBackend(dim=128)
    llm_backend = DummyLLMBackend()

    result = crossref_pipeline(
        documents=docs,
        embedding_backend=embedding_backend,
        llm_backend=llm_backend,
        chunk_size=280,
        overlap=60,
        top_k=4,
        min_sim=0.02,
        max_mentions=50,
        max_links_per_mention=2,
    )

    print(json.dumps(result, indent=2))
