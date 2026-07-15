"""
llm_crossref.py

Concept: Cross-reference an LLM across chunks of data and/or code within
one document/script.

Goal:
- Split a document into chunks
- Build an embedding index per chunk
- For each chunk, retrieve top-K related chunks (and optionally relevant lines)
- Extract “claims” (e.g., definitions, function names, variables, references)
- Create a bidirectional cross-reference graph
- Optionally “resolve” references by finding the most consistent target chunks

Notes:
- This file is written to be framework-agnostic for embeddings/LLMs.
- It includes:
  1) Chunker
  2) Lightweight embedding-based retrieval interface
  3) CrossRef graph builder
  4) “Reference resolver” (claim->target)
  5) Optional JSON export

You can plug in:
- A real embedding function (OpenAI, sentence-transformers, etc.)
- A real LLM function for claim extraction and reference resolution
"""

from __future__ import annotations

import re
import json
import math
import hashlib
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Callable, Optional, Any


# -----------------------------
# Types
# -----------------------------

@dataclass
class Chunk:
    id: str
    start: int
    end: int
    text: str
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Reference:
    source_chunk_id: str
    target_chunk_id: str
    kind: str                # e.g., "mentions", "defines", "calls", "refers_to"
    evidence: str           # short snippet
    confidence: float


@dataclass
class CrossRefGraph:
    chunks: Dict[str, Chunk]
    edges: List[Reference] = field(default_factory=list)

    def to_adjacency(self) -> Dict[str, List[Dict[str, Any]]]:
        adj: Dict[str, List[Dict[str, Any]]] = {}
        for e in self.edges:
            adj.setdefault(e.source_chunk_id, []).append({
                "target": e.target_chunk_id,
                "kind": e.kind,
                "confidence": e.confidence,
                "evidence": e.evidence
            })
        return adj


# -----------------------------
# Chunking
# -----------------------------

class Chunker:
    """
    Chunking strategy:
    - Prefer "natural boundaries" for code (blank lines, indentation changes)
    - For general text: paragraph boundaries
    - Fallback: fixed window with overlap
    """

    def __init__(self, chunk_size_chars: int = 2400, overlap_chars: int = 300):
        self.chunk_size_chars = chunk_size_chars
        self.overlap_chars = overlap_chars

    def chunk_text(self, doc: str, doc_meta: Optional[Dict[str, Any]] = None) -> List[Chunk]:
        doc_meta = doc_meta or {}
        # Heuristic: split on blank lines first
        parts = re.split(r"\n\s*\n", doc)
        parts = [p.strip() for p in parts if p.strip()]

        chunks: List[Chunk] = []
        cur: List[str] = []
        cur_len = 0
        start_idx = 0

        # To approximate offsets, we'll rebuild progressively
        cursor = 0
        offsets: List[Tuple[int, int, str]] = []
        # Build offsets for each part
        for p in parts:
            idx = doc.find(p, cursor)
            if idx < 0:
                continue
            offsets.append((idx, idx + len(p), p))
            cursor = idx + len(p)

        # Greedy pack parts into chunk_size
        for (s, e, p) in offsets:
            add_len = len(p) + (2 if cur else 0)
            if cur and (cur_len + add_len) > self.chunk_size_chars:
                text = "\n\n".join(cur)
                chunk_id = self._make_id(doc_meta.get("source", "doc"), s, e, text)
                chunks.append(Chunk(
                    id=chunk_id,
                    start=start_idx,
                    end=offsets[len(chunks) + len(cur) - 1][1] if offsets else e,
                    text=text,
                    meta={**doc_meta}
                ))
                # overlap by character trimming from end
                if self.overlap_chars > 0:
                    tail = text[-self.overlap_chars:]
                    cur = [tail]
                    cur_len = len(tail)
                    # recompute start_idx approximate
                    start_idx = e - len(tail)
                else:
                    cur = []
                    cur_len = 0
                    start_idx = s
            if not cur:
                start_idx = s
            cur.append(p)
            cur_len += add_len

        if cur:
            # best-effort compute end
            end = offsets[-1][1] if offsets else (start_idx + sum(len(x) for x in cur))
            text = "\n\n".join(cur)
            chunk_id = self._make_id(doc_meta.get("source", "doc"), start_idx, end, text)
            chunks.append(Chunk(
                id=chunk_id,
                start=start_idx,
                end=end,
                text=text,
                meta={**doc_meta}
            ))

        return chunks

    @staticmethod
    def _make_id(source: str, start: int, end: int, text: str) -> str:
        h = hashlib.sha256()
        h.update(source.encode("utf-8"))
        h.update(str(start).encode("utf-8"))
        h.update(str(end).encode("utf-8"))
        h.update(text.encode("utf-8"))
        return h.hexdigest()[:16]


# -----------------------------
# Embeddings & retrieval
# -----------------------------

class EmbeddingFunction:
    """
    Plug-in interface for embeddings.
    Must return a list[float] vector for a string.
    """
    def embed(self, text: str) -> List[float]:
        raise NotImplementedError


class SimpleHashEmbedding(EmbeddingFunction):
    """
    Tiny fallback embedding to keep this file runnable.
    Not semantically meaningful, but demonstrates the full flow.
    Replace with a real embedding model for quality.
    """

    def __init__(self, dim: int = 384, seed: int = 1337):
        self.dim = dim
        self.seed = seed

    def embed(self, text: str) -> List[float]:
        v = [0.0] * self.dim
        # bag-of-hashed-ngrams
        tokens = re.findall(r"[a-zA-Z_]\w+|[\d]+", text.lower())
        for t in tokens[:4096]:
            h = int(hashlib.md5((t + str(self.seed)).encode("utf-8")).hexdigest(), 16)
            idx = h % self.dim
            v[idx] += 1.0
        # normalize
        norm = math.sqrt(sum(x*x for x in v)) or 1.0
        return [x / norm for x in v]


def cosine_sim(a: List[float], b: List[float]) -> float:
    return sum(x*y for x, y in zip(a, b))


def retrieve_top_k(
    query_emb: List[float],
    chunk_embs: List[List[float]],
    k: int = 5
) -> List[int]:
    scored = [(i, cosine_sim(query_emb, e)) for i, e in enumerate(chunk_embs)]
    scored.sort(key=lambda x: x[1], reverse=True)
    return [i for i, _ in scored[:k]]


# -----------------------------
# Claim extraction (lightweight)
# -----------------------------

@dataclass
class Claim:
    claim_id: str
    text: str
    kind: str               # "definition", "function", "variable", "call", "reference"
    symbol: Optional[str]  # canonical symbol extracted
    chunk_id: str


class ClaimExtractor:
    """
    Heuristic extractor for code-like artifacts and textual references.
    Replace/augment with an LLM extractor if you want.
    """

    def extract(self, chunk: Chunk) -> List[Claim]:
        txt = chunk.text

        claims: List[Claim] = []
        # Code-ish:
        # - function defs: def name(
        for m in re.finditer(r"^\s*def\s+([A-Za-z_]\w*)\s*\(", txt, flags=re.M):
            sym = m.group(1)
            claims.append(self._mk(chunk, m.group(0), "function", sym))

        # - class defs: class Name(
        for m in re.finditer(r"^\s*class\s+([A-Za-z_]\w*)\b", txt, flags=re.M):
            sym = m.group(1)
            claims.append(self._mk(chunk, m.group(0), "definition", sym))

        # - simple assignments: name =
        for m in re.finditer(r"^\s*([A-Za-z_]\w*)\s*=\s*[^=].*$", txt, flags=re.M):
            sym = m.group(1)
            claims.append(self._mk(chunk, m.group(0), "variable", sym))

        # - references/calls: foo(...) or foo.
        for m in re.finditer(r"\b([A-Za-z_]\w*)\s*(\(|\.)", txt):
            sym = m.group(1)
            # avoid claiming it's definition by filtering common words
            if sym.lower() not in {"def", "class", "return", "if", "for", "while", "with", "try", "except"}:
                claims.append(self._mk(chunk, m.group(0), "reference", sym))

        # Text-ish:
        # - "As described in <X>" patterns
        for m in re.finditer(r"\bAs described in\s+([A-Za-z_]\w*)\b", txt):
            sym = m.group(1)
            claims.append(self._mk(chunk, m.group(0), "reference", sym))

        # Deduplicate by (kind,symbol,chunk_id)
        seen = set()
        unique: List[Claim] = []
        for c in claims:
            key = (c.kind, c.symbol, c.chunk_id, c.text)
            if key in seen:
                continue
            seen.add(key)
            unique.append(c)
        return unique

    @staticmethod
    def _mk(chunk: Chunk, text: str, kind: str, symbol: Optional[str]) -> Claim:
        h = hashlib.sha256()
        h.update(chunk.id.encode("utf-8"))
        h.update(kind.encode("utf-8"))
        if symbol:
            h.update(symbol.encode("utf-8"))
        h.update(text.encode("utf-8"))
        return Claim(
            claim_id=h.hexdigest()[:16],
            text=text.strip(),
            kind=kind,
            symbol=symbol,
            chunk_id=chunk.id
        )


# -----------------------------
# Cross-reference graph building
# -----------------------------

class CrossRefBuilder:
    """
    Build a cross-reference graph using:
    - embedding similarity (semantic-ish)
    - symbol/claim alignment (hard-ish)
    - optional evidence snippets
    """

    def __init__(
        self,
        embedding_fn: EmbeddingFunction,
        claim_extractor: Optional[ClaimExtractor] = None,
        retrieval_k: int = 5,
        min_symbol_conf: float = 0.75
    ):
        self.embedding_fn = embedding_fn
        self.claim_extractor = claim_extractor or ClaimExtractor()
        self.retrieval_k = retrieval_k
        self.min_symbol_conf = min_symbol_conf

    def build(self, doc: str, doc_meta: Optional[Dict[str, Any]] = None) -> CrossRefGraph:
        chunker = Chunker()
        chunks = chunker.chunk_text(doc, doc_meta=doc_meta)

        # Embed chunks
        chunk_embs = [self.embedding_fn.embed(c.text) for c in chunks]
        chunk_by_id = {c.id: c for c in chunks}

        # Extract claims per chunk
        claims_by_chunk: Dict[str, List[Claim]] = {}
        all_claims: List[Claim] = []
        for c, emb in zip(chunks, chunk_embs):
            cl = self.claim_extractor.extract(c)
            claims_by_chunk[c.id] = cl
            all_claims.extend(cl)

        # Index symbols to chunks (for linking references to definitions)
        symbol_defs: Dict[str, List[str]] = {}  # symbol -> [chunk_id]
        for cl in all_claims:
            if cl.symbol and cl.kind in {"function", "definition", "variable"}:
                symbol_defs.setdefault(cl.symbol, []).append(cl.chunk_id)

        # Build edges
        edges: List[Reference] = []
        for i, src in enumerate(chunks):
            q_emb = chunk_embs[i]
            top_idxs = retrieve_top_k(q_emb, chunk_embs, k=min(self.retrieval_k, len(chunks)))
            candidate_chunk_ids = [chunks[j].id for j in top_idxs if chunks[j].id != src.id]

            # 1) Similarity edges: "mentions"/"context"
            for j in top_idxs:
                if chunks[j].id == src.id:
                    continue
                # confidence from embedding similarity
                conf = cosine_sim(q_emb, chunk_embs[j])
                edges.append(Reference(
                    source_chunk_id=src.id,
                    target_chunk_id=chunks[j].id,
                    kind="mentions",
                    evidence=self._evidence_snippet(src.text, chunks[j].text),
                    confidence=float(max(0.0, min(1.0, (conf + 1.0) / 2.0)))  # map roughly to [0,1]
                ))

            # 2) Symbol alignment edges: stronger when a symbol appears to reference something defined elsewhere
            src_claims = claims_by_chunk[src.id]
            for c in src_claims:
                if not c.symbol:
                    continue
                # If the symbol is referenced here, link to defining chunks (if any)
                defs = symbol_defs.get(c.symbol, [])
                for def_chunk_id in defs:
                    if def_chunk_id == src.id:
                        continue
                    edges.append(Reference(
                        source_chunk_id=src.id,
                        target_chunk_id=def_chunk_id,
                        kind="refers_to" if c.kind == "reference" else "mentions",
                        evidence=c.text[:120],
                        confidence=float(self.min_symbol_conf + 0.2)  # symbol match bias
                    ))

        # De-duplicate edges by (src,target,kind,evidence hash)
        dedup: Dict[Tuple[str, str, str, str], Reference] = {}
        for e in edges:
            ev = (e.evidence or "")[:80]
            key = (e.source_chunk_id, e.target_chunk_id, e.kind, ev)
            # keep max confidence
            if key not in dedup or e.confidence > dedup[key].confidence:
                dedup[key] = e

        return CrossRefGraph(chunks=chunk_by_id, edges=list(dedup.values()))

    @staticmethod
    def _evidence_snippet(a: str, b: str, max_len: int = 160) -> str:
        # Keep it simple: find a shared symbol-ish token.
        tokens_a = set(re.findall(r"[A-Za-z_]\w*", a))
        tokens_b = set(re.findall(r"[A-Za-z_]\w*", b))
        common = list(tokens_a.intersection(tokens_b))
        common = [t for t in common if t.lower() not in {"def", "class", "return"}]
        if common:
            sym = sorted(common, key=len)[0]
            # show a window around first occurrence in a
            idx = a.find(sym)
            if idx >= 0:
                lo = max(0, idx - 40)
                hi = min(len(a), idx + 80)
                snip = a[lo:hi].replace("\n", " ")
                return snip[:max_len]
        return (a[:max_len].replace("\n", " "))


# -----------------------------
# “Resolution” (optional)
# -----------------------------

class ReferenceResolver:
    """
    Resolve which target is the best match for each symbol reference.
    This is where you would plug in an LLM for deeper reasoning.
    """

    def __init__(self, graph: CrossRefGraph):
        self.graph = graph

    def resolve_symbols(self) -> Dict[str, Dict[str, Any]]:
        """
        Output:
        {
          "<source_chunk_id>": {
             "<symbol>": {"best_target": "...", "confidence": 0.91, "evidence": "..."}
          }
        }
        """
        # Collect candidate refers_to edges
        out: Dict[str, Dict[str, Any]] = {}
        for e in self.graph.edges:
            if e.kind != "refers_to":
                continue
            # naive symbol extraction from evidence (first token)
            sym = None
            m = re.search(r"\b([A-Za-z_]\w*)\b", e.evidence or "")
            if m:
                sym = m.group(1)
            if not sym:
                continue

            out.setdefault(e.source_chunk_id, {})
            cur = out[e.source_chunk_id].get(sym)
            if (cur is None) or (e.confidence > cur["confidence"]):
                out[e.source_chunk_id][sym] = {
                    "best_target": e.target_chunk_id,
                    "confidence": e.confidence,
                    "evidence": e.evidence
                }
        return out


# -----------------------------
# High-level runner
# -----------------------------

def cross_reference_document(
    doc: str,
    doc_meta: Optional[Dict[str, Any]] = None,
    embedding_fn: Optional[EmbeddingFunction] = None,
    retrieval_k: int = 5
) -> Dict[str, Any]:
    embedding_fn = embedding_fn or SimpleHashEmbedding(dim=384)
    builder = CrossRefBuilder(
        embedding_fn=embedding_fn,
        retrieval_k=retrieval_k
    )
    graph = builder.build(doc, doc_meta=doc_meta)

    resolver = ReferenceResolver(graph)
    resolved = resolver.resolve_symbols()

    return {
        "doc_meta": doc_meta or {},
        "chunks": [
            {"id": c.id, "start": c.start, "end": c.end, "text_preview": c.text[:200]}
            for c in graph.chunks.values()
        ],
        "crossref_adjacency": graph.to_adjacency(),
        "resolved_symbols": resolved
    }


# -----------------------------
# CLI / Example usage
# -----------------------------

if __name__ == "__main__":
    sample = r"""
def alpha(x):
    return x * 2

def beta(y):
    # beta references alpha
    z = alpha(y)
    return z + 1

result = beta(10)

As described in alpha, multiplication is used.
"""
    result = cross_reference_document(sample, doc_meta={"source": "sample"})
    print(json.dumps(result, indent=2))
