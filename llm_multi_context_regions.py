"""
llm_multi_context_regions.py

Concept: an LLM-style orchestrator that
- processes ONLY text data
- partitions the text space into multi-context "regions"
- runs multiple subprocess workers on those regions
- merges partial results back into a final response

No external embeddings, no files, no non-text inputs required.
(You can plug in your own local "LLM call" function if desired.)

Run:
  python llm_multi_context_regions.py
"""

from __future__ import annotations

import re
import os
import sys
import json
import math
import time
import random
import hashlib
import traceback
from dataclasses import dataclass, asdict
from multiprocessing import Pool, cpu_count
from typing import List, Dict, Tuple, Any, Optional


# -----------------------------
# Text-only utilities
# -----------------------------

def normalize_text(s: str) -> str:
    s = s.replace("\u00A0", " ").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def split_into_chunks(text: str, chunk_size: int = 900, overlap: int = 150) -> List[str]:
    """
    Pure text splitting.
    chunk_size/overlap are in characters to keep it simple and deterministic.
    """
    text = normalize_text(text)
    if not text:
        return []

    chunks = []
    i = 0
    while i < len(text):
        j = min(len(text), i + chunk_size)
        chunk = text[i:j]
        chunks.append(chunk)
        if j >= len(text):
            break
        i = max(0, j - overlap)
    return chunks


def fingerprint(text: str, salt: str = "") -> str:
    h = hashlib.sha256()
    h.update(salt.encode("utf-8"))
    h.update(text.encode("utf-8"))
    return h.hexdigest()


# -----------------------------
# Region modeling (multi-context)
# -----------------------------

@dataclass
class Region:
    region_id: str
    doc_id: str
    region_index: int
    text: str
    # Optional "signals" computed purely from text
    signals: Dict[str, Any]


def extract_signals(text: str) -> Dict[str, Any]:
    """
    Lightweight lexical signals. Still "text-only".
    """
    tokens = re.findall(r"[A-Za-z0-9']+", text.lower())
    if not tokens:
        return {"token_count": 0, "term_freq": {}, "has_questions": False, "has_citations": False}

    term_freq: Dict[str, int] = {}
    for t in tokens:
        term_freq[t] = term_freq.get(t, 0) + 1

    has_questions = "?" in text or any(t in tokens for t in ["how", "why", "what", "when", "where", "can", "could", "should"])
    has_citations = any(re.search(r"\b\d{4}\b", t) for t in tokens) or "[" in text or "]" in text

    return {
        "token_count": len(tokens),
        "has_questions": has_questions,
        "has_citations": has_citations,
        "top_terms": sorted(term_freq.items(), key=lambda kv: kv[1], reverse=True)[:10],
    }


def build_regions_from_documents(documents: List[Dict[str, str]],
                                 chunk_size: int = 900,
                                 overlap: int = 150) -> List[Region]:
    """
    documents: [{"doc_id": "...", "text": "..."}]
    Returns regions (chunk slices) across multiple docs.
    """
    regions: List[Region] = []
    for d in documents:
        doc_id = d.get("doc_id", "doc")
        text = d.get("text", "")
        chunks = split_into_chunks(text, chunk_size=chunk_size, overlap=overlap)
        for idx, ch in enumerate(chunks):
            region_id = f"{doc_id}:r{idx}"
            regions.append(
                Region(
                    region_id=region_id,
                    doc_id=doc_id,
                    region_index=idx,
                    text=ch,
                    signals=extract_signals(ch),
                )
            )
    return regions


# -----------------------------
# Querying: text-only retrieval into region subsets
# -----------------------------

def tokenize(s: str) -> List[str]:
    return re.findall(r"[A-Za-z0-9']+", s.lower())


def query_similarity(query: str, region_text: str) -> float:
    """
    Very simple lexical overlap score.
    No embeddings: still "text-only".
    """
    q = tokenize(query)
    r = tokenize(region_text)
    if not q or not r:
        return 0.0

    rq = set(q)
    rr = set(r)
    if not rq or not rr:
        return 0.0

    overlap = len(rq & rr)
    # Normalize by query size to favor query coverage
    return overlap / max(1, len(rq))


def select_region_subset(regions: List[Region], query: str, top_k: int = 8) -> List[Region]:
    scored = []
    for reg in regions:
        score = query_similarity(query, reg.text)
        # Boost if region appears "question-like"
        if reg.signals.get("has_questions"):
            score *= 1.15
        scored.append((score, reg))
    scored.sort(key=lambda x: x[0], reverse=True)

    # Keep only regions with non-trivial similarity to avoid garbage
    filtered = [pair for pair in scored if pair[0] > 0]
    if not filtered:
        filtered = scored[:max(1, min(top_k, len(scored)))]
    else:
        filtered = filtered[:top_k]

    return [r for _, r in filtered]


# -----------------------------
# "LLM" worker: subprocess
# -----------------------------

def worker_summarize(args: Dict[str, Any]) -> Dict[str, Any]:
    """
    Subprocess worker that "analyzes" a region of text and produces a partial answer.
    Replace summarize_local() with a real LLM call if you want.
    """
    try:
        region_text = args["region_text"]
        query = args["query"]
        region_id = args["region_id"]
        doc_id = args["doc_id"]

        partial = summarize_local(query=query, region_text=region_text)
        return {
            "region_id": region_id,
            "doc_id": doc_id,
            "partial": partial,
            "meta": {"ok": True}
        }
    except Exception as e:
        return {
            "region_id": args.get("region_id", "unknown"),
            "doc_id": args.get("doc_id", "unknown"),
            "partial": "",
            "meta": {"ok": False, "error": str(e), "trace": traceback.format_exc()}
        }


def summarize_local(query: str, region_text: str) -> str:
    """
    A deterministic "LLM-like" text-only summarizer:
    - extracts sentences containing query terms
    - otherwise returns the first few sentences (text-only heuristic)
    """
    text = normalize_text(region_text)
    if not text:
        return ""

    # Split into sentences
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    q_terms = set(tokenize(query))
    if not q_terms:
        # fallback: short beginning
        return " ".join(sentences[:3])[:600]

    # Score sentences by term overlap
    scored = []
    for s in sentences:
        s_tokens = set(tokenize(s))
        overlap = len(q_terms & s_tokens)
        scored.append((overlap, s))

    scored.sort(key=lambda x: x[0], reverse=True)
    best = [s for ov, s in scored if ov > 0][:3]
    if not best:
        best = sentences[:3]

    return " ".join(best)[:900]


# -----------------------------
# Merge: combine multi-context results
# -----------------------------

def merge_partials(query: str, partials: List[str]) -> str:
    """
    Text-only merge strategy:
    - removes near-duplicates
    - orders by "coverage" heuristic
    """
    def uniq_keep_order(items: List[str]) -> List[str]:
        seen = set()
        out = []
        for it in items:
            h = fingerprint(it, salt="merge")
            if h in seen or not it.strip():
                continue
            seen.add(h)
            out.append(it)
        return out

    partials = uniq_keep_order(partials)

    q_terms = set(tokenize(query))
    def coverage_score(s: str) -> float:
        st = set(tokenize(s))
        return len(q_terms & st) / max(1, len(q_terms))

    partials.sort(key=coverage_score, reverse=True)
    chosen = partials[:8]

    # Compose final response
    header = f"Final (multi-context merge) for query: {query}\n"
    body = "\n\n".join([f"[Context {i+1}]\n{p}" for i, p in enumerate(chosen)])
    return header + body


# -----------------------------
# Orchestrator
# -----------------------------

@dataclass
class OrchestratorConfig:
    chunk_size: int = 900
    overlap: int = 150
    top_k_regions: int = 8
    num_workers: int = max(1, cpu_count() - 1)


class MultiContextLLMOrchestrator:
    def __init__(self, cfg: OrchestratorConfig | None = None):
        self.cfg = cfg or OrchestratorConfig()

    def answer(self, query: str, documents: List[Dict[str, str]]) -> Dict[str, Any]:
        """
        documents: list of {"doc_id": "...", "text": "..."} only text.
        """
        t0 = time.time()
        query = normalize_text(query)

        regions = build_regions_from_documents(
            documents=documents,
            chunk_size=self.cfg.chunk_size,
            overlap=self.cfg.overlap,
        )

        subset = select_region_subset(regions, query=query, top_k=self.cfg.top_k_regions)

        # Spawn subprocess workers on selected regions
        tasks = [{
            "region_id": r.region_id,
            "doc_id": r.doc_id,
            "query": query,
            "region_text": r.text
        } for r in subset]

        # Use multiprocessing Pool for subprocess-based parallel region processing
        with Pool(processes=self.cfg.num_workers) as pool:
            results = pool.map(worker_summarize, tasks)

        ok_partials = [r["partial"] for r in results if r.get("meta", {}).get("ok")]
        final_text = merge_partials(query=query, partials=ok_partials)

        dt = time.time() - t0
        return {
            "query": query,
            "final": final_text,
            "stats": {
                "documents": len(documents),
                "regions_total": len(regions),
                "regions_selected": len(subset),
                "workers": self.cfg.num_workers,
                "elapsed_sec": round(dt, 4)
            },
            "partials": results
        }


# -----------------------------
# Demo
# -----------------------------

def _demo():
    docs = [
        {
            "doc_id": "A",
            "text": (
                "Quantum cognition explores how thoughts behave like probabilities in mental space. "
                "In text processing systems, multi-context regions help disambiguate meaning across documents. "
                "This design partitions input into overlapping chunks to preserve local context. "
                "A retrieval stage scores region overlap with a query, then subprocess workers summarize each region."
            )
        },
        {
            "doc_id": "B",
            "text": (
                "When building LLM-like pipelines without embeddings, lexical similarity can still select relevant chunks. "
                "A merge strategy can remove near duplicates and order partials by query term coverage. "
                "The result is a final answer assembled from multiple contexts."
            )
        }
    ]

    query = "How do multi-context regions and subprocess workers work with text-only inputs?"

    orch = MultiContextLLMOrchestrator(
        OrchestratorConfig(chunk_size=650, overlap=120, top_k_regions=6, num_workers=2)
    )

    out = orch.answer(query=query, documents=docs)

    print(json.dumps({
        "stats": out["stats"],
        "final_preview": out["final"][:900] + ("..." if len(out["final"]) > 900 else ""),
        "selected_partials": [
            {"region_id": p["region_id"], "ok": p["meta"]["ok"], "partial_preview": p["partial"][:120]}
            for p in out["partials"]
        ]
    }, indent=2))


if __name__ == "__main__":
    _demo()
