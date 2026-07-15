# document_synthesis_llm.py
"""
Concept demo: "An LLM doing natural language synthesis across an entire document full of only text"

What this file does (no external magical APIs required):
1) Reads a text-only document from disk.
2) Splits it into semantically coherent chunks (simple heuristics).
3) "Synthesizes" each chunk into a summary + key claims (local placeholder).
4) Merges chunk-level synthesis into a document-level synthesis (local placeholder).
5) Produces:
   - Overall summary
   - Section-like synthesized bullets
   - Key themes
   - Open questions

How to wire to a real LLM:
- Replace `llm_synthesize_chunk` and `llm_merge_synthesis` with calls to your model.
"""

from __future__ import annotations

import re
import math
from dataclasses import dataclass
from typing import List, Dict, Tuple, Iterable


# -----------------------------
# Data structures
# -----------------------------

@dataclass
class Chunk:
    idx: int
    text: str
    token_est: int


@dataclass
class ChunkSynthesis:
    idx: int
    summary: str
    key_claims: List[str]


@dataclass
class DocumentSynthesis:
    overall_summary: str
    synthesized_bullets: List[str]
    key_themes: List[str]
    open_questions: List[str]


# -----------------------------
# Utilities
# -----------------------------

def estimate_tokens(text: str) -> int:
    # Rough heuristic: ~4 characters per token (English-ish).
    # Good enough for chunk sizing in a local demo.
    return max(1, int(len(text) / 4))


def normalize_whitespace(s: str) -> str:
    s = s.replace("\u00a0", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_into_sentences(text: str) -> List[str]:
    # Minimal sentence splitter; keeps it robust for plain text.
    # You can swap this for nltk in real usage.
    text = normalize_whitespace(text)
    # Split on sentence end punctuation followed by whitespace/cap
    parts = re.split(r'(?<=[.!?])\s+(?=[A-Z“"(\[])', text)
    if len(parts) == 1:
        # fallback: split by periods
        parts = re.split(r'(?<=\.)\s+', text)
    return [p.strip() for p in parts if p.strip()]


def chunk_text(text: str, max_tokens: int = 900, overlap_sents: int = 1) -> List[Chunk]:
    """
    Chunk by sentences so we preserve local coherence.
    overlap_sents provides a small context carryover between adjacent chunks.
    """
    sents = split_into_sentences(text)
    chunks: List[Chunk] = []

    buf: List[str] = []
    buf_tokens = 0
    idx = 0

    def flush():
        nonlocal idx, buf, buf_tokens
        if not buf:
            return
        chunk_text_ = " ".join(buf).strip()
        chunks.append(Chunk(idx=idx, text=chunk_text_, token_est=buf_tokens))
        idx += 1
        buf = []
        buf_tokens = 0

    i = 0
    while i < len(sents):
        s = sents[i]
        t = estimate_tokens(s)
        # If adding sentence exceeds budget, flush first
        if buf and (buf_tokens + t) > max_tokens:
            flush()
            # overlap
            if overlap_sents > 0:
                buf = sents[max(0, i - overlap_sents):i]
                buf_tokens = sum(estimate_tokens(x) for x in buf)
        buf.append(s)
        buf_tokens += t
        i += 1

    flush()
    return chunks


def read_text_file(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


# -----------------------------
# "LLM synthesis" placeholders
# -----------------------------

def extract_keywords_simple(text: str, k: int = 10) -> List[str]:
    """
    Lightweight keywords: frequency of non-stopwords.
    For real systems, use embeddings / RAKE / KeyBERT / TF-IDF.
    """
    stop = {
        "the", "and", "to", "of", "a", "in", "is", "it", "that", "for", "on", "with", "as",
        "are", "be", "by", "this", "from", "or", "at", "an", "we", "you", "i", "they",
        "but", "not", "have", "has", "will", "can", "could", "would", "should", "there",
        "their", "our", "was", "were", "so", "if", "than", "then", "about", "which", "when",
        "what", "who", "how", "why", "also", "into", "out", "up", "down", "over", "under",
    }
    words = re.findall(r"[A-Za-z][A-Za-z'-]+", text.lower())
    freq: Dict[str, int] = {}
    for w in words:
        if w in stop:
            continue
        freq[w] = freq.get(w, 0) + 1
    ranked = sorted(freq.items(), key=lambda x: (-x[1], x[0]))
    return [w for w, _ in ranked[:k]]


def llm_synthesize_chunk(chunk: Chunk) -> ChunkSynthesis:
    """
    Replace this with a real LLM call.
    The structure is designed like an LLM prompt pipeline:
      - summary of chunk
      - key claims as bullet items
    """
    # Heuristic "synthesis"
    # Summary: take first sentence + compress with last sentence.
    sents = split_into_sentences(chunk.text)
    first = sents[0] if sents else chunk.text[:160]
    last = sents[-1] if len(sents) > 1 else ""
    summary = normalize_whitespace(first)
    if last and last != first:
        summary = normalize_whitespace(summary + " ... " + last)

    # Key claims: keywords + a couple of "likely claim" stems
    keywords = extract_keywords_simple(chunk.text, k=6)
    # Turn keywords into plausible claims (still heuristic)
    key_claims = [f"Emphasizes {kw}" for kw in keywords]
    return ChunkSynthesis(idx=chunk.idx, summary=summary, key_claims=key_claims)


def llm_merge_synthesis(chunks_syn: List[ChunkSynthesis], doc_text: str) -> DocumentSynthesis:
    """
    Replace with a real LLM call that merges across chunk summaries.
    """
    # Overall summary: combine chunk summaries with a heuristic compression.
    # Pick top-N chunk summaries spaced out.
    n = len(chunks_syn)
    if n == 0:
        return DocumentSynthesis("", [], [], [])

    pick = []
    step = max(1, n // 5)
    for i in range(0, n, step):
        pick.append(chunks_syn[i].summary)
    overall_summary = normalize_whitespace(" ".join(pick))
    if len(overall_summary) > 600:
        overall_summary = overall_summary[:597] + "..."

    # Synthesized bullets: each chunk -> one bullet, but dedupe keywords-ish.
    bullets = []
    seen = set()
    for cs in chunks_syn:
        for kc in cs.key_claims[:3]:
            k = kc.lower()
            if k in seen:
                continue
            bullets.append(f"{kc} (from chunk {cs.idx})")
            seen.add(k)
    bullets = bullets[:12]

    # Key themes: aggregate keywords across doc
    themes = extract_keywords_simple(doc_text, k=10)

    # Open questions: heuristic: look for question marks / modal uncertainty
    q_sents = [s for s in split_into_sentences(doc_text) if "?" in s]
    if q_sents:
        open_questions = [normalize_whitespace(s) for s in q_sents[:6]]
    else:
        open_questions = [
            "What assumptions underpin the main claims?",
            "Which parts are evidence-based vs. speculative?",
            "What are the implications if the claims are partially wrong?"
        ]

    return DocumentSynthesis(
        overall_summary=overall_summary,
        synthesized_bullets=bullets,
        key_themes=themes,
        open_questions=open_questions
    )


# -----------------------------
# Pipeline
# -----------------------------

def synthesize_document(text: str, max_chunk_tokens: int = 900) -> DocumentSynthesis:
    chunks = chunk_text(text, max_tokens=max_chunk_tokens, overlap_sents=1)
    # Step 1: chunk syntheses
    chunk_syn = [llm_synthesize_chunk(ch) for ch in chunks]
    # Step 2: merge synthesis across all chunks
    return llm_merge_synthesis(chunk_syn, text)


def format_report(syn: DocumentSynthesis) -> str:
    lines = []
    lines.append("=== Document Synthesis Report ===")
    lines.append("")
    lines.append("Overall Summary:")
    lines.append(f"- {syn.overall_summary}")
    lines.append("")
    lines.append("Synthesized Bullets:")
    for b in syn.synthesized_bullets:
        lines.append(f"- {b}")
    lines.append("")
    lines.append("Key Themes:")
    lines.append(", ".join(syn.key_themes) if syn.key_themes else "- (none detected)")
    lines.append("")
    lines.append("Open Questions:")
    for q in syn.open_questions:
        lines.append(f"- {q}")
    return "\n".join(lines)


# -----------------------------
# CLI entry
# -----------------------------

def main():
    import argparse
    parser = argparse.ArgumentParser(description="Synthesize a text-only document via chunk->merge pipeline.")
    parser.add_argument("path", help="Path to a text file containing the document.")
    parser.add_argument("--max-chunk-tokens", type=int, default=900, help="Max tokens per chunk (approx).")
    args = parser.parse_args()

    text = read_text_file(args.path)
    syn = synthesize_document(text, max_chunk_tokens=args.max_chunk_tokens)
    print(format_report(syn))


if __name__ == "__main__":
    main()
