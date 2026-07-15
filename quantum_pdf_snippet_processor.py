# quantum_pdf_snippet_processor.py
"""
Concept: "doing that for multiple snippets stored inside one PDF document"
- Reads a PDF
- Extracts multiple text snippets (configurable via simple heuristics)
- Processes each snippet with a "quantum-style" hyperdimensional transform
  (game-design flavored, but implemented with real numerics)
- Writes results to JSON

This is a runnable Python file. It does NOT include real quantum hardware;
it simulates vector-phase "superposition" transforms and hyperdimensional binding.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple

import numpy as np

# PDF text extraction
# pip install pdfplumber
import pdfplumber


# -----------------------------
# Hyperdimensional / "quantum-ish" primitives (simulated)
# -----------------------------

def stable_seed_from_text(text: str) -> int:
    # Deterministic seed from content so snippet->vector is stable
    h = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little", signed=False)


def normalize_complex(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    if n < eps:
        return v
    return v / n


def bind_hd(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Hyperdimensional binding for complex vectors:
    elementwise multiply then renormalize.
    """
    return normalize_complex(a * b)


def bundle_hd(vectors: List[np.ndarray]) -> np.ndarray:
    """
    Hyperdimensional superposition:
    sum then renormalize.
    """
    if not vectors:
        raise ValueError("No vectors to bundle.")
    s = np.sum(np.stack(vectors, axis=0), axis=0)
    return normalize_complex(s)


def phase_encode(text: str, dim: int) -> np.ndarray:
    """
    Create a complex "phase superposition" vector for a snippet.
    Each token contributes a random phase direction with deterministic seeding.
    """
    seed = stable_seed_from_text(text)
    rng = np.random.default_rng(seed)

    # Random complex phases
    phases = rng.uniform(0.0, 2 * np.pi, size=dim)
    v = np.exp(1j * phases).astype(np.complex128)

    # Light content shaping: use hashed n-grams to steer phases
    # (still deterministic, cheap, and game-design friendly)
    tokens = re.findall(r"[A-Za-z0-9]+", text.lower())
    if not tokens:
        return normalize_complex(v)

    # Mix in a few n-grams to avoid the vector being "purely random"
    grams = []
    for k in (1, 2, 3):
        for i in range(len(tokens) - k + 1):
            grams.append(" ".join(tokens[i : i + k]))
    grams = grams[: min(64, len(grams))]

    for g in grams:
        gseed = stable_seed_from_text(g)
        grng = np.random.default_rng(gseed)
        idx = grng.integers(0, dim, size=min(16, dim))
        # Apply a phase rotation on selected coordinates
        rot = np.exp(1j * grng.uniform(0.0, 2 * np.pi, size=idx.shape[0]))
        v[idx] *= rot

    return normalize_complex(v)


def quantum_hyperdim_transform(snippet: str, dim: int = 1024) -> Dict[str, object]:
    """
    A compact "fiction-to-equation" pipeline implemented as numerical steps:

    1) phase superposition: |ψ⟩ <- Enc_phase(snippet)
    2) bind with token-hypervectors (HD binding)
    3) bundle across snippet partitions (superposition/batching)
    4) output a digest-like summary usable for game logic

    Returns:
      dict with scalar "scores" and vector stats.
    """
    # Partition snippet into pseudo-"substates"
    # (split by sentences or length windows)
    parts = re.split(r"(?<=[.!?])\s+|\n+", snippet.strip())
    parts = [p.strip() for p in parts if p.strip()]
    if len(parts) == 0:
        parts = [snippet.strip()]

    # If too many parts, keep only top-ish by length for stability
    parts = sorted(parts, key=len, reverse=True)[:8]

    # Encode each part into complex hypervector
    part_vecs = [phase_encode(p, dim=dim) for p in parts]

    # Bind all parts into a single "entangled" representation (simulated)
    # Sequential binding: |E⟩ = bind(v1, bind(v2, bind(v3, ...)))
    entangled = part_vecs[0]
    for v in part_vecs[1:]:
        entangled = bind_hd(entangled, v)

    # Bundle with original snippet encoding as a "coherence anchor"
    anchor = phase_encode(snippet, dim=dim)
    rep = bundle_hd([entangled, anchor])

    # Derive game-design-friendly scalars from vector:
    # coherence = mean magnitude of correlation with itself under random mask
    rng = np.random.default_rng(stable_seed_from_text(snippet) ^ 0xA5A5A5A5)
    mask = rng.choice([0.0, 1.0], size=dim, p=[0.5, 0.5]).astype(np.float64)

    masked = rep * mask
    coherence = float(np.abs(np.vdot(rep, masked)) / (np.linalg.norm(rep) * (np.linalg.norm(masked) + 1e-12)))

    # energy = mean squared magnitude of projection onto random phase basis
    # (since magnitude should be ~1, this measures how much phase variation we created)
    basis = np.exp(1j * rng.uniform(0, 2 * np.pi, size=dim)).astype(np.complex128)
    proj = np.vdot(rep, basis)
    energy = float(np.abs(proj) ** 2 / dim)

    # "resonance signature": hash-like numeric vector digest
    # (not cryptographic; just compact features)
    real_mean = float(np.mean(rep.real))
    imag_mean = float(np.mean(rep.imag))
    phase_std = float(np.std(np.angle(rep)))

    return {
        "dim": dim,
        "coherence": coherence,
        "energy": energy,
        "feature": {
            "real_mean": real_mean,
            "imag_mean": imag_mean,
            "phase_std": phase_std,
        },
        "num_parts": len(parts),
        # keep the parts for debugging / later alignment logic
        "parts": parts,
    }


# -----------------------------
# PDF extraction of multiple snippets
# -----------------------------

@dataclass
class Snippet:
    page: int
    idx: int
    text: str

    def to_dict(self) -> Dict[str, object]:
        return {"page": self.page, "idx": self.idx, "text": self.text}


def extract_text_from_pdf(pdf_path: str) -> List[Tuple[int, str]]:
    """
    Returns list of (page_number, page_text).
    """
    pages: List[Tuple[int, str]] = []
    with pdfplumber.open(pdf_path) as pdf:
        for i, page in enumerate(pdf.pages):
            t = page.extract_text() or ""
            t = t.strip()
            pages.append((i, t))
    return pages


def chunk_into_snippets(text: str, min_chars: int = 120, max_chars: int = 800) -> List[str]:
    """
    Simple heuristic snippet chunker:
    - prefer sentence boundaries if available
    - otherwise sliding window on paragraphs/lines

    Designed for "multiple snippets inside one PDF" concept.
    """
    if not text:
        return []

    # Normalize whitespace
    text = re.sub(r"\s+", " ", text).strip()

    # Try sentence-based chunking
    sentences = re.split(r"(?<=[.!?])\s+", text)
    sentences = [s.strip() for s in sentences if s.strip()]

    chunks: List[str] = []
    buf = ""

    for s in sentences:
        if len(buf) + len(s) + 1 <= max_chars:
            buf = (buf + " " + s).strip()
        else:
            if len(buf) >= min_chars:
                chunks.append(buf.strip())
            buf = s

    if buf and len(buf) >= min_chars:
        chunks.append(buf.strip())

    # Fallback: sliding window if sentence splitting produced nothing
    if not chunks:
        chunks = []
        n = len(text)
        start = 0
        while start < n:
            end = min(n, start + max_chars)
            chunk = text[start:end].strip()
            if len(chunk) >= min_chars:
                chunks.append(chunk)
            start = end  # non-overlapping for simplicity

    return chunks


def get_all_snippets_from_pdf(pdf_path: str, min_chars: int, max_chars: int) -> List[Snippet]:
    pages = extract_text_from_pdf(pdf_path)
    all_snips: List[Snippet] = []
    for page_idx, page_text in pages:
        if not page_text:
            continue
        snips = chunk_into_snippets(page_text, min_chars=min_chars, max_chars=max_chars)
        for j, s in enumerate(snips):
            all_snips.append(Snippet(page=page_idx + 1, idx=j, text=s))
    return all_snips


# -----------------------------
# CLI + orchestrator
# -----------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Extract multiple snippets from one PDF and apply quantum/hyperdimensional transforms (simulated)."
    )
    parser.add_argument("pdf_path", help="Path to the PDF")
    parser.add_argument("--min-chars", type=int, default=120, help="Minimum snippet length (chars)")
    parser.add_argument("--max-chars", type=int, default=800, help="Maximum snippet length (chars)")
    parser.add_argument("--dim", type=int, default=1024, help="Hypervector dimension")
    parser.add_argument("--out", default="snippet_results.json", help="Output JSON path")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of snippets (0=all)")
    args = parser.parse_args()

    pdf_path = args.pdf_path
    if not os.path.exists(pdf_path):
        raise FileNotFoundError(pdf_path)

    snips = get_all_snippets_from_pdf(pdf_path, args.min_chars, args.max_chars)
    if args.limit and args.limit > 0:
        snips = snips[: args.limit]

    results = []
    for s in snips:
        transformed = quantum_hyperdim_transform(s.text, dim=args.dim)
        results.append(
            {
                "snippet": s.to_dict(),
                "transform": transformed,
            }
        )

    out_obj = {
        "pdf_path": pdf_path,
        "num_snippets": len(snips),
        "params": {
            "min_chars": args.min_chars,
            "max_chars": args.max_chars,
            "dim": args.dim,
        },
        "results": results,
    }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out_obj, f, ensure_ascii=False, indent=2)

    print(f"Done. Wrote {len(snips)} snippet results to: {args.out}")


if __name__ == "__main__":
    main()
