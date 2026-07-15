#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Quantum-leaning LLM chunking (game/engine friendly)
- Chunking policies: semantic, token-budget, and overlap (3-in-1)
- “Hyperdimensional” projection + quantum-like amplitude weighting (simulation)
- Produces chunks with metadata for downstream retrieval/generation

No external dependencies beyond the standard library.
"""

from __future__ import annotations

import math
import re
import hashlib
from dataclasses import dataclass, asdict
from typing import List, Dict, Iterable, Tuple, Optional


# -----------------------------
# Utilities
# -----------------------------

def _stable_hash(text: str) -> int:
    """Stable hash to seed deterministic pseudo-quantum projections."""
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(h[:16], 16)


def tokenize_approx(text: str) -> List[str]:
    """
    Approx tokenization for demo purposes.
    (If you have a real tokenizer, replace this with tiktoken/transformers tokenizer.)
    """
    # Split on words and punctuation, keep non-whitespace tokens.
    return [t for t in re.findall(r"\w+|[^\s\w]", text, flags=re.UNICODE)]


def cosine_sim(a: List[float], b: List[float]) -> float:
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a)) + 1e-12
    nb = math.sqrt(sum(y*y for y in b)) + 1e-12
    return dot / (na * nb)


# -----------------------------
# "Hyperdimensional" projection
# -----------------------------

class HyperProjector:
    """
    Maps bag-of-features -> high-dimensional "hypervectors".
    Deterministic pseudo-random features via stable hashing.

    This is not quantum hardware; it's a mathematical simulation to drive chunk boundaries.
    """

    def __init__(self, dim: int = 512, temperature: float = 1.0, seed: str = "rin-leon"):
        self.dim = dim
        self.temperature = temperature
        self.seed = seed

    def _feature_vec(self, token: str) -> List[float]:
        # Each token becomes a sign pattern in R^dim (deterministic).
        # Use sin/cos hashed phase for "amplitude-like" behavior.
        base = _stable_hash(self.seed + "::" + token)
        vec = [0.0] * self.dim
        for i in range(self.dim):
            # pseudo-amplitude in [-1, 1]
            x = (base ^ (i * 0x9E3779B97F4A7C15)) & 0xFFFFFFFFFFFFFFFF
            phase = (x % 10_000) / 10_000.0
            # convert phase to signed amplitude
            amp = math.sin(2 * math.pi * phase) * math.cos(2 * math.pi * (phase / 3.0 + 0.1))
            vec[i] = amp
        # temperature controls smoothness
        if self.temperature != 1.0:
            vec = [math.tanh(v / self.temperature) for v in vec]
        return vec

    def embed_text(self, text: str, tokens: Optional[List[str]] = None) -> List[float]:
        if tokens is None:
            tokens = tokenize_approx(text)
        # Sum of token hypervectors -> normalized vector (cosine space).
        hv = [0.0] * self.dim
        for tok in tokens:
            fv = self._feature_vec(tok)
            for i in range(self.dim):
                hv[i] += fv[i]
        # Normalize
        norm = math.sqrt(sum(x*x for x in hv)) + 1e-12
        return [x / norm for x in hv]


# -----------------------------
# Data structures
# -----------------------------

@dataclass
class Chunk:
    chunk_id: str
    text: str
    token_count: int
    start_idx: int           # character offset in original text
    end_idx: int             # character offset in original text
    boundary_score: float    # how "natural" the boundary is
    policy_trace: Dict[str, float]


# -----------------------------
# Chunking engine
# -----------------------------

class QuantumChunker:
    """
    Three chunking modes combined:

    (1) Token-budget chunking (hard constraint)
    (2) Semantic drift minimization (soft constraint)
    (3) Overlap-aware boundary selection (stability for retrieval)

    Hyperdimensional "amplitudes" weigh boundary desirability:
      amplitude(t) = softmax(-|Δsemantic| / τ) * overlap_stability
    """

    def __init__(
        self,
        max_tokens: int = 300,
        overlap_tokens: int = 60,
        min_tokens: int = 80,
        dim: int = 512,
        tau: float = 0.7,
        boundary_penalty: float = 0.15,
    ):
        assert overlap_tokens < max_tokens
        assert min_tokens <= max_tokens

        self.max_tokens = max_tokens
        self.overlap_tokens = overlap_tokens
        self.min_tokens = min_tokens
        self.tau = tau
        self.boundary_penalty = boundary_penalty
        self.projector = HyperProjector(dim=dim, temperature=1.0)

    def _softmax(self, xs: List[float]) -> List[float]:
        m = max(xs) if xs else 0.0
        exps = [math.exp((x - m) / (self.tau + 1e-12)) for x in xs]
        s = sum(exps) + 1e-12
        return [e / s for e in exps]

    def _semantic_windows(
        self, tokens: List[str], token_spans: List[Tuple[int, int]], step: int
    ) -> List[List[float]]:
        """
        Build embeddings per window slice.
        window is [i:j) in token indices.
        """
        embs = []
        for (i, j) in token_spans:
            window_tokens = tokens[i:j]
            # join approx characters back by space: adequate for similarity only
            text = " ".join(window_tokens)
            embs.append(self.projector.embed_text(text, tokens=window_tokens))
        return embs

    def chunk(self, text: str) -> List[Chunk]:
        # --- Tokenization (approx) ---
        tokens = tokenize_approx(text)

        # Map token indices to character offsets (approx, best-effort)
        # We'll locate token occurrences sequentially.
        # This is approximate: for real systems, use a proper tokenizer with offsets.
        token_to_char = self._token_char_offsets(text, tokens)

        # --- Build candidate boundaries under token budget ---
        # We build tentative segments, then choose boundary points within each.
        # For simplicity: fixed-size proposals with overlap, then boundary scoring refinement.
        chunks: List[Chunk] = []
        cursor = 0
        prev_chunk_tokens: List[str] = []

        while cursor < len(tokens):
            end = min(cursor + self.max_tokens, len(tokens))
            # Ensure minimum size: if too small at tail, merge backward.
            if end - cursor < self.min_tokens and chunks:
                # Merge: extend previous chunk boundary (handled by overlap refill)
                break

            # Proposed chunk tokens
            prop_tokens = tokens[cursor:end]

            # Overlap tokens for semantic stability / retrieval
            ov = min(self.overlap_tokens, max(0, len(prop_tokens) - self.min_tokens))
            ov_tokens = prop_tokens[:ov]  # overlap region at beginning of this chunk

            # --- Semantic drift scoring for internal boundary (quantum-ish) ---
            # Consider splitting point candidates inside [cursor + min_tokens/2, end - min_tokens/4]
            # but we still return a single chunk; boundary_score indicates quality.
            internal_candidates = self._candidate_split_points(
                cursor, end, max(1, (end - cursor)//4)
            )

            best_score = -1e18
            best_boundary = end
            policy_trace = {}

            # Pre-embed "left" and "right" windows around candidate boundaries
            # to estimate Δ semantic.
            # This is a simulation; we keep it lightweight.
            for b in internal_candidates:
                left = tokens[cursor:b]
                right = tokens[b:end]
                if not left or not right:
                    continue
                embL = self.projector.embed_text(" ".join(left), tokens=left)
                embR = self.projector.embed_text(" ".join(right), tokens=right)

                drift = 1.0 - cosine_sim(embL, embR)  # larger => more drift => worse internal boundary
                # overlap stability: prefer boundaries that keep more consistent early content
                # We'll approximate by similarity between overlap region and right region.
                right_emb = embR
                if ov > 0:
                    overlap_emb = self.projector.embed_text(" ".join(ov_tokens), tokens=ov_tokens)
                    overlap_stability = cosine_sim(overlap_emb, right_emb)  # in [-1,1]
                else:
                    overlap_stability = 0.0

                # "Quantum amplitude": lower drift => higher amplitude;
                # we map drift to energy, then softmax later implicitly.
                # Use a reward for stability; penalize extreme boundaries.
                boundary_pos_pen = abs((b - cursor) - 0.5 * (end - cursor)) / (end - cursor + 1e-12)
                energy = drift + self.boundary_penalty * boundary_pos_pen
                # amplitude score (bigger better)
                # incorporate overlap stability by shifting energy
                score = -(energy) + 0.1 * overlap_stability

                if score > best_score:
                    best_score = score
                    best_boundary = b
                    policy_trace = {
                        "drift": drift,
                        "overlap_stability": overlap_stability,
                        "boundary_pos_pen": boundary_pos_pen,
                        "energy_like": energy,
                    }

            # For chunk output, we keep the entire proposal [cursor:end)
            # but report boundary_score based on best internal "natural split".
            # You can modify to actually cut at best_boundary if desired.
            out_start_char = token_to_char[cursor][0]
            out_end_char = token_to_char[end - 1][1] if end - 1 < len(token_to_char) else len(text)

            chunk_text = text[out_start_char:out_end_char]

            chunk_id_src = f"{cursor}:{end}:{best_boundary}:{best_score}:{len(text)}"
            chunk_id = hashlib.sha256(chunk_id_src.encode("utf-8")).hexdigest()[:16]

            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    text=chunk_text,
                    token_count=len(prop_tokens),
                    start_idx=out_start_char,
                    end_idx=out_end_char,
                    boundary_score=float(best_score),
                    policy_trace=policy_trace,
                )
            )

            # Advance cursor with overlap
            if end == len(tokens):
                break
            cursor = end - ov if ov > 0 else end

            prev_chunk_tokens = prop_tokens

        # Optional post-pass: merge adjacent tiny chunks
        return self._post_merge(chunks, tokens=tokens, text=text)

    def _post_merge(self, chunks: List[Chunk], tokens: List[str], text: str) -> List[Chunk]:
        if not chunks:
            return []
        merged: List[Chunk] = [chunks[0]]
        for ch in chunks[1:]:
            last = merged[-1]
            if ch.token_count < self.min_tokens * 0.75:
                # merge if overlap in char space is small but consecutive
                if ch.start_idx <= last.end_idx + 5:
                    # merge text region
                    new_text = text[last.start_idx:ch.end_idx]
                    new_token_count = len(tokenize_approx(new_text))
                    merged[-1] = Chunk(
                        chunk_id=last.chunk_id,
                        text=new_text,
                        token_count=new_token_count,
                        start_idx=last.start_idx,
                        end_idx=ch.end_idx,
                        boundary_score=min(last.boundary_score, ch.boundary_score),
                        policy_trace={**last.policy_trace, **{f"merged_{k}": v for k, v in ch.policy_trace.items()}},
                    )
                else:
                    merged.append(ch)
            else:
                merged.append(ch)
        return merged

    def _token_char_offsets(self, text: str, tokens: List[str]) -> List[Tuple[int, int]]:
        """
        Best-effort mapping token indices -> char offsets by scanning.
        For non-trivial tokenizers you should use their offsets.
        """
        offsets: List[Tuple[int, int]] = []
        i = 0
        for tok in tokens:
            # Skip whitespace
            while i < len(text) and text[i].isspace():
                i += 1
            # Find the token at/after i
            # Handle punctuation tokens too
            j = text.find(tok, i)
            if j == -1:
                # fallback: approximate by searching word boundaries
                # If token can't be found, map to current position.
                offsets.append((min(i, len(text)), min(i + len(tok), len(text))))
                i = min(i + len(tok), len(text))
            else:
                offsets.append((j, min(j + len(tok), len(text))))
                i = j + len(tok)
        return offsets

    def _candidate_split_points(self, cursor: int, end: int, min_step: int) -> List[int]:
        length = end - cursor
        # Candidate boundaries avoid edges
        lo = cursor + max(1, length // 4)
        hi = end - max(1, length // 6)
        if hi <= lo:
            return [end]
        # sample candidates
        step = max(1, min_step)
        return list(range(lo, hi, step)) + [hi]


# -----------------------------
# Demo / CLI
# -----------------------------

def main():
    sample = (
        "Neural text is not just a stream; it is a wavefunction. "
        "Chunking lets retrieval and generation reason locally, "
        "then stitch meanings together with overlap. "
        "This file simulates a quantum-ish amplitude preference for low semantic drift boundaries. "
        "Use it in a game engine where a character speaks in pulses, "
        "and the model must index those pulses precisely."
    )

    chunker = QuantumChunker(max_tokens=40, overlap_tokens=10, min_tokens=12, dim=256)
    chunks = chunker.chunk(sample)

    for i, ch in enumerate(chunks):
        d = ch.policy_trace
        print(f"\n--- Chunk {i} | id={ch.chunk_id} | tokens={ch.token_count} | score={ch.boundary_score:.4f}")
        if d:
            print("trace:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in d.items()})
        print("text:", ch.text)


if __name__ == "__main__":
    main()
