"""
perm_arch.py

Permutative Linguistical Architecture (PLA) across a single document (text-only).

Goal:
- Take one input document string.
- Build a "permutative linguistical architecture" by generating structured
  permutations of linguistic units (tokens/sentences/phrases), and
  then assembling them back into a document-level artifact.
- Output: only text (no metadata printing by default).

Notes:
- This is architecture scaffolding: it deterministically generates text
  variants using reproducible seeds.
- "Transpilation/assembly" here means: tokenization -> unit extraction ->
  permutation plan -> templated recomposition -> final text.

Run:
  python perm_arch.py
Edit the DOC variable to your own document.
"""

from __future__ import annotations
import re
import random
from dataclasses import dataclass
from typing import List, Tuple, Iterable, Dict


# -----------------------------
# Core linguistics utilities
# -----------------------------

_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:'[A-Za-z0-9]+)?|[^\sA-Za-z0-9]")


def split_sentences(text: str) -> List[str]:
    text = text.strip()
    if not text:
        return []
    parts = _SENT_SPLIT_RE.split(text)
    # Keep punctuation-bearing sentences as-is.
    return [p.strip() for p in parts if p.strip()]


def tokenize(text: str) -> List[str]:
    return _TOKEN_RE.findall(text)


def detokenize(tokens: List[str]) -> str:
    # Simple detokenizer for typical English-ish punctuation.
    # - Avoid spaces before punctuation
    # - Avoid spaces after opening quotes/brackets
    no_space_before = set([",", ".", "!", "?", ":", ";", ")", "]", "}", "»", "—", "–"])
    no_space_after = set(["(", "[", "{", "«", "“", "‘", "—", "–"])
    out: List[str] = []
    for i, tok in enumerate(tokens):
        if not out:
            out.append(tok)
            continue
        prev = out[-1]
        if tok in no_space_before:
            out[-1] = prev + tok
        elif prev in no_space_after:
            out[-1] = prev + tok
        else:
            # If token is an emdash-like, glue with spaces around? keep simple:
            if tok in ["—", "–"]:
                out.append(tok)
            else:
                out.append(" " + tok)
    return "".join(out)


# -----------------------------
# Permutative Linguistical Architecture
# -----------------------------

@dataclass(frozen=True)
class PLAConfig:
    # How we define "units"
    unit_mode: str = "sentence"  # "sentence" or "token"
    # How aggressively we permute
    permute_steps: int = 3
    # Determinism
    seed: int = 7
    # Assembly strategy
    glue_mode: str = "interleave"  # "shuffle", "interleave", "zipper"
    # Optional: keep a "anchor" (leading) unit fixed
    anchor_first: bool = True


def _stable_rotate(seq: List[str], k: int) -> List[str]:
    n = len(seq)
    if n == 0:
        return []
    k %= n
    return seq[k:] + seq[:k]


def _interleave(a: List[str], b: List[str]) -> List[str]:
    out: List[str] = []
    i = 0
    while i < len(a) or i < len(b):
        if i < len(a):
            out.append(a[i])
        if i < len(b):
            out.append(b[i])
        i += 1
    return out


def _zipper(parts: List[str], stride: int) -> List[str]:
    # Take elements by modulus class of index.
    # Example: stride=2 => odd-even zipper.
    if stride <= 0:
        return parts[:]
    groups = [[] for _ in range(stride)]
    for i, p in enumerate(parts):
        groups[i % stride].append(p)
    # Flatten in group order
    out: List[str] = []
    for g in groups:
        out.extend(g)
    return out


def _permute_units(units: List[str], cfg: PLAConfig, rng: random.Random) -> List[str]:
    if not units:
        return []

    n = len(units)
    if n == 1:
        return units[:]

    # Anchor-first preserves the "front" of the document.
    head: List[str] = []
    tail_units = units[:]
    if cfg.anchor_first:
        head = [tail_units[0]]
        tail_units = tail_units[1:]

    # Build a permutation plan by repeated transformations:
    # rotate, shuffle, zipper/interleave—all deterministically via rng.
    current = tail_units[:]
    for step in range(cfg.permute_steps):
        # rotate by deterministic pseudo-random offset
        k = rng.randint(0, max(0, len(current) - 1)) if current else 0
        current = _stable_rotate(current, k)

        # partial shuffle: shuffle chunks
        if len(current) >= 4:
            chunk_count = min(len(current), 3 + (step % 3))
            # Create chunk boundaries roughly evenly
            sizes = []
            remaining = len(current)
            for i in range(chunk_count):
                if i == chunk_count - 1:
                    sizes.append(remaining)
                else:
                    # bias to unevenness a bit for texture
                    take = max(1, remaining // chunk_count + rng.randint(-1, 1))
                    take = min(take, remaining - (chunk_count - i - 1))
                    sizes.append(take)
                    remaining -= take

            chunks = []
            idx = 0
            for s in sizes:
                chunks.append(current[idx: idx + s])
                idx += s

            for ch in chunks:
                rng.shuffle(ch)  # permute within chunk
            rng.shuffle(chunks)  # permute chunk order

            current = [x for ch in chunks for x in ch]
        else:
            rng.shuffle(current)

    # Assembly strategy across the final unit list
    if cfg.glue_mode == "shuffle":
        rng.shuffle(current)
    elif cfg.glue_mode == "interleave":
        # Split into two halves and interleave them
        mid = len(current) // 2
        a, b = current[:mid], current[mid:]
        current = _interleave(a, b)
    elif cfg.glue_mode == "zipper":
        stride = 2 + (cfg.permute_steps % 3)  # 2..4
        current = _zipper(current, stride=stride)

    return head + current


def assemble_document_from_units(units: List[str], cfg: PLAConfig) -> str:
    # For sentence units: join with spaces.
    # For token units: detokenize (tokens preserve punctuation).
    if cfg.unit_mode == "sentence":
        return " ".join(units).strip()
    elif cfg.unit_mode == "token":
        return detokenize(units).strip()
    else:
        # Fallback
        return " ".join(units).strip()


def permutative_linguistical_architecture(document: str, cfg: PLAConfig) -> str:
    rng = random.Random(cfg.seed)
    text = document.strip()

    if not text:
        return ""

    if cfg.unit_mode == "sentence":
        units = split_sentences(text)
    elif cfg.unit_mode == "token":
        units = tokenize(text)
    else:
        raise ValueError("unit_mode must be 'sentence' or 'token'")

    permuted_units = _permute_units(units, cfg, rng)
    return assemble_document_from_units(permuted_units, cfg)


# -----------------------------
# Single-document text pipeline
# -----------------------------

DOC = """
A calm mind arranges its thoughts like light through glass. 
Words follow structure, then fracture into new patterns.
When permutations return, they do not repeat— they echo.
This architecture holds a single document, reshaped without losing its grammar.
"""

def main() -> None:
    cfgs = [
        PLAConfig(unit_mode="sentence", permute_steps=3, seed=7, glue_mode="interleave", anchor_first=True),
        PLAConfig(unit_mode="sentence", permute_steps=4, seed=11, glue_mode="zipper", anchor_first=True),
        PLAConfig(unit_mode="token", permute_steps=5, seed=19, glue_mode="shuffle", anchor_first=False),
    ]

    # Only text output:
    # Print the three generated artifacts separated by blank lines.
    outputs = [permutative_linguistical_architecture(DOC, c) for c in cfgs]
    print("\n\n".join(outputs))


if __name__ == "__main__":
    main()
