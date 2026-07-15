"""
multi_vowel_contextual_llm.py

A toy, game-design flavored “LLM” concept:
- Simulates a multi-process contextualizer that tracks vowel-structure inside spoken words.
- The model “speaks” tokens, then spawns workers to contextualize segments by vowel groups.
- Outputs a final sequence after fusing worker context embeddings.

DISCLAIMER:
This is a conceptual architecture demo (not a real LLM).
It uses simple embedding-like transforms to illustrate the mechanism.

How it maps to your request:
“LLM utilizing multi process contextualization across spoken vowels within spoken words it speaks”
=> We segment words by vowel spans (a, e, i, o, u, and y optionally),
spawn subprocesses per vowel-group, and fuse their contextual “scores”.
"""

from __future__ import annotations

import re
import math
import os
from dataclasses import dataclass
from typing import List, Tuple, Dict, Iterable
from concurrent.futures import ProcessPoolExecutor, as_completed

# -----------------------------
# Config / Data Structures
# -----------------------------

VOWELS = set(list("aeiou"))  # extend to 'y' if desired
DEFAULT_MAX_WORKERS = max(2, (os.cpu_count() or 2) - 1)

WORD_RE = re.compile(r"[A-Za-z']+|[^A-Za-z'\s]+")


@dataclass(frozen=True)
class VowelSpan:
    start: int
    end: int
    text: str


@dataclass
class ContextResult:
    word: str
    span: VowelSpan
    # a compact "contextual embedding" vector
    vec: List[float]
    # a scalar "confidence" / relevance score
    score: float
    # debug / explanation
    note: str


# -----------------------------
# Helpers: vowel segmentation
# -----------------------------

def is_vowel(ch: str) -> bool:
    return ch.lower() in VOWELS


def vowel_spans_in_word(word: str) -> List[VowelSpan]:
    """
    Finds contiguous groups of vowels within a word.
    Example:
      "beautiful" -> spans: ["eau", "i", "u"]
    Non-letters are ignored (keeps it toy-safe).
    """
    w = re.sub(r"[^A-Za-z']", "", word)
    if not w:
        return []

    spans: List[VowelSpan] = []
    i = 0
    n = len(w)
    while i < n:
        if is_vowel(w[i]):
            j = i
            while j < n and is_vowel(w[j]):
                j += 1
            spans.append(VowelSpan(start=i, end=j, text=w[i:j]))
            i = j
        else:
            i += 1
    return spans


# -----------------------------
# Toy "embedding" and context
# -----------------------------

def stable_hash(s: str) -> int:
    """Deterministic small hash for toy embeddings."""
    h = 2166136261
    for ch in s:
        h ^= ord(ch)
        h *= 16777619
        h &= 0xFFFFFFFF
    return h


def vec_dim(D: int) -> int:
    return D


def embed_span(word: str, span_text: str, D: int = 24) -> List[float]:
    """
    Produce a toy embedding based on characters.
    Deterministic and fast: for conceptual demonstration.
    """
    h0 = stable_hash(word)
    h1 = stable_hash(span_text)
    # sinusoidal features
    vec = []
    for k in range(D):
        t = (h0 * 0.000001 + h1 * 0.0000003 + k * 0.173)  # scale to avoid overflow
        vec.append(math.sin(t * 2.0) + 0.5 * math.cos(t * 1.37))
    return vec


def normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(x * x for x in vec)) + 1e-12
    return [x / norm for x in vec]


def cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def contextualize_worker(args: Tuple[str, VowelSpan, int]) -> ContextResult:
    """
    Worker process:
    - Takes a word + a vowel span
    - Produces a context vector & score
    - The score can be interpreted as how much this vowel-group influences synthesis
    """
    word, span, D = args

    # Local "acoustic-ish" prior:
    # weight long vowels/spans higher, and earlier spans slightly higher.
    span_len = len(span.text)
    prior = (span_len ** 1.15) * math.exp(-0.06 * span.start)

    # Embed span
    base_vec = embed_span(word, span.text, D=D)

    # Toy context: "vowel harmony" across adjacent spans
    # (in a real system, you'd feed surrounding phonemes/prosody)
    # Here we just shape the vector by span properties:
    shaped = [x * (0.8 + 0.2 * span_len) for x in base_vec]

    # Add an additional deterministic bias from span content:
    bias = stable_hash(span.text) % 997
    bias_scale = (bias / 997.0) * 0.35 + 0.85

    shaped = [x * bias_scale for x in shaped]
    vec = normalize(shaped)

    score = float(prior * (0.7 + 0.6 * abs(vec[0])))

    note = f"vowel_span='{span.text}' prior={prior:.3f} score={score:.3f}"
    return ContextResult(word=word, span=span, vec=vec, score=score, note=note)


def fuse_context(results: List[ContextResult], D: int = 24) -> List[float]:
    """
    Fusion:
    - Weighted sum of normalized vectors using worker scores
    - Then renormalize
    """
    if not results:
        # no vowels: return a neutral vector
        return normalize([0.0] * (D - 1) + [1.0])

    total = sum(r.score for r in results) + 1e-12
    fused = [0.0] * D
    for r in results:
        w = r.score / total
        for i in range(D):
            fused[i] += w * r.vec[i]
    return normalize(fused)


# -----------------------------
# "LLM speaking" simulator
# -----------------------------

@dataclass
class MultiProcessVowelLLM:
    embedding_dim: int = 24
    max_workers: int = DEFAULT_MAX_WORKERS
    # How many vowel spans we allow in parallel for a word (cap for demo stability)
    max_spans_per_word: int = 6

    def _tokenize(self, text: str) -> List[str]:
        return WORD_RE.findall(text)

    def _word_filter(self, token: str) -> str:
        # keep letters and apostrophes inside tokens
        return token

    def speak(self, text: str, debug: bool = False) -> List[Tuple[str, List[float]]]:
        """
        Simulates speaking:
        For each token:
          - Identify vowel groups inside alphabetic words
          - Multi-process contextualize each vowel-span
          - Fuse span context into a token context vector
        Returns list of (token, context_vec).
        """
        tokens = self._tokenize(text)
        outputs: List[Tuple[str, List[float]]] = []

        with ProcessPoolExecutor(max_workers=self.max_workers) as ex:
            for token in tokens:
                word = self._word_filter(token)
                spans = vowel_spans_in_word(word)

                # If it's not a word or has no vowels, produce a neutral embedding
                if not spans or not re.fullmatch(r"[A-Za-z']+", word):
                    neutral = normalize([0.0] * (self.embedding_dim - 1) + [1.0])
                    outputs.append((token, neutral))
                    continue

                spans = spans[: self.max_spans_per_word]
                futures = [
                    ex.submit(contextualize_worker, (word, span, self.embedding_dim))
                    for span in spans
                ]

                results: List[ContextResult] = []
                for fut in as_completed(futures):
                    results.append(fut.result())

                fused = fuse_context(results, D=self.embedding_dim)
                outputs.append((token, fused))

                if debug:
                    dbg = " | ".join(sorted([r.note for r in results], key=lambda s: s))
                    print(f"[DEBUG] token='{token}' vowels={[(r.span.text, r.span.start) for r in results]} fused_dim={len(fused)}")
                    print(f"        {dbg}")

        return outputs


# -----------------------------
# Demo / CLI
# -----------------------------

if __name__ == "__main__":
    model = MultiProcessVowelLLM(embedding_dim=24, max_workers=DEFAULT_MAX_WORKERS)

    sample = "beautiful articulation of language"
    out = model.speak(sample, debug=True)

    print("\n=== SPEAK OUTPUT (token -> first 6 dims) ===")
    for tok, vec in out:
        print(f"{tok:>12} -> {[round(x, 4) for x in vec[:6]]}")
