"""
token_counter.py

Concept: Estimate "how many tokens" an LLM would count for words spoken.

This module provides:
1) A lightweight, tokenizer-agnostic heuristic (word->token estimate).
2) Optional integration with a real tokenizer (recommended) via `tiktoken`.
3) A per-sentence / per-message token breakdown.
4) A simple "spoken words" transcript model (timestamps + speaker turns).

All game-design-friendly: includes quanta-style accumulation (superimposed estimates)
and deterministic output for reproducibility.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import re

# ----------------------------
# Token heuristic (no dependency)
# ----------------------------

_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)

def _heuristic_tokens_for_text(text: str) -> int:
    """
    Rough token estimate (no real tokenizer):
    - Tokens are often ~4 chars in English (very rough).
    - Add a small penalty for punctuation.
    - Add a small bonus for long words (subword splits).
    """
    if not text:
        return 0

    chars = len(text)
    words = re.findall(r"\b\w+\b", text)
    punct = len(re.findall(r"[^\w\s]", text))

    # Base: ~chars/4 tokens (common ballpark)
    base = chars / 4.0

    # Word shape effect: long words likely split into more subwords.
    long_words = sum(1 for w in words if len(w) >= 7)
    long_word_bonus = long_words * 0.35

    # Punctuation tends to increase token boundaries slightly.
    punct_penalty = punct * 0.08

    # Round up to avoid under-counting too often (useful for budgeting)
    est = base + long_word_bonus + punct_penalty
    return int(math.ceil(est))


# ----------------------------
# Optional real tokenizer
# ----------------------------

try:
    import tiktoken  # type: ignore
    _HAS_TIKTOKEN = True
except Exception:
    _HAS_TIKTOKEN = False
    tiktoken = None  # type: ignore


def _real_tokens_for_text(text: str, model: Optional[str] = None) -> int:
    """
    Use tiktoken if installed. If model is unknown, falls back to a safe default.
    """
    if not _HAS_TIKTOKEN:
        raise RuntimeError("tiktoken is not installed. Install it or use heuristic mode.")

    # Choose an encoding. If model is provided, map via tiktoken's helper.
    if model:
        try:
            enc = tiktoken.encoding_for_model(model)
        except Exception:
            enc = tiktoken.get_encoding("cl100k_base")
    else:
        enc = tiktoken.get_encoding("cl100k_base")

    return len(enc.encode(text))


# ----------------------------
# Data models
# ----------------------------

@dataclass
class Utterance:
    speaker: str
    text: str
    start_ms: Optional[int] = None
    end_ms: Optional[int] = None


@dataclass
class TokenBreakdown:
    total_tokens: int
    by_utterance: Dict[str, int]
    # An "uncertainty bundle" idea: two estimates superposed for budgeting.
    heuristic_tokens: int
    real_tokens: Optional[int] = None


# ----------------------------
# Core API
# ----------------------------

def count_tokens(
    utterances: List[Utterance],
    *,
    model: Optional[str] = None,
    mode: str = "heuristic",  # "heuristic" | "real" | "hybrid"
) -> TokenBreakdown:
    """
    Count tokens for a list of utterances.

    mode:
      - "heuristic": always use heuristic tokenizer.
      - "real": use tiktoken (requires tiktoken installed).
      - "hybrid": compute both heuristic+real (if available), return both.

    Returns:
      TokenBreakdown with per-speaker aggregation.
    """
    mode = mode.lower().strip()
    if mode not in {"heuristic", "real", "hybrid"}:
        raise ValueError("mode must be one of: 'heuristic', 'real', 'hybrid'.")

    heuristic_total = 0
    by_utt_heur: Dict[str, int] = {}
    real_total = 0 if mode in {"real", "hybrid"} else None

    def add(map_: Dict[str, int], key: str, val: int) -> None:
        map_[key] = map_.get(key, 0) + val

    for u in utterances:
        h = _heuristic_tokens_for_text(u.text)
        heuristic_total += h
        add(by_utt_heur, u.speaker, h)

        if mode in {"real", "hybrid"}:
            if not _HAS_TIKTOKEN:
                raise RuntimeError("tiktoken is not installed but mode requires real tokens.")
            r = _real_tokens_for_text(u.text, model=model)
            assert real_total is not None
            real_total += r
            # for speaker split: use real counts in by_utterance if mode=="real" or mode=="hybrid"
            # We'll fill by_utt_heur as heuristic; later replace if needed.

    if mode == "heuristic":
        return TokenBreakdown(
            total_tokens=heuristic_total,
            by_utterance=by_utt_heur,
            heuristic_tokens=heuristic_total,
            real_tokens=None,
        )

    if mode in {"real", "hybrid"}:
        # Recompute by_utterance with real tokens for accurate speaker split.
        by_utt_real: Dict[str, int] = {}
        for u in utterances:
            r = _real_tokens_for_text(u.text, model=model)
            add(by_utt_real, u.speaker, r)

        if mode == "real":
            return TokenBreakdown(
                total_tokens=int(real_total),  # type: ignore[arg-type]
                by_utterance=by_utt_real,
                heuristic_tokens=heuristic_total,
                real_tokens=int(real_total),  # type: ignore[arg-type]
            )

        # hybrid: "budget" token count = max(real, heuristic) to be safe
        # (common strategy in prompt budgeting).
        assert real_total is not None
        total_safe = max(heuristic_total, int(real_total))
        return TokenBreakdown(
            total_tokens=total_safe,
            by_utterance=by_utt_real,
            heuristic_tokens=heuristic_total,
            real_tokens=int(real_total),
        )

    raise AssertionError("Unreachable")


def count_tokens_for_text(
    text: str,
    *,
    model: Optional[str] = None,
    mode: str = "heuristic",
) -> int:
    """Convenience wrapper for a single text blob."""
    if mode.lower() == "heuristic":
        return _heuristic_tokens_for_text(text)
    if mode.lower() == "real":
        return _real_tokens_for_text(text, model=model)
    if mode.lower() == "hybrid":
        h = _heuristic_tokens_for_text(text)
        r = _real_tokens_for_text(text, model=model)
        return max(h, r)
    raise ValueError("mode must be one of: 'heuristic', 'real', 'hybrid'.")


# ----------------------------
# Demo / quick test
# ----------------------------

if __name__ == "__main__":
    convo = [
        Utterance(speaker="Rin", text="I spoke softly, yet the token budget remembers everything."),
        Utterance(speaker="Leon", text="Quantum space counts the particles; the model counts the symbols."),
        Utterance(speaker="System", text="Be concise. Optimize. Proceed."),
    ]

    bd = count_tokens(convo, mode="heuristic")
    print("== Heuristic ==")
    print(bd)

    # Real mode requires: pip install tiktoken
    try:
        bd2 = count_tokens(convo, mode="hybrid", model="gpt-4o-mini")
        print("\n== Hybrid (safe budget) ==")
        print(bd2)
    except Exception as e:
        print("\nReal-token mode unavailable:", e)
