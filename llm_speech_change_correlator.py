"""
llm_speech_change_correlator.py

Concept:
An LLM can correlate "speaking changes" (e.g., disfluencies, punctuation rhythms,
prosodic surrogates, tone/emotion markers, formatting shifts, sentence boundary style)
with observed word-level patterns in its own output.

This file provides:
- A lightweight, game-design-friendly "quantum-ish" correlation model (HD-like embeddings)
- A pipeline that:
  1) extracts token/word features from LLM output
  2) extracts "speaking change events"
  3) computes correlations between change-events and word/lexical/structural features
- A small runnable demo using a stub LLM generator (so you can swap in a real LLM later)

No magical feel—everything is data-driven and can be replaced with real speech/prosody later.
"""

from __future__ import annotations

import re
import math
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple, Iterable, Optional

import numpy as np


# -----------------------------
# Utilities
# -----------------------------

_WORD_RE = re.compile(r"[A-Za-z']+|[0-9]+")


def tokenize_words(text: str) -> List[str]:
    return _WORD_RE.findall(text)


def normalize_token(t: str) -> str:
    t = t.lower()
    # crude normalization
    if t.endswith("ing") and len(t) > 4:
        return t[:-3]
    if t.endswith("ed") and len(t) > 3:
        return t[:-2]
    return t


def sentence_split(text: str) -> List[str]:
    # Simple segmentation; replace with a proper NLP sentence tokenizer if needed
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]


# -----------------------------
# Speaking-change event schema
# -----------------------------

@dataclass(frozen=True)
class SpeakingChangeEvent:
    """
    Represents a "speaking change" inferred from text-level signals.

    Examples (text-based surrogates):
    - "punct_spike": unusually many commas / semicolons
    - "question_mode": contains '?' (query intonation surrogate)
    - "exclamation_mode": contains '!' (emphasis)
    - "format_shift": newline count increases; bullet/number list onset
    - "disfluency": contains fillers like "um", "uh", "like"
    - "sentence_length_change": current sentence length differs from rolling mean
    """
    name: str
    at_word_index: int  # approximate alignment to token index
    strength: float     # continuous-ish score


FILLERS = {"um", "uh", "like", "you", "know", "actually", "basically"}


def detect_speaking_change_events(text: str, window: int = 25) -> List[SpeakingChangeEvent]:
    words = tokenize_words(text)
    lower_words = [w.lower() for w in words]
    joined = text

    # Structural surrogates
    events: List[SpeakingChangeEvent] = []

    newline_count = text.count("\n")
    if newline_count >= 1:
        # choose a point near the first newline
        first_newline_char = text.find("\n")
        # approximate word index by counting words before that char
        prefix = text[:first_newline_char]
        idx = len(tokenize_words(prefix))
        events.append(SpeakingChangeEvent("format_shift_newline", idx, strength=0.6 + 0.4 * min(newline_count, 5) / 5))

    # Bullet / enumerations
    if re.search(r"(^|\n)\s*[-*]\s+\w", text):
        idx = len(tokenize_words(text.split("\n")[0]))  # rough
        events.append(SpeakingChangeEvent("format_shift_bullets", idx, strength=0.8))

    # Question mode: treat '?' occurrences
    for m in re.finditer(r"\?", text):
        prefix = text[:m.start()]
        idx = len(tokenize_words(prefix))
        events.append(SpeakingChangeEvent("question_mode", idx, strength=0.9))

    # Exclamation mode
    for m in re.finditer(r"!", text):
        prefix = text[:m.start()]
        idx = len(tokenize_words(prefix))
        events.append(SpeakingChangeEvent("exclamation_mode", idx, strength=0.7))

    # Disfluency/fillers
    for i, w in enumerate(lower_words):
        if w in FILLERS:
            events.append(SpeakingChangeEvent("disfluency_filler", i, strength=0.5))

    # Punctuation spike (commas/semicolons/colons)
    # Use a sliding window over characters to approximate "speaking rhythm change"
    punct_scores = []
    for i in range(len(text)):
        ch = text[i]
        if ch in [",", ";", ":"]:
            punct_scores.append(1.0)
        else:
            punct_scores.append(0.0)
    if punct_scores:
        # Find best character-level spike area
        win = max(10, min(200, window * 3))
        cumsum = np.cumsum([0.0] + punct_scores)
        best_j = 0
        best_val = -1.0
        for j in range(0, len(text) - win, max(1, win // 10)):
            val = cumsum[j + win] - cumsum[j]
            if val > best_val:
                best_val = val
                best_j = j
        # Map to word index
        prefix = text[:best_j]
        idx = len(tokenize_words(prefix))
        if best_val > 0:
            strength = min(1.0, best_val / (win / 10.0))
            events.append(SpeakingChangeEvent("punct_spike", idx, strength=strength))

    # Sentence length change events
    sents = sentence_split(text)
    if len(sents) >= 3:
        sent_lens = [len(tokenize_words(s)) for s in sents]
        rolling_mean = np.mean(sent_lens[max(0, len(sent_lens) - 5):])
        # Mark the last sentence if it's a deviation
        last_sent = sents[-1]
        last_len = len(tokenize_words(last_sent))
        if rolling_mean > 0 and abs(last_len - rolling_mean) / rolling_mean >= 0.35:
            # approximate index of last sentence start in words
            prefix = "\n".join(sents[:-1])
            idx = len(tokenize_words(prefix))
            strength = float(min(1.0, abs(last_len - rolling_mean) / (rolling_mean + 1e-9)))
            events.append(SpeakingChangeEvent("sentence_length_change", idx, strength=strength))

    # Deduplicate near-equal events by keeping the strongest per name per approximate index band
    band = 10
    merged: Dict[Tuple[str, int], SpeakingChangeEvent] = {}
    for e in events:
        key = (e.name, e.at_word_index // band)
        prev = merged.get(key)
        if prev is None or e.strength > prev.strength:
            merged[key] = e
    return sorted(merged.values(), key=lambda x: x.at_word_index)


# -----------------------------
# Feature extraction from words
# -----------------------------

def word_level_features(words: List[str]) -> Dict[str, np.ndarray]:
    """
    Produces per-word (aligned) feature vectors.
    Each feature is a 1D array length = N words.
    """
    N = len(words)
    feats = {}

    # Feature 1: normalized token identity via hashing to categorical buckets (approx)
    vocab_hash = np.zeros(N, dtype=np.int64)
    for i, w in enumerate(words):
        vocab_hash[i] = (hash(normalize_token(w)) % 9973)  # prime-ish bucket
    feats["token_bucket"] = vocab_hash

    # Feature 2: length of token
    feats["token_len"] = np.array([len(w) for w in words], dtype=np.float32)

    # Feature 3: is_alpha
    feats["is_alpha"] = np.array([bool(re.match(r"^[A-Za-z]+$", w)) for w in words], dtype=np.float32)

    # Feature 4: word shape-ish (simple vowel ratio proxy)
    vowel_set = set("aeiou")
    vratio = []
    for w in words:
        wl = w.lower()
        v = sum(1 for ch in wl if ch in vowel_set)
        vratio.append(v / max(1, len(wl)))
    feats["vowel_ratio"] = np.array(vratio, dtype=np.float32)

    # Feature 5: stopword-ish proxy
    stopish = {"the", "a", "an", "and", "or", "but", "to", "of", "in", "on", "for", "with", "at", "by", "from"}
    feats["stopish"] = np.array([1.0 if w.lower() in stopish else 0.0 for w in words], dtype=np.float32)

    return feats


# -----------------------------
# High-Dimensional / Hyperdimensional "quantum-ish" correlator
# -----------------------------

class HDQuantumCorrelator:
    """
    Game-design-friendly correlator:
    - map word-level features into embeddings
    - map event occurrences into event vectors
    - compute "correlation" as similarity across aligned windows

    Hyperdimensional twist:
    - random bipolar vectors project symbols/features into high-D space
    - events act like "operators" that gate/aggregate aligned windows
    """

    def __init__(self, dim: int = 2048, seed: int = 1337):
        self.dim = dim
        self.rng = np.random.default_rng(seed)

        # Buckets for token identities
        self.bucket_size = 9973
        self.token_key = self._make_bipolar_matrix(self.bucket_size, self.dim)

    def _make_bipolar_matrix(self, n: int, d: int) -> np.ndarray:
        # entries in {-1, +1}
        mat = self.rng.choice([-1.0, 1.0], size=(n, d))
        return mat.astype(np.float32)

    def embed_words(self, feats: Dict[str, np.ndarray]) -> np.ndarray:
        """
        Create per-word HD embeddings from features.
        Output: (N, dim)
        """
        N = len(feats["token_bucket"])
        dim = self.dim

        token_bucket = feats["token_bucket"].astype(np.int64)
        X = np.zeros((N, dim), dtype=np.float32)

        # Token identity contribution
        # (HD retrieval-style)
        for i in range(N):
            b = token_bucket[i] % self.bucket_size
            X[i] = self.token_key[b]

        # Numeric feature modulation by sign + magnitude into dim via random directions
        # Create fixed random directions for each numeric feature
        for name in ["token_len", "vowel_ratio"]:
            direction = self.rng.choice([-1.0, 1.0], size=(dim,)).astype(np.float32)
            v = feats[name].astype(np.float32)
            # map to [-1,+1] influence by tanh
            influence = np.tanh((v - v.mean()) / (v.std() + 1e-6))
            X += influence[:, None] * 0.35 * direction[None, :]

        # Binary gates
        for name in ["is_alpha", "stopish"]:
            direction = self.rng.choice([-1.0, 1.0], size=(dim,)).astype(np.float32)
            v = feats[name].astype(np.float32)
            X += (v[:, None] * 0.25 * direction[None, :])

        # Normalize per word embedding
        norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-9
        X = X / norms
        return X

    @staticmethod
    def _cosine(a: np.ndarray, b: np.ndarray) -> float:
        denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
        return float(np.dot(a, b) / denom)

    def correlate(
        self,
        text: str,
        events: List[SpeakingChangeEvent],
        window: int = 12,
        negative_window: int = 10
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute per-event correlation score between:
        - Event strength
        - Surrounding word embeddings similarity vs a baseline

        Baseline:
        - compare event-neighborhood embedding to a "negative" neighborhood farther away
        """

        words = tokenize_words(text)
        if len(words) < 5:
            return {}

        feats = word_level_features(words)
        X = self.embed_words(feats)  # (N, dim)

        # Neighborhood aggregator
        def agg_embed(start: int, end: int) -> np.ndarray:
            start = max(0, start)
            end = min(len(words), end)
            if start >= end:
                return np.zeros((self.dim,), dtype=np.float32)
            E = X[start:end].mean(axis=0)
            n = np.linalg.norm(E) + 1e-9
            return (E / n).astype(np.float32)

        results: Dict[str, Dict[str, float]] = {}

        for e in events:
            i = e.at_word_index
            w0 = i - window
            w1 = i + window + 1

            # pick a negative window offset to reduce overlap
            n0 = i + window + 2
            n1 = n0 + 2 * negative_window + 1

            event_vec = agg_embed(w0, w1)
            neg_vec = agg_embed(n0, n1)

            # "Correlation" score = cosine similarity change relative to negative baseline
            sim_event = self._cosine(event_vec, event_vec)  # ~1, but keep structure
            sim_to_neg = self._cosine(event_vec, neg_vec)

            # Convert to a bounded score:
            # high when event neighborhood differs from negative neighborhood
            # i.e., event_vec orthogonal-ish to neg_vec => sim_to_neg low
            diff_score = float(e.strength * (1.0 - (sim_to_neg + 1.0) / 2.0))  # maps sim[-1,1] => [1..0]
            # Compact "operator effectiveness"
            operator_effect = float((diff_score + 1e-6) / (1.0 + abs(sim_to_neg)))

            results.setdefault(e.name, {})
            results[e.name].update({
                "strength": float(e.strength),
                "sim_event_to_neg": float(sim_to_neg),
                "diff_score": diff_score,
                "operator_effect": operator_effect,
                "at_word_index": float(i),
            })

        return results


# -----------------------------
# Stub LLM + runnable demo
# -----------------------------

def stub_llm_response(prompt: str, style: str = "mixed") -> str:
    """
    Replace this with a real LLM call.
    The goal is to generate output with varied speaking changes.
    """
    if style == "mixed":
        return (
            f"Um, I think we should start with the basics—then, basically, we refine the model.\n"
            f"However, you know, when the question changes, the tokens shift: the answer becomes sharper.\n"
            f"Do we need punctuation? Yes! In fact: commas, semicolons, and pauses alter rhythm.\n"
            f"Finally, I’ll summarize—short sentences, then a longer one."
        )
    if style == "concise":
        return (
            "Start with basics. Refine. Answer shifts. Punctuation matters. Short sentences help."
        )
    return (
        "Uh, basically, this is a test... it might include a question? Or an exclamation! Like, you know?"
    )


def run_demo():
    correlator = HDQuantumCorrelator(dim=1024, seed=42)

    prompt = "Correlate speaking changes with word patterns."
    text = stub_llm_response(prompt, style="mixed")

    events = detect_speaking_change_events(text)
    results = correlator.correlate(text, events, window=10)

    print("=== OUTPUT TEXT ===")
    print(text)
    print("\n=== DETECTED EVENTS ===")
    for e in events:
        print(f"- {e.name} @ word {e.at_word_index} strength={e.strength:.3f}")

    print("\n=== CORRELATION RESULTS (HD operator effectiveness) ===")
    for name, metrics in results.items():
        print(f"\n[{name}]")
        for k, v in metrics.items():
            if k == "at_word_index":
                print(f"  {k}: {int(v)}")
            else:
                print(f"  {k}: {v:.4f}")


# -----------------------------
# Main
# -----------------------------

if __name__ == "__main__":
    run_demo()
