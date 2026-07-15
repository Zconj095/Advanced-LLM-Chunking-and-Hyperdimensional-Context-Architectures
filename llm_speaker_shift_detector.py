"""
llm_speaker_shift_detector.py

Concept: Detect when a conversation "shifts" in meaning, intent, tone, or
speaker mode while someone is speaking.

This file is a pragmatic, game-/research-friendly implementation:
- It segments streaming text into "speaking windows"
- It computes embedding-based similarity + lightweight prosody/tone proxies
- It detects shifts via a change-point scoring function
- It exposes a clean API so an LLM (or any model) can use the detected shifts

NOTE:
- This is written to be usable even without a hosted embedding model.
  If you have an embedding function, plug it in.
- No "magic": shift = statistically significant distribution change in
  semantic + stylistic signals over time.

Run:
    python llm_speaker_shift_detector.py
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple

try:
    import numpy as np
except ImportError as e:
    raise SystemExit("This script requires numpy. Install with: pip install numpy") from e


# -----------------------------
# Utilities
# -----------------------------

_WORD_RE = re.compile(r"[A-Za-z']+|\d+")


def tokenize(s: str) -> List[str]:
    return _WORD_RE.findall(s.lower())


def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    t = max(1e-9, float(temperature))
    z = x / t
    z = z - np.max(z)
    e = np.exp(z)
    return e / (np.sum(e) + 1e-12)


def cosine_sim(a: np.ndarray, b: np.ndarray, eps: float = 1e-12) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + eps
    return float(np.dot(a, b) / denom)


# -----------------------------
# Embedding interface
# -----------------------------

EmbeddingFn = Callable[[List[str]], np.ndarray]
# Expected: returns shape (N, D) where each row is an embedding vector.


def dummy_embedding_fn(texts: List[str], dim: int = 128) -> np.ndarray:
    """
    Fallback embedding:
    - deterministically maps tokens into a pseudo-vector (NOT semantic).
    - Useful for demos/testing without external model calls.
    """
    rng = np.random.default_rng(42)
    token_vecs: Dict[str, np.ndarray] = {}

    def get_vec(tok: str) -> np.ndarray:
        if tok not in token_vecs:
            # deterministic-ish vector from token hash
            h = abs(hash(tok)) % (2**32)
            local = np.random.default_rng(h)
            v = local.normal(0, 1, size=dim)
            token_vecs[tok] = v
        return token_vecs[tok]

    out = []
    for t in texts:
        toks = tokenize(t)
        if not toks:
            out.append(np.zeros(dim, dtype=float))
            continue
        v = np.zeros(dim, dtype=float)
        for tok in toks:
            v += get_vec(tok)
        v = v / (np.linalg.norm(v) + 1e-12)
        out.append(v)
    return np.stack(out, axis=0)


# -----------------------------
# Shift detector
# -----------------------------

@dataclass
class ShiftEvent:
    idx: int  # event index in the stream
    at_char: int  # character offset in the cumulative stream
    score: float  # shift score
    reason: str  # short human-readable explanation


@dataclass
class ShiftConfig:
    window_prev: int = 4
    window_curr: int = 3
    step_size: int = 1

    # Shift detection thresholds (tune for your data)
    score_threshold: float = 0.65

    # weights across signals
    w_semantic: float = 0.65
    w_style: float = 0.20
    w_lexical: float = 0.15

    # exponential smoothing for stability
    ema_alpha: float = 0.35

    # If you have turn boundary signals, you can feed them via is_new_speaker
    # but this detector can still work without explicit speaker metadata.
    use_speaker_metadata: bool = False


class SpeakerShiftDetector:
    """
    Detects conversation shifts while someone is speaking by comparing
    semantic embedding drift + style proxy drift between windows.

    Streaming strategy:
    - Keep a buffer of recent sentences/utterance chunks.
    - Slide (prev window vs curr window)
    - Compute change score
    - Emit ShiftEvent when above threshold
    """

    def __init__(
        self,
        embed_fn: EmbeddingFn = dummy_embedding_fn,
        config: Optional[ShiftConfig] = None,
    ):
        self.embed_fn = embed_fn
        self.cfg = config or ShiftConfig()
        self._ema_score: Optional[float] = None

        # history
        self._sentences: List[str] = []
        self._cum_text: str = ""

    # ---- style proxies ----
    @staticmethod
    def style_features(text: str) -> np.ndarray:
        """
        Lightweight "tone/style" proxies:
        - question ratio
        - exclamation ratio
        - average word length
        - punctuation density
        - hedging probability proxy (simple lexicon)
        """
        t = text.strip()
        toks = tokenize(t)
        if not toks:
            return np.zeros(5, dtype=float)

        q = 1.0 if "?" in t else 0.0
        ex = 1.0 if "!" in t else 0.0
        avg_len = sum(len(w) for w in toks) / max(1, len(toks))

        punct = sum(1 for c in t if c in ".,;:!?") / max(1, len(toks))
        hedges = {"maybe", "perhaps", "i think", "i guess", "likely", "sort of", "kind of", "maybe"}
        lower = t.lower()
        hedge_hits = sum(1 for h in hedges if h in lower)
        hedge_ratio = hedge_hits / 3.0

        return np.array(
            [
                q,
                ex,
                avg_len / 10.0,  # normalize roughly
                punct,
                hedge_ratio,
            ],
            dtype=float,
        )

    @staticmethod
    def lexical_features(text: str) -> np.ndarray:
        """
        Lexical distribution proxy:
        - type-token ratio
        - pronoun counts
        - negation count
        """
        toks = tokenize(text)
        if not toks:
            return np.zeros(3, dtype=float)

        uniq = len(set(toks))
        ttr = uniq / max(1, len(toks))

        pronouns = sum(1 for w in toks if w in {"i", "me", "my", "you", "your", "we", "us", "they", "them", "he", "she"})
        neg = sum(1 for w in toks if w in {"not", "no", "never", "can't", "dont", "won't"})

        return np.array(
            [
                ttr,
                pronouns / max(1, len(toks)),
                neg / max(1, len(toks)),
            ],
            dtype=float,
        )

    def _sentence_split(self, text: str) -> List[str]:
        """
        Simple heuristic segmentation into utterance chunks.
        You can replace this with a robust segmenter.
        """
        # Keep punctuation as boundaries
        parts = re.split(r"(?<=[\.\!\?])\s+", text.strip())
        parts = [p.strip() for p in parts if p.strip()]
        # If no punctuation, chunk by commas or length
        if len(parts) <= 1 and len(text) > 60:
            chunks = []
            s = text.strip()
            for i in range(0, len(s), 60):
                chunks.append(s[i : i + 60])
            parts = [c.strip() for c in chunks if c.strip()]
        return parts

    def reset(self) -> None:
        self._sentences = []
        self._cum_text = ""
        self._ema_score = None

    def _compute_window_shift_score(
        self,
        prev_texts: List[str],
        curr_texts: List[str],
    ) -> Tuple[float, Dict[str, float]]:
        """
        Score shift = weighted combination of:
        - semantic drift (1 - avg cosine similarity between window centroids)
        - style drift (L2 distance between feature centroids)
        - lexical drift (L2 distance between feature centroids)
        """
        # semantic embeddings for all sentences in windows
        texts = prev_texts + curr_texts
        embs = self.embed_fn(texts)  # (N, D)
        d_prev = len(prev_texts)
        prev_embs = embs[:d_prev]
        curr_embs = embs[d_prev:]

        prev_centroid = np.mean(prev_embs, axis=0)
        curr_centroid = np.mean(curr_embs, axis=0)

        semantic_sim = cosine_sim(prev_centroid, curr_centroid)
        semantic_shift = 1.0 - semantic_sim  # higher => more shift

        # style drift
        prev_style = np.stack([self.style_features(t) for t in prev_texts], axis=0)
        curr_style = np.stack([self.style_features(t) for t in curr_texts], axis=0)
        style_shift = float(np.linalg.norm(np.mean(prev_style, axis=0) - np.mean(curr_style, axis=0)))

        # lexical drift
        prev_lex = np.stack([self.lexical_features(t) for t in prev_texts], axis=0)
        curr_lex = np.stack([self.lexical_features(t) for t in curr_texts], axis=0)
        lexical_shift = float(np.linalg.norm(np.mean(prev_lex, axis=0) - np.mean(curr_lex, axis=0)))

        # Normalize drifts to comparable scales
        # (We keep this simple; in practice you'd fit on data.)
        sem_norm = 1.0 / (1.0 + math.exp(-6.0 * (semantic_shift - 0.25)))  # sigmoid around 0.25
        style_norm = 1.0 / (1.0 + math.exp(-4.0 * (style_shift - 0.15)))
        lex_norm = 1.0 / (1.0 + math.exp(-4.0 * (lexical_shift - 0.08)))

        score = (
            self.cfg.w_semantic * sem_norm
            + self.cfg.w_style * style_norm
            + self.cfg.w_lexical * lex_norm
        )

        details = {
            "semantic_shift": semantic_shift,
            "style_shift": style_shift,
            "lexical_shift": lexical_shift,
            "sem_norm": sem_norm,
            "style_norm": style_norm,
            "lex_norm": lex_norm,
            "semantic_sim": semantic_sim,
        }
        return score, details

    def update(
        self,
        text_chunk: str,
        *,
        is_new_speaker: bool = False,
    ) -> List[ShiftEvent]:
        """
        Ingest a new chunk of text spoken by the user.
        Returns any shift events detected at this update.

        is_new_speaker:
          - If your UI provides explicit speaker/turn info, you can reset or
            bias detection. This implementation only uses it as a reset hook.
        """
        if self.cfg.use_speaker_metadata and is_new_speaker:
            # treat speaker change as a new context
            self._sentences = []
            self._cum_text = ""
            self._ema_score = None

        self._cum_text += text_chunk
        new_sents = self._sentence_split(text_chunk)

        # track char offsets of sentence starts roughly
        base_len = len(self._cum_text) - len(text_chunk)
        # crude char mapping: find each sentence in the chunk
        events: List[ShiftEvent] = []

        for s in new_sents:
            self._sentences.append(s)

            # Need enough history for windows
            k1 = self.cfg.window_prev
            k2 = self.cfg.window_curr
            i = len(self._sentences) - 1

            if i < (k1 + k2 - 1):
                continue

            # Sliding window at the end (curr window ends at i)
            prev_texts = self._sentences[i - (k1 + k2) + 1 : i - k2 + 1]
            curr_texts = self._sentences[i - k2 + 1 : i + 1]

            score, details = self._compute_window_shift_score(prev_texts, curr_texts)

            # EMA smoothing
            if self._ema_score is None:
                self._ema_score = score
            else:
                self._ema_score = self.cfg.ema_alpha * score + (1.0 - self.cfg.ema_alpha) * self._ema_score

            # Decision
            if self._ema_score >= self.cfg.score_threshold:
                # Reason string: choose dominant normalized component
                parts = [
                    ("semantic", details["sem_norm"]),
                    ("style", details["style_norm"]),
                    ("lexical", details["lex_norm"]),
                ]
                parts.sort(key=lambda x: x[1], reverse=True)
                dominant = parts[0][0]
                reason = f"context shift likely driven by {dominant} (score={self._ema_score:.3f})"

                # estimate char offset: just approximate by sentence length from end
                # (replace with exact offsets in production)
                approx_char_at = base_len + len(text_chunk)  # end-of-chunk approximation
                events.append(
                    ShiftEvent(
                        idx=len(events),
                        at_char=approx_char_at,
                        score=float(self._ema_score),
                        reason=reason,
                    )
                )

        return events


# -----------------------------
# Demo
# -----------------------------

def _demo() -> None:
    detector = SpeakerShiftDetector(embed_fn=dummy_embedding_fn, config=ShiftConfig(score_threshold=0.6))

    stream = [
        "I think we should start with the basics. What do you mean by shift? ",
        "Maybe we can define it as a change in intent and tone. ",
        "Also, the next part is about UI segmentation and sentence boundaries. ",
        "Wait—no, that was wrong. Actually, the goal is to detect when the meaning flips.",
        "Can you rewrite the detector so it uses embeddings and a change-point score?",
    ]

    print("=== Streaming shift detection demo ===")
    for chunk in stream:
        ev = detector.update(chunk)
        for e in ev:
            print(f"[SHIFT] at_char={e.at_char} score={e.score:.3f} reason={e.reason}")


if __name__ == "__main__":
    _demo()
