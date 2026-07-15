#!/usr/bin/env python3
"""
LLM Speech Segmenter (Python)

Concept: segment an LLM's output into meaningful speech/pattern units:
- turn-level / clause-level boundaries
- discourse-marker chunks
- emphasis / uncertainty / hedging spans
- stylistic rhythm (prosody proxy via punctuation + length + markers)
- optional "intent drift" detection using embedding changes

This file is self-contained and runnable (no external APIs).
It provides:
  1) heuristic segmentation
  2) optional embedding-based refinement (local via sentence-transformers if installed)
  3) a clean interface + CLI demo

Design goals:
- Game-design ready: outputs segments with "features" useful for downstream systems.
- Quantum-ish framing (computationally grounded): we compute a "boundary score"
  from multiple “evidence channels” and assemble segments accordingly.
"""

from __future__ import annotations

import re
import math
import json
import argparse
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional, Tuple

# -----------------------------
# Data structures
# -----------------------------

@dataclass
class Segment:
    start: int                    # char offset in original text
    end: int                      # char offset
    text: str                     # segment text
    kind: str                      # e.g., "hedge", "question", "statement", ...
    confidence: float             # boundary/label confidence
    features: Dict[str, float]   # numeric features for tuning/gameplay

# -----------------------------
# Utility: text normalization
# -----------------------------

_WS_RE = re.compile(r"\s+")

def normalize_text(s: str) -> str:
    return _WS_RE.sub(" ", s).strip()

# -----------------------------
# Boundary detection: evidence channels
# -----------------------------

# Discourse / pattern markers commonly used by LLMs
DISCOURSE_MARKERS = [
    r"\bwell\b", r"\bso\b", r"\bnow\b", r"\btherefore\b", r"\bthus\b",
    r"\bhowever\b", r"\bbut\b", r"\balso\b", r"\bmoreover\b", r"\banyway\b",
    r"\bfor example\b", r"\bfor instance\b", r"\bin other words\b"
]
DISCOURSE_RE = re.compile("|".join(DISCOURSE_MARKERS), flags=re.IGNORECASE)

# Hedging / uncertainty language
HEDGE_WORDS = [
    "maybe", "perhaps", "likely", "probably", "might", "could", "can", "may",
    "it seems", "i think", "i guess", "i believe", "in my view",
    "approximately", "roughly", "around", "about", "somewhat"
]
HEDGE_RE = re.compile(r"\b(" + "|".join(map(re.escape, HEDGE_WORDS)) + r")\b", flags=re.IGNORECASE)

# Emphasis cues
EMPH_RE = re.compile(r"\b(always|never|definitely|certainly|absolutely|really|truly|very)\b", flags=re.IGNORECASE)

# Questions / interrogatives
QUESTION_RE = re.compile(r"[?]")


def sentence_spans(text: str) -> List[Tuple[int, int]]:
    """
    Split into coarse spans by punctuation while keeping offsets.
    """
    spans = []
    # Split on . ! ? while keeping delimiters
    # We'll do a simple scan to keep offsets robust.
    start = 0
    i = 0
    while i < len(text):
        ch = text[i]
        if ch in ".!?":
            end = i + 1
            # include trailing quotes/brackets
            while end < len(text) and text[end] in "\"')]}":
                end += 1
            segment_text = text[start:end].strip()
            if segment_text:
                spans.append((start, end))
            # skip whitespace
            i = end
            while i < len(text) and text[i].isspace():
                i += 1
            start = i
            continue
        i += 1
    # tail
    tail = text[start:].strip()
    if tail:
        spans.append((start, len(text)))
    return spans


def clause_candidates(span_text: str) -> List[Tuple[int, int]]:
    """
    Within a sentence/span, further split using commas/semicolons/colons
    as potential pattern boundaries.
    Returns offsets relative to span_text.
    """
    # Candidate delimiters:
    # comma, semicolon, colon (but avoid splitting on common time formats etc. intentionally left simple)
    delim_re = re.compile(r"[,:;]+")
    out = []
    last = 0
    for m in delim_re.finditer(span_text):
        cut = m.end()
        left = span_text[last:m.start()].strip()
        right = span_text[m.start():].strip()
        # Create a left clause if it has content
        if left:
            out.append((last, m.start()))
        # Now set last to after delimiter
        last = m.end()
    # Add remainder
    rem = span_text[last:].strip()
    if rem:
        out.append((last, len(span_text)))
    # If too many tiny clauses, keep the original span as single candidate
    # (This is a guardrail for rhythm stability)
    if len(out) >= 8:
        return [(0, len(span_text))]
    return out


def tokenish_count(s: str) -> int:
    return len(re.findall(r"\b[\w']+\b", s))


def boundary_score(prev: str, cur: str) -> float:
    """
    Compute a boundary "activation" using multiple evidence channels.
    Game-friendly: this returns a probability-like score.
    """
    prev_l = prev.lower()
    cur_l = cur.lower()

    # Evidence channels
    # 1) punctuation richness at junction (approx by last char / first char)
    punct_prev = 1.0 if (prev and prev[-1] in ",;:") else 0.0
    punct_cur = 1.0 if (cur and cur[0] in "\"'(") else 0.0

    # 2) discourse marker at beginning of current segment
    dm = 1.0 if DISCOURSE_RE.search(cur_l) else 0.0

    # 3) hedge words beginning of current segment
    hedge = 1.0 if HEDGE_RE.search(cur_l) else 0.0

    # 4) emphasis cues
    emph = 1.0 if EMPH_RE.search(cur_l) else 0.0

    # 5) question pivot
    q = 1.0 if QUESTION_RE.search(cur) or cur_l.strip().startswith(("how", "why", "what", "when", "where", "can", "could", "would", "should", "is", "are", "do", "does")) else 0.0

    # 6) length discontinuity (rhythm shift proxy)
    # Normalize by typical sizes; avoid extremes.
    lp = tokenish_count(prev) + 1
    lc = tokenish_count(cur) + 1
    ratio = max(lp, lc) / min(lp, lc)
    rhythm_shift = 1.0 if ratio > 2.2 else 0.0

    # Combine with weights (tunable)
    # Treat as "interference" of channels: more evidence -> higher boundary score.
    w = {
        "punct_prev": 0.10,
        "punct_cur": 0.05,
        "dm": 0.28,
        "hedge": 0.25,
        "emph": 0.15,
        "q": 0.22,
        "rhythm_shift": 0.12,
    }
    score = (
        w["punct_prev"] * punct_prev
        + w["punct_cur"] * punct_cur
        + w["dm"] * dm
        + w["hedge"] * hedge
        + w["emph"] * emph
        + w["q"] * q
        + w["rhythm_shift"] * rhythm_shift
    )

    # Squash to [0,1] with a logistic curve
    # Center around 0.40 where split becomes likely.
    k = 10.0
    x0 = 0.40
    prob = 1.0 / (1.0 + math.exp(-k * (score - x0)))
    return prob


def label_kind(text: str) -> str:
    t = text.strip()
    tl = t.lower()

    if QUESTION_RE.search(t) or tl.startswith(("how ", "why ", "what ", "when ", "where ", "can ", "could ", "would ", "should ", "is ", "are ", "do ", "does ")):
        return "question"
    if HEDGE_RE.search(tl):
        return "hedge"
    if EMPH_RE.search(tl):
        return "emphasis"
    if DISCOURSE_RE.search(tl):
        return "discourse"
    # default
    return "statement"


def segment_text(text: str, boundary_threshold: float = 0.55) -> List[Segment]:
    """
    Main heuristic segmentation:
    - split into sentence spans
    - within each sentence, split into clause candidates
    - then assemble into segments by checking boundary score between clauses
    """
    text = normalize_text(text)
    if not text:
        return []

    s_spans = sentence_spans(text)
    all_segments: List[Segment] = []

    for (s0, s1) in s_spans:
        span = text[s0:s1]
        span = span.strip()
        if not span:
            continue

        # Build clause candidate spans within this sentence
        candidates_rel = clause_candidates(span)
        candidates = [(s0 + a, s0 + b) for (a, b) in candidates_rel if (b - a) > 0]

        if not candidates:
            continue

        # Assemble using boundary score between consecutive candidates
        current_start = candidates[0][0]
        current_end = candidates[0][1]
        current_text = text[current_start:current_end]

        prev_text = None

        for (a, b) in candidates[1:]:
            cur_text = text[a:b].strip()
            if not cur_text:
                continue

            if prev_text is None:
                prev_text = current_text

            prob_boundary = boundary_score(prev_text, cur_text)

            # boundary triggers: start a new segment
            if prob_boundary >= boundary_threshold:
                kind = label_kind(current_text)
                features = {
                    "tokens": float(tokenish_count(current_text)),
                    "hedge_present": float(1.0 if HEDGE_RE.search(current_text.lower()) else 0.0),
                    "discourse_present": float(1.0 if DISCOURSE_RE.search(current_text.lower()) else 0.0),
                    "emphasis_present": float(1.0 if EMPH_RE.search(current_text.lower()) else 0.0),
                    "question_present": float(1.0 if QUESTION_RE.search(current_text) else 0.0),
                    "boundary_conf": float(1.0 - abs(prob_boundary - boundary_threshold)),
                }
                all_segments.append(Segment(
                    start=current_start,
                    end=current_end,
                    text=current_text.strip(),
                    kind=kind,
                    confidence=prob_boundary,
                    features=features
                ))
                # reset
                current_start = a
                current_end = b
                current_text = cur_text
                prev_text = current_text
            else:
                # merge
                # keep spacing
                current_text = (current_text.rstrip() + " " + cur_text.lstrip()).strip()
                current_end = b
                prev_text = current_text

        # flush final for this sentence span
        kind = label_kind(current_text)
        features = {
            "tokens": float(tokenish_count(current_text)),
            "hedge_present": float(1.0 if HEDGE_RE.search(current_text.lower()) else 0.0),
            "discourse_present": float(1.0 if DISCOURSE_RE.search(current_text.lower()) else 0.0),
            "emphasis_present": float(1.0 if EMPH_RE.search(current_text.lower()) else 0.0),
            "question_present": float(1.0 if QUESTION_RE.search(current_text) else 0.0),
            "boundary_conf": 1.0,
        }
        all_segments.append(Segment(
            start=current_start,
            end=current_end,
            text=current_text.strip(),
            kind=kind,
            confidence=1.0,
            features=features
        ))

    return all_segments


# -----------------------------
# Optional embedding refinement
# -----------------------------

def try_import_sentence_transformers():
    try:
        from sentence_transformers import SentenceTransformer  # type: ignore
        return SentenceTransformer
    except Exception:
        return None

def embedding_refine(
    segments: List[Segment],
    text: str,
    model_name: str = "all-MiniLM-L6-v2",
    drift_threshold: float = 0.22,
) -> List[Segment]:
    """
    Optional refinement: if adjacent segments are semantically dissimilar,
    increase their boundary confidence (or re-segment by splitting).
    For simplicity, we just adjust confidence and kind tags.
    """
    ST = try_import_sentence_transformers()
    if ST is None or len(segments) < 3:
        return segments

    model = ST(model_name)
    seg_texts = [s.text for s in segments]
    emb = model.encode(seg_texts, normalize_embeddings=True)

    def cosine(a, b) -> float:
        return float(a @ b)

    # Update confidence using "semantic boundary" (distance)
    for i in range(1, len(segments) - 0):
        sim = cosine(emb[i - 1], emb[i])
        # distance-like measure
        dist = 1.0 - sim
        if dist > drift_threshold:
            segments[i].confidence = min(1.0, segments[i].confidence + dist)

            # subtle relabel: drift often accompanies discourse/question shifts
            if segments[i].kind == "statement" and (HEDGE_RE.search(segments[i].text.lower()) or DISCOURSE_RE.search(segments[i].text.lower())):
                segments[i].kind = segments[i].kind  # keep
            elif segments[i].kind == "statement":
                segments[i].kind = "discourse"

    return segments


# -----------------------------
# CLI
# -----------------------------

def main():
    ap = argparse.ArgumentParser(description="Segment LLM-like speech patterns into chunks.")
    ap.add_argument("--text", type=str, default=None, help="Text to segment. If omitted, reads from stdin.")
    ap.add_argument("--threshold", type=float, default=0.55, help="Boundary threshold in [0,1].")
    ap.add_argument("--json", action="store_true", help="Print JSON only.")
    ap.add_argument("--embed_refine", action="store_true", help="Try sentence-transformers refinement if installed.")
    args = ap.parse_args()

    if args.text is None:
        import sys
        raw = sys.stdin.read()
    else:
        raw = args.text

    segments = segment_text(raw, boundary_threshold=args.threshold)
    if args.embed_refine:
        segments = embedding_refine(segments, raw)

    if args.json:
        print(json.dumps([asdict(s) for s in segments], ensure_ascii=False, indent=2))
    else:
        print(f"Found {len(segments)} segments:\n")
        for i, s in enumerate(segments):
            print(f"[{i:02d}] kind={s.kind} conf={s.confidence:.3f} span=({s.start},{s.end})")
            print(f"      {s.text}")
            print()

if __name__ == "__main__":
    main()
