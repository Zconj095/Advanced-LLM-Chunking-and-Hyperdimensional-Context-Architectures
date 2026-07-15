# syntactical_alignment_llm.py
"""
Syntactical Alignment Across a Document (Text-only)

Goal:
- Given a document (string of text), create a pipeline that an LLM can use to align
  its syntactic/structural interpretation consistently across the whole document.
- This is "alignment" in the sense of maintaining stable syntactic conventions:
  tokenization boundaries, sentence segmentation, punctuation/grammar choices,
  bracket/quote balance, and agreement in reusable local patterns.

Design:
- This file is self-contained and text-only.
- It simulates an LLM with a pluggable "LLM backend" interface.
- The core algorithm:
  1) Segment into sentences and paragraphs
  2) Compute local syntactic signals per segment
  3) Produce "alignment targets" as canonical forms (prompt-compatible constraints)
  4) Ask the LLM to rewrite each segment so that it matches the canonical constraints
  5) Iteratively re-check and converge (simple fixed-point / consensus loop)

Output:
- An "aligned" version of the document + alignment report.

Replace MockLLMBackend.generate() with a real LLM call if desired.
"""

from __future__ import annotations

import dataclasses
import re
import math
from typing import List, Dict, Tuple, Optional, Callable


# -----------------------------
# Utilities: light text parsing
# -----------------------------

_SENT_END_RE = re.compile(r"(?<=[.!?])\s+")
_WS_RE = re.compile(r"\s+")


def normalize_whitespace(s: str) -> str:
    return _WS_RE.sub(" ", s).strip()


def split_paragraphs(text: str) -> List[str]:
    # Treat blank lines as paragraph boundaries.
    chunks = re.split(r"\n\s*\n+", text.strip())
    return [normalize_whitespace(c) for c in chunks if c.strip()]


def split_sentences(paragraph: str) -> List[str]:
    paragraph = paragraph.strip()
    if not paragraph:
        return []
    # Naive sentence splitter based on punctuation.
    sents = _SENT_END_RE.split(paragraph)
    # Ensure punctuation is preserved; split keeps punctuation in left side.
    # Remove accidental empty sentences.
    return [normalize_whitespace(s) for s in sents if s.strip()]


def join_paragraphs(paragraphs: List[str]) -> str:
    return "\n\n".join(p.strip() for p in paragraphs if p.strip())


def balance_score(text: str) -> float:
    """
    Measures quote/bracket balance heuristically:
    - Penalize mismatch in (), [], {} and quotes.
    - Value in [0, 1] where 1 is best balance.
    """
    pairs = [("(", ")"), ("[", "]"), ("{", "}")]
    penalty = 0.0

    for o, c in pairs:
        diff = abs(text.count(o) - text.count(c))
        penalty += diff

    # Quotes: count occurrences of " and '
    # If odd counts, likely unbalanced.
    dq = text.count('"')
    sq = text.count("'")
    if dq % 2 == 1:
        penalty += 1.0
    if sq % 2 == 1:
        penalty += 0.5

    # Convert penalty to score
    # Tune: small penalty => near 1, large => near 0
    score = math.exp(-0.7 * penalty)
    return max(0.0, min(1.0, score))


def punctuation_pattern(text: str) -> Dict[str, int]:
    """
    Quick syntactic features:
    counts of punctuation classes.
    """
    return {
        "commas": text.count(","),
        "semicolons": text.count(";"),
        "colons": text.count(":"),
        "question": text.count("?"),
        "exclamation": text.count("!"),
        "periods": text.count("."),
    }


def sentence_signature(sent: str) -> Dict[str, float]:
    """
    Lightweight "syntactic signature":
    - length stats
    - punctuation distribution
    - balance score
    """
    sent_n = normalize_whitespace(sent)
    tokens = re.findall(r"\b\w+\b|[^\s\w]", sent_n, flags=re.UNICODE)
    tok_count = len(tokens)
    punct = punctuation_pattern(sent_n)

    return {
        "tok_count": float(tok_count),
        "len_chars": float(len(sent_n)),
        "punct_commas": float(punct["commas"]),
        "punct_semicolons": float(punct["semicolons"]),
        "punct_colons": float(punct["colons"]),
        "punct_question": float(punct["question"]),
        "punct_exclamation": float(punct["exclamation"]),
        "punct_periods": float(punct["periods"]),
        "balance": float(balance_score(sent_n)),
    }


# ------------------------------------
# Alignment: canonical syntactic model
# ------------------------------------

@dataclasses.dataclass
class Segment:
    paragraph_index: int
    sentence_index: int
    text: str

    def key(self) -> Tuple[int, int]:
        return (self.paragraph_index, self.sentence_index)


def extract_segments(text: str) -> List[Segment]:
    paragraphs = split_paragraphs(text)
    segments: List[Segment] = []
    for pi, p in enumerate(paragraphs):
        sents = split_sentences(p)
        for si, s in enumerate(sents):
            segments.append(Segment(pi, si, s))
    return segments


def canonical_from_signals(signals: List[Dict[str, float]]) -> Dict[str, float]:
    """
    Build a canonical "target" from signals across the document.
    For stability, use robust statistics: median and MAD-like scaling.
    """
    if not signals:
        return {}

    keys = sorted({k for d in signals for k in d.keys()})
    canonical: Dict[str, float] = {}
    for k in keys:
        vals = sorted(d.get(k, 0.0) for d in signals)
        n = len(vals)
        med = vals[n // 2]
        # Scale: median absolute deviation approximation
        mad = sorted(abs(v - med) for v in vals)[n // 2] if n > 0 else 0.0
        # Store canonical preference as median; scaling used later for scoring if needed.
        canonical[k] = med
        canonical[f"{k}__mad"] = mad
    return canonical


def syntactic_distance(sig: Dict[str, float], target: Dict[str, float]) -> float:
    """
    Distance between a sentence signature and the canonical target.
    Smaller is better.
    """
    if not target:
        return 0.0
    dist = 0.0
    for k, tv in target.items():
        if k.endswith("__mad"):
            continue
        v = sig.get(k, 0.0)
        mad = target.get(f"{k}__mad", 1.0) or 1.0
        # robust z-score-ish
        z = (v - tv) / (mad + 1e-6)
        dist += z * z
    return math.sqrt(dist)


# -------------------------
# LLM interface (pluggable)
# -------------------------

class LLMBackend:
    def generate(self, prompt: str, *, max_tokens: int = 256) -> str:
        raise NotImplementedError


class MockLLMBackend(LLMBackend):
    """
    A deterministic "LLM" that attempts to align syntax by:
    - normalizing whitespace
    - fixing some spacing around punctuation
    - enforcing closing quotes/brackets if clearly unbalanced (very naive)
    """

    def generate(self, prompt: str, *, max_tokens: int = 256) -> str:
        # Extract the segment text from the prompt (best-effort).
        m = re.search(r"SEGMENT_TEXT:\n(.+?)\n\nCANONICAL_CONSTRAINTS:", prompt, flags=re.S)
        seg = m.group(1) if m else ""
        seg = normalize_whitespace(seg)

        # Fix spacing around punctuation
        seg = re.sub(r"\s+([,.;:!?])", r"\1", seg)
        seg = re.sub(r"([\(])\s+", r"\1", seg)
        seg = re.sub(r"\s+(\))", r"\1", seg)

        # Naively ensure balanced quotes
        if seg.count('"') % 2 == 1:
            seg += '"'
        if seg.count("'") % 2 == 1:
            seg += "'"

        # Naively ensure closing parentheses/brackets/braces
        for o, c in [("(", ")"), ("[", "]"), ("{", "}")]:
            diff = seg.count(o) - seg.count(c)
            if diff > 0:
                seg += c * diff

        return seg


# -------------------------
# Alignment engine
# -------------------------

@dataclasses.dataclass
class AlignmentConfig:
    max_iters: int = 3
    max_tokens: int = 256
    stability_tol: float = 1e-3  # stop if changes become tiny


def build_canonical_constraints(canonical: Dict[str, float]) -> str:
    """
    Convert canonical numeric targets into prompt-readable constraints.
    """
    if not canonical:
        return "Keep syntactic style consistent with the document. Preserve meaning."

    balance_target = canonical.get("balance", 0.0)
    # We don't force exact punctuation counts; we provide soft style hints.
    parts = [
        "Use consistent sentence-level syntax across the document:",
        "- Preserve original meaning and core tokens; do not add new facts.",
        "- Normalize whitespace to single spaces.",
        "- Keep punctuation style consistent (avoid stray spaces before punctuation).",
        "- Ensure quotes/brackets are balanced.",
        f"- Prefer sentence structures whose balance score is near {balance_target:.3f} (approx.).",
    ]
    return "\n".join(parts)


def build_alignment_prompt(segment_text: str, canonical_constraints: str, extra_context: str) -> str:
    return f"""You are aligning syntactic conventions across a text-only document.
Task: Rewrite ONLY the SEGMENT_TEXT so it conforms to the CANONICAL_CONSTRAINTS while preserving meaning.

RULES:
1) Do not invent new content or remove essential content.
2) Keep the segment as one sentence if it already is one; otherwise preserve sentence boundaries as best you can.
3) Output ONLY the rewritten segment text. No explanations.

CANONICAL_CONSTRAINTS:
{canonical_constraints}

DOCUMENT_CONTEXT (nearby sentences/paragraphs, for style only):
{extra_context}

SEGMENT_TEXT:
{segment_text}

CANONICAL_CONSTRAINTS_END
"""


def context_for_segment(all_segments: List[Segment], seg: Segment, window: int = 2) -> str:
    """
    Provide nearby text for style consistency.
    """
    # Sort by position
    ordered = sorted(all_segments, key=lambda s: (s.paragraph_index, s.sentence_index))
    idx = ordered.index(seg) if seg in ordered else 0
    lo = max(0, idx - window)
    hi = min(len(ordered), idx + window + 1)
    ctx = []
    for s in ordered[lo:hi]:
        # include only the neighbor texts
        prefix = f"[P{ s.paragraph_index } S{ s.sentence_index }]"
        ctx.append(f"{prefix} {s.text}")
    return "\n".join(ctx)


def reconstruct_document(paragraphs: List[List[str]]) -> str:
    return join_paragraphs([" ".join(sents).strip() for sents in paragraphs])


def align_document(text: str, llm: Optional[LLMBackend] = None, config: Optional[AlignmentConfig] = None) -> Tuple[str, Dict]:
    llm = llm or MockLLMBackend()
    config = config or AlignmentConfig()

    original_segments = extract_segments(text)

    # Compute signatures for canonical construction
    signals = [sentence_signature(seg.text) for seg in original_segments]
    canonical = canonical_from_signals(signals)
    constraints = build_canonical_constraints(canonical)

    # Represent document as paragraph -> list of sentences
    paragraphs_tokens: List[List[str]] = []
    # Build initial paragraph sentence lists
    num_paragraphs = len(split_paragraphs(text))
    # Create structure by indices
    for _ in range(num_paragraphs):
        paragraphs_tokens.append([])

    # Fill from segments
    for seg in sorted(original_segments, key=lambda s: (s.paragraph_index, s.sentence_index)):
        paragraphs_tokens[seg.paragraph_index].append(seg.text)

    # Iterative alignment
    aligned_segments = [seg.text for seg in original_segments]  # flattened in the same order as extract_segments()
    ordered_segments = sorted(original_segments, key=lambda s: (s.paragraph_index, s.sentence_index))

    prev_total_change = float("inf")
    report_iters = []

    for it in range(config.max_iters):
        total_change = 0.0

        # map segment index in ordered list to its position in original order for storage
        # We'll rewrite in-place using ordered list.
        for i, seg in enumerate(ordered_segments):
            seg_text = seg.text if it == 0 else seg.text  # seg.text is original; we update paragraphs_tokens instead
            # Find current sentence text in paragraphs_tokens:
            current = paragraphs_tokens[seg.paragraph_index][seg.sentence_index]

            extra_context = context_for_segment(original_segments, seg, window=2)

            prompt = build_alignment_prompt(
                segment_text=current,
                canonical_constraints=constraints,
                extra_context=extra_context
            )

            new_text = llm.generate(prompt, max_tokens=config.max_tokens)
            new_text = normalize_whitespace(new_text)

            # Change magnitude
            total_change += abs(len(new_text) - len(current)) / (len(current) + 1e-6)

            # Update
            paragraphs_tokens[seg.paragraph_index][seg.sentence_index] = new_text

        # Evaluate convergence quickly
        aligned_text = reconstruct_document(paragraphs_tokens)
        # Recompute average distance to canonical
        aligned_segs = extract_segments(aligned_text)
        aligned_signals = [sentence_signature(s.text) for s in aligned_segs]
        dists = [syntactic_distance(sig, canonical) for sig in aligned_signals]
        avg_dist = sum(dists) / (len(dists) or 1)

        report = {
            "iter": it,
            "total_change_est": total_change,
            "avg_canonical_syntactic_distance": avg_dist,
        }
        report_iters.append(report)

        if prev_total_change - total_change < config.stability_tol:
            break
        prev_total_change = total_change

        # Update segment texts in ordered_segments for next iter context matching
        # (We keep original_segments as context for style; alignment correctness uses paragraphs_tokens.)

    final_text = reconstruct_document(paragraphs_tokens)

    # Final report
    final_segments = extract_segments(final_text)
    final_signals = [sentence_signature(s.text) for s in final_segments]
    final_dists = [syntactic_distance(sig, canonical) for sig in final_signals]
    final_avg_dist = sum(final_dists) / (len(final_dists) or 1)

    return final_text, {
        "canonical_constraints": constraints,
        "canonical_profile": canonical,
        "report_iters": report_iters,
        "final_avg_canonical_syntactic_distance": final_avg_dist,
    }


# -------------------------
# CLI / quick test
# -------------------------

if __name__ == "__main__":
    sample = """This   is a   test doc. it has weird spacing , and inconsistent punctuation!
Second sentence: "quotes may be unbalanced.
Third sentence has (parentheses   with no closing
Fourth sentence is fine."""

    aligned, meta = align_document(sample, llm=MockLLMBackend(), config=AlignmentConfig(max_iters=3))
    print("=== ORIGINAL ===")
    print(sample)
    print("\n=== ALIGNED ===")
    print(aligned)
    print("\n=== REPORT ===")
    for r in meta["report_iters"]:
        print(r)
    print("Final avg distance:", meta["final_avg_canonical_syntactic_distance"])
