# llm_style_crossref.py
"""
Concept: LLM Cross-Referencing of Speaking Styles
===================================================

Goal
----
Given (a) a target style description and (b) a candidate utterance,
compute style-alignment scores and cross-reference how strongly the
utterance matches multiple speaking-style "facets".

This is a *game/AI design friendly* abstraction:
- Style facets are represented as vectors of behavioral dimensions.
- Cross-reference uses similarity + uncertainty gating.
- The system returns:
  1) per-facet match scores
  2) an overall style alignment score
  3) a suggested rewriting "prompt plan" (no real LLM calls here)

Notes
-----
- This module is self-contained: it uses heuristic embeddings via
  hashing/bag-of-phrases + simple feature extraction. In production,
  replace `embed_text()` with real embeddings (e.g., sentence-transformers).
"""

from __future__ import annotations

import math
import re
import hashlib
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional


# -----------------------------
# Utilities
# -----------------------------

def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def stable_hash_token(token: str) -> int:
    h = hashlib.sha1(token.encode("utf-8")).hexdigest()
    return int(h[:8], 16)


def embed_text(text: str, dim: int = 256) -> List[float]:
    """
    Lightweight deterministic embedding:
    - tokenizes
    - projects tokens into a fixed random-ish space (via stable hashing)
    - returns L2-normalized vector
    """
    text = normalize_text(text)
    tokens = re.findall(r"[a-z0-9']+", text)

    vec = [0.0] * dim
    if not tokens:
        return vec

    for t in tokens:
        idx = stable_hash_token(t) % dim
        # signed contribution based on another stable hash bit
        sign = 1.0 if (stable_hash_token(t + "_s") % 2 == 0) else -1.0
        vec[idx] += sign

    # L2 normalize
    norm = math.sqrt(sum(v * v for v in vec)) + 1e-12
    return [v / norm for v in vec]


def cosine(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def softmax(xs: List[float], temp: float = 1.0) -> List[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp((x - m) / max(temp, 1e-9)) for x in xs]
    z = sum(exps) + 1e-12
    return [e / z for e in exps]


# -----------------------------
# Speaking Style Model (Facet-based)
# -----------------------------

@dataclass(frozen=True)
class StyleFacet:
    """
    A facet represents a speaking "behavior".
    Example facets:
      - formality
      - warmth
      - concision
      - hedging
      - rhetorical flair
      - technicality
    """
    name: str
    # exemplar phrases or cues associated with the facet
    cues: Tuple[str, ...]
    # optional weight (how much this facet matters)
    weight: float = 1.0


@dataclass
class StyleProfile:
    """
    A profile is a set of facets for a target style.
    """
    style_name: str
    facets: Tuple[StyleFacet, ...]

    def all_cues(self) -> List[str]:
        cues = []
        for f in self.facets:
            cues.extend(list(f.cues))
        return cues


@dataclass
class FacetScore:
    facet: StyleFacet
    match: float          # similarity-like score [0,1]
    confidence: float    # confidence gate [0,1]
    evidence: List[str] # matched cue snippets


@dataclass
class CrossRefResult:
    style_name: str
    overall_alignment: float
    facet_scores: List[FacetScore]
    recommended_plan: List[str]


# -----------------------------
# Heuristic Evidence Matching
# -----------------------------

def extract_evidence(text: str, cues: Tuple[str, ...]) -> List[str]:
    text_n = normalize_text(text)
    evidence = []
    for cue in cues:
        cue_n = normalize_text(cue)
        # simple substring match for "cue" phrases
        if cue_n and cue_n in text_n:
            evidence.append(cue)
    # If nothing matched, do a weaker token overlap fallback
    if not evidence:
        tokens = set(re.findall(r"[a-z0-9']+", text_n))
        for cue in cues:
            cue_tokens = set(re.findall(r"[a-z0-9']+", cue_n))
            if cue_tokens and len(tokens.intersection(cue_tokens)) >= 2:
                evidence.append(cue)
    return evidence


def facet_alignment_score(text: str, facet: StyleFacet, cue_weight_scale: float = 1.0) -> Tuple[float, float, List[str]]:
    """
    Compute:
      - match: similarity between text embedding and facet cue embedding
      - confidence: evidence strength / cue coverage
    """
    cues = facet.cues
    evidence = extract_evidence(text, cues)

    # Embedding-based match: compare text to combined cue embedding
    cue_blob = " ".join(cues)
    v_text = embed_text(text)
    v_cues = embed_text(cue_blob)

    sim = cosine(v_text, v_cues)  # can be [-1,1] in this crude embedding
    # map to [0,1]
    match = (sim + 1.0) / 2.0

    # confidence gating:
    # evidence_count relative to number of cues present in the facet
    evidence_count = len(evidence)
    coverage = evidence_count / max(len(cues), 1)

    # a smooth "confidence" curve
    confidence = 1.0 - math.exp(-cue_weight_scale * (evidence_count + 0.25))
    confidence = max(0.0, min(1.0, confidence))

    # if coverage is tiny, confidence should drop even if embedding similarity is high
    # to avoid false positives
    confidence *= (0.35 + 0.65 * coverage)

    return match, confidence, evidence


# -----------------------------
# Cross-Referencing Engine
# -----------------------------

def cross_reference_style(
    text: str,
    target: StyleProfile,
    facet_importance_temp: float = 0.75,
) -> CrossRefResult:
    """
    For each facet:
      - compute match similarity
      - compute confidence gate
    Overall alignment:
      - uncertainty-aware weighted sum:
          score_i := w_i * match_i
          gated by confidence_i
    """
    facet_scores: List[FacetScore] = []

    for facet in target.facets:
        match, conf, evidence = facet_alignment_score(text, facet)
        facet_scores.append(FacetScore(facet=facet, match=match, confidence=conf, evidence=evidence))

    # Weighted sum with confidence gating (and smooth normalization)
    raw_terms = []
    weights = []
    for fs in facet_scores:
        w = fs.facet.weight
        weights.append(w)
        raw_terms.append(w * fs.match * fs.confidence)

    # normalize by total weight (avoid overweight)
    denom = sum(weights) + 1e-12
    overall_alignment = sum(raw_terms) / denom

    # produce facet-driven plan (lightweight "prompt plan")
    # We pick the weakest facets and recommend specific rewrite behaviors.
    weakest = sorted(facet_scores, key=lambda x: x.match * x.confidence)[:min(3, len(facet_scores))]
    recommended_plan: List[str] = []
    for fs in weakest:
        if fs.match * fs.confidence < 0.55:
            recommended_plan.append(
                f"Adjust writing toward facet '{fs.facet.name}': "
                f"use cues like {list(fs.facet.cues)[:2]}; "
                f"reduce deviation found in current evidence ({len(fs.evidence)} cues)."
            )

    if not recommended_plan:
        recommended_plan.append("Maintain current style; only micro-edits for clarity and cadence.")

    return CrossRefResult(
        style_name=target.style_name,
        overall_alignment=overall_alignment,
        facet_scores=facet_scores,
        recommended_plan=recommended_plan,
    )


# -----------------------------
# Example Style Profiles
# -----------------------------

DEFAULT_PROFILES: Dict[str, StyleProfile] = {
    "formal-professional": StyleProfile(
        style_name="formal-professional",
        facets=(
            StyleFacet(
                name="formality",
                cues=("therefore", "accordingly", "pursuant", "kindly", "I would like to", "respectfully"),
                weight=1.2,
            ),
            StyleFacet(
                name="structure",
                cues=("first", "second", "in conclusion", "however", "moreover", "therefore"),
                weight=1.0,
            ),
            StyleFacet(
                name="hedging_low",
                cues=("it is", "we will", "the evidence indicates", "clearly", "must"),
                weight=0.9,
            ),
            StyleFacet(
                name="warmth_moderate",
                cues=("I appreciate", "thank you", "we can", "I understand", "respectfully"),
                weight=0.6,
            ),
        ),
    ),
    "friendly-casual": StyleProfile(
        style_name="friendly-casual",
        facets=(
            StyleFacet(
                name="warmth",
                cues=("hey", "thanks", "totally", "glad", "really", "love", "appreciate"),
                weight=1.2,
            ),
            StyleFacet(
                name="conversational",
                cues=("you know", "honestly", "let's", "kinda", "sorta", "by the way"),
                weight=1.0,
            ),
            StyleFacet(
                name="hedging_high",
                cues=("maybe", "might", "it seems", "probably", "I think", "could be"),
                weight=0.9,
            ),
            StyleFacet(
                name="conciseness_medium",
                cues=("quick", "short", "simple", "basically", "in short"),
                weight=0.6,
            ),
        ),
    ),
    "technical-precise": StyleProfile(
        style_name="technical-precise",
        facets=(
            StyleFacet(
                name="technicality",
                cues=("therefore", "algorithm", "model", "parameter", "constraint", "gradient", "loss", "inference"),
                weight=1.2,
            ),
            StyleFacet(
                name="precision_low_ambiguity",
                cues=("exactly", "strictly", "derive", "prove", "assume", "under these conditions"),
                weight=1.0,
            ),
            StyleFacet(
                name="structured_argument",
                cues=("given", "assume", "let", "then", "hence", "so we conclude"),
                weight=0.9,
            ),
            StyleFacet(
                name="hedging_low",
                cues=("we show", "we compute", "the result is", "it follows", "must"),
                weight=0.7,
            ),
        ),
    ),
}


# -----------------------------
# CLI-ish demo
# -----------------------------

def demo():
    sample = "Thanks! I think we can simplify this: first define the parameter, then compute the loss. However, the result might vary."
    target = DEFAULT_PROFILES["technical-precise"]
    result = cross_reference_style(sample, target)

    print(f"Target style: {result.style_name}")
    print(f"Overall alignment: {result.overall_alignment:.3f}\n")

    print("Facet scores:")
    for fs in result.facet_scores:
        print(
            f" - {fs.facet.name:22s} match={fs.match:.3f} conf={fs.confidence:.3f} "
            f"(evidence={len(fs.evidence)})"
        )

    print("\nRecommended plan:")
    for p in result.recommended_plan:
        print(f" - {p}")


if __name__ == "__main__":
    demo()
