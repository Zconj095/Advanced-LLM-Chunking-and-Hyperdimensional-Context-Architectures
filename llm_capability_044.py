#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ENGLISH TRANSPILER / CONTEXT-AWARE VARIANT SELECTOR

Goal (game-design flavored, but practical):
Given an input sentence, estimate the best-fit language variant/register
and produce a “transpiled” output among:

- Old English (OE)
- Anglo-Saxon / Old English (A-S) (kept as a label alias)
- Modern English (ME: early modern / transitional)
- British English (BrE) old & modern (BrE_Old / BrE_Modern)
- American English (AmE) standardized
- Other dictionary forms (US/UK spelling, vocabulary, registers)

It also returns guidance like:
- which system to use for a given context (academic/creative/legal/dialogue)
- confidence scores
- feature attributions (token cues)

NOTE:
This is a *framework* with placeholder rules; historical English variation is
not fully “deterministically convertible” via short string rules. This file:
1) defines the concept and interfaces
2) implements a small, testable rule system for modern US/UK spelling
3) provides extensible hooks for richer linguistic models or corpora

If you want, I can extend it with:
- a real rule table for BrE/AmE substitutions
- Shakespeare/Early Modern heuristics
- a trained classifier interface (fastText/BERT) per variant
- dictionary-driven mapping for formal register differences
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import re
import math


# ----------------------------
# Core data structures
# ----------------------------

@dataclass
class Variant:
    key: str
    display: str
    family: str  # e.g., "historical", "modern_standard"
    era_hint: str  # e.g., "OE", "ME", "Modern"
    standard: str  # e.g., "standardized", "dialectal", "historical"
    description: str


@dataclass
class ContextProfile:
    domain: str  # "academic", "legal", "literary", "casual", "technical"
    audience: str  # "UK", "US", "international"
    formality: float  # 0..1 (0 casual, 1 formal)
    tense_bias: Optional[str] = None  # e.g. "past", "present"
    region_bias: Optional[str] = None  # "UK"/"US"/None


@dataclass
class CandidateResult:
    variant_key: str
    confidence: float
    reasons: List[str] = field(default_factory=list)
    output: Optional[str] = None


# ----------------------------
# Variant registry
# ----------------------------

VARIANTS: Dict[str, Variant] = {
    # Historical / Anglo-Saxon
    "OE": Variant(
        key="OE",
        display="Old English",
        family="historical",
        era_hint="OE",
        standard="historical",
        description="Anglo-Saxon stage; strong inflection and different lexicon."
    ),
    "A-S": Variant(
        key="A-S",
        display="Anglo-Saxon (alias of Old English)",
        family="historical",
        era_hint="OE-equivalent",
        standard="historical",
        description="Alias used for annotation; treated as OE for selection/transpile."
    ),
    # Modern-ish
    "ME": Variant(
        key="ME",
        display="Modern English (Early Modern / transitional)",
        family="historical_to_modern",
        era_hint="ME/EModE",
        standard="transitional",
        description="A heuristic bucket for Early Modern English style."
    ),
    # British
    "BrE_Old": Variant(
        key="BrE_Old",
        display="British English (older standard)",
        family="modern_standard",
        era_hint="older modern",
        standard="standardized",
        description="Older editorial conventions and British spelling preferences."
    ),
    "BrE_Modern": Variant(
        key="BrE_Modern",
        display="British English (modern standardized)",
        family="modern_standard",
        era_hint="modern",
        standard="standardized",
        description="Contemporary UK spelling and vocabulary choices."
    ),
    # American
    "AmE": Variant(
        key="AmE",
        display="American English (standardized)",
        family="modern_standard",
        era_hint="modern",
        standard="standardized",
        description="Contemporary US spelling and vocabulary choices."
    ),
}

# Optional “dictionary forms” you might treat as orthographic/register policies.
# This is for selecting which variant outputs you use when context is ambiguous.
DICTIONARY_FORMS = {
    # Spellings + style policies
    "UK_spelling": {"target": "BrE_Modern", "score_boost": 0.25},
    "US_spelling": {"target": "AmE", "score_boost": 0.25},
    # Register
    "formal_academic": {"target": "BrE_Modern", "score_boost": 0.08},
    # (Placeholder) add more dictionary-driven policies here.
}


# ----------------------------
# Heuristic feature extraction
# ----------------------------

_WORD = r"[A-Za-z]+(?:'[A-Za-z]+)?"
TOKEN_RE = re.compile(_WORD)


def normalize_text(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def tokenize(s: str) -> List[str]:
    return [t.lower() for t in TOKEN_RE.findall(s)]


def detect_us_uk_cues(tokens: List[str]) -> Tuple[int, int, List[str]]:
    """
    Lightweight cues:
    - our/ours/center/colour/theatre/organize/defence/etc.
    - -ize vs -ise
    - -or vs -our (color/colour)
    """
    us_cues = {
        "color", "colors", "colored", "coloring",
        "center", "centered", "centering",
        "organize", "organized", "organizing",
        "analyze", "analyzed", "analyzing",
        "realize", "realized", "realizing",
        "defense", "defenseless",
        "favor", "favorite",
        "meter",  # sometimes
        "theater", "theaters",
    }
    uk_cues = {
        "colour", "colours", "coloured", "colouring",
        "centre", "centred", "centering",
        "organise", "organised", "organising",
        "analyse", "analysed", "analysing",
        "realise", "realised", "realising",
        "defence", "defenceless",
        "favour", "favourite",
        "metre",
        "theatre", "theatres",
    }

    us_hits = 0
    uk_hits = 0
    reasons = []

    for tok in tokens:
        if tok in us_cues:
            us_hits += 1
            reasons.append(f"US cue token: '{tok}'")
        if tok in uk_cues:
            uk_hits += 1
            reasons.append(f"UK cue token: '{tok}'")

    return us_hits, uk_hits, reasons


def detect_historical_cues(text: str, tokens: List[str]) -> Tuple[float, List[str]]:
    """
    Heuristics for “older English” vibe:
    - 'thou/thee/thine/ye/forsooth/ere/hath' etc.
    - archaic modals: 'mayst', 'canst'
    - OE-like markers are extremely hard; we keep it simple:
      we detect if someone is intentionally using archaic tokens.
    """
    tokens_set = set(tokens)
    archaic_tokens = {
        "thou", "thee", "thine", "ye", "hath", "hast",
        "mayst", "canst", "wilt", "wouldst", "shouldst",
        "ere", "whilst", "forsooth", "wherefore",
        "hence", "oft", "amongst",
        "saith", "quoth", "prithee"
    }
    oe_tokens = {"þ", "ð", "æ", "ǣ"}  # very approximate: special chars
    early_modern_hits = len([t for t in tokens_set if t in archaic_tokens])
    oe_hits = sum(1 for ch in oe_tokens if ch in text)

    score = 0.0
    reasons: List[str] = []
    if early_modern_hits > 0:
        score += min(0.35, 0.08 * early_modern_hits)
        reasons.append(f"Early-modern/archaic cues: {early_modern_hits} hits")
    if oe_hits > 0:
        score += min(0.6, 0.25 + 0.25 * oe_hits)
        reasons.append(f"OE-character cues present ({oe_hits} symbols matched)")
    return score, reasons


# ----------------------------
# Transpilation rules (modern orthography)
# ----------------------------

US_TO_UK = {
    "color": "colour",
    "colors": "colours",
    "colored": "coloured",
    "coloring": "colouring",
    "center": "centre",
    "centered": "centred",
    "centering": "centering",  # sometimes same spelling in UK
    "organize": "organise",
    "organized": "organised",
    "organizing": "organising",
    "analyze": "analyse",
    "analyzed": "analysed",
    "analyzing": "analysing",
    "realize": "realise",
    "realized": "realised",
    "realizing": "realising",
    "defense": "defence",
    "favor": "favour",
    "favorite": "favourite",
    "theater": "theatre",
}

UK_TO_US = {v: k for k, v in US_TO_UK.items()}

# -ise/-ize endings (heuristic; may overreach)
def convert_spelling(text: str, mapping: Dict[str, str]) -> Tuple[str, List[str]]:
    reasons: List[str] = []

    def repl(match: re.Match) -> str:
        word = match.group(0)
        lower = word.lower()
        if lower in mapping:
            out = mapping[lower]
            # Preserve capitalization
            if word[0].isupper():
                out = out[:1].upper() + out[1:]
            reasons.append(f"{word}->{out}")
            return out
        return word

    # word-boundary replacement
    pattern = re.compile(rf"\b({_WORD})\b", flags=re.IGNORECASE)
    new_text = pattern.sub(repl, text)
    return new_text, reasons


# ----------------------------
# Context-aware selector
# ----------------------------

def variant_score(text: str, ctx: ContextProfile) -> List[CandidateResult]:
    tokens = tokenize(text)
    us_hits, uk_hits, cue_reasons = detect_us_uk_cues(tokens)
    hist_score, hist_reasons = detect_historical_cues(text, tokens)

    # Base prior scores
    scores: Dict[str, float] = {k: 0.0 for k in VARIANTS.keys()}

    # Historical cues
    # - If OE-character cues, bias strongly to OE
    # - If archaic English cues (thou etc.), bias to ME
    scores["OE"] += hist_score * 0.90
    scores["A-S"] += hist_score * 0.80
    scores["ME"] += hist_score * 0.65

    # US/UK cues
    # normalize hits into confidence-ish range
    if us_hits or uk_hits:
        diff = us_hits - uk_hits
        # positive diff -> US
        scores["AmE"] += 0.35 + 0.10 * max(0, diff)
        scores["BrE_Modern"] += 0.35 + 0.10 * max(0, -diff)
        scores["BrE_Old"] += 0.12 + 0.04 * max(0, -diff)  # weaker, placeholder

    # Context: audience bias
    if ctx.audience.upper() == "US":
        scores["AmE"] += 0.18 + 0.12 * (0.5 - abs(ctx.formality - 0.65))
    if ctx.audience.upper() == "UK":
        scores["BrE_Modern"] += 0.18 + 0.12 * (0.5 - abs(ctx.formality - 0.65))
        scores["BrE_Old"] += 0.10

    # Context domain: academic often nudges toward standard modern variants
    if ctx.domain in {"academic", "technical"}:
        scores["BrE_Modern"] += 0.10
        scores["AmE"] += 0.10

    if ctx.domain in {"legal"}:
        # legal writing tends to keep standards; slightly modern UK/US
        scores["BrE_Modern"] += 0.06
        scores["AmE"] += 0.06

    if ctx.domain in {"literary"} and hist_score > 0.05:
        scores["ME"] += 0.12

    # Small penalty if nothing detected (keep distribution stable)
    # and later normalize.
    # We'll collect reasons.
    max_score = max(scores.values()) if scores else 1.0
    if max_score <= 0:
        # default fallback based on audience
        if ctx.audience.upper() == "UK":
            scores["BrE_Modern"] = 0.25
        elif ctx.audience.upper() == "US":
            scores["AmE"] = 0.25
        else:
            scores["BrE_Modern"] = 0.20
            scores["AmE"] = 0.20
            scores["ME"] = 0.05

    # Build candidate list + reasons
    candidates: List[CandidateResult] = []
    for k, v in scores.items():
        if v <= 0:
            continue
        reasons = []
        if k in {"OE", "A-S"} and hist_score > 0:
            reasons += hist_reasons
        if k in {"ME"} and hist_score > 0:
            reasons += [f"Archaic-literary fit (from cue score {hist_score:.2f})"] + hist_reasons
        if k in {"AmE", "BrE_Modern", "BrE_Old"} and (us_hits or uk_hits):
            reasons += cue_reasons

        candidates.append(CandidateResult(variant_key=k, confidence=v, reasons=reasons))

    # Normalize confidences to sum=1
    total = sum(c.confidence for c in candidates) or 1.0
    for c in candidates:
        c.confidence = c.confidence / total

    # Sort best-first
    candidates.sort(key=lambda x: x.confidence, reverse=True)
    return candidates


# ----------------------------
# Transpilation pipeline
# ----------------------------

def transpile_to_variant(text: str, variant_key: str) -> Tuple[str, List[str]]:
    """
    Practical rules:
    - OE/A-S/ME/British-old: we do NOT attempt a real OE generator here.
      We provide a scaffold that you can replace with:
        - rule sets from a historical grammar
        - corpus-based rewrite models
        - external libraries
    - For BrE/AmE: apply spelling/vocab swaps (small set).
    """
    t = normalize_text(text)
    reasons: List[str] = []

    if variant_key == "AmE":
        # Convert UK->US
        t2, r = convert_spelling(t, UK_TO_US)
        t = t2
        reasons += r
        return t, reasons

    if variant_key in {"BrE_Modern", "BrE_Old"}:
        # Convert US->UK
        t2, r = convert_spelling(t, US_TO_UK)
        t = t2
        reasons += r
        return t, reasons

    if variant_key in {"OE", "A-S"}:
        # Placeholder: produce an “annotated” approximation
        # Real OE requires much more than orthography changes.
        # We keep a compact scaffold:
        stub = (
            "[OE-ASSIST MODE]\n"
            "This framework can select Old English, but true OE generation\n"
            "requires a historical morphology + lexicon system.\n\n"
            f"Original: {text}"
        )
        return stub, ["Historical generation not implemented (scaffold only)."]

    if variant_key == "ME":
        stub = (
            "[ME-ASSIST MODE]\n"
            "This framework can select Early Modern-ish style, but true\n"
            "conversion requires archaic lexicon + grammar rules.\n\n"
            f"Original: {text}"
        )
        # fix string literal newline issue
        stub = stub.replace("\n            ", "\n")
        return stub, ["Early-modern generation not implemented (scaffold only)."]

    return t, ["Unknown variant; no changes applied."]


def select_and_transpile(text: str, ctx: ContextProfile, top_k: int = 3) -> List[CandidateResult]:
    candidates = variant_score(text, ctx)

    # Transpile top_k candidates only
    for c in candidates[:top_k]:
        out, reasons = transpile_to_variant(text, c.variant_key)
        c.output = out
        # merge reasons
        if reasons:
            c.reasons = (c.reasons or []) + ["Transpile signals: " + ", ".join(reasons)]

    return candidates[:top_k]


# ----------------------------
# Example usage
# ----------------------------

def _demo():
    samples = [
        ("We should organize the color center by tomorrow.", ContextProfile(domain="technical", audience="US", formality=0.6)),
        ("We should organise the colour centre by tomorrow.", ContextProfile(domain="technical", audience="UK", formality=0.6)),
        ("Thou art wise, and hath great power in thine hands.", ContextProfile(domain="literary", audience="UK", formality=0.8)),
        ("þa ǣrest wæs hit geworden (hē sprecð).", ContextProfile(domain="academic", audience="international", formality=0.9)),
    ]

    for text, ctx in samples:
        print("=" * 80)
        print("INPUT:", text)
        print("CTX:", ctx)
        results = select_and_transpile(text, ctx, top_k=3)
        for r in results:
            print(f"- {r.variant_key} conf={r.confidence:.3f}")
            print("  reasons:", "; ".join(r.reasons[:4]) if r.reasons else "[]")
            print("  output:", (r.output[:140] + "...") if r.output and len(r.output) > 140 else r.output)


if __name__ == "__main__":
    _demo()
