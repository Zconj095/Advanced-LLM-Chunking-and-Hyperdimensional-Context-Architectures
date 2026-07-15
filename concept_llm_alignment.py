#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
concept_llm_alignment.py

A practical (game-dev / systems-science flavored) Python file that demonstrates
how an LLM can "properly communicate and connect the correct meaning with spoken
verbiage".

Core idea:
- Treat spoken words as a surface form (verbiage).
- Treat the intended meaning as a semantic state.
- Use an alignment loop: generate candidate utterances, score meaning alignment,
  then refine output to reduce semantic drift.

This file is self-contained and runnable. It does NOT call external LLM APIs;
instead it simulates an "LLM" with embeddings + meaning scoring.

Replace the FakeLLM with a real LLM call in your integration.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional


# -----------------------------
# Tiny "meaning space"
# -----------------------------

def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"\s+", " ", s)
    return s


def tokenize(s: str) -> List[str]:
    # simple tokenizer for demo
    s = normalize_text(s)
    s = re.sub(r"[^a-z0-9\s\-']", " ", s)
    return [t for t in s.split(" ") if t]


def bag_of_words(tokens: List[str], vocab: Dict[str, int]) -> List[float]:
    v = [0.0] * len(vocab)
    for t in tokens:
        if t in vocab:
            v[vocab[t]] += 1.0
    # L2 normalize
    norm = math.sqrt(sum(x*x for x in v)) or 1.0
    return [x / norm for x in v]


def dot(a: List[float], b: List[float]) -> float:
    return sum(x*y for x, y in zip(a, b))


# -----------------------------
# Meaning targets / intents
# -----------------------------

@dataclass(frozen=True)
class Intent:
    name: str
    # semantic "anchor" describing meaning rather than surface words
    semantic_signature: str


INTENTS: List[Intent] = [
    Intent("agreement", "i concur with the statement"),
    Intent("disagreement", "i oppose or do not concur"),
    Intent("clarification_question", "i need more information to understand"),
    Intent("instruction", "do this action now"),
    Intent("summary", "short restatement of main points"),
]


# -----------------------------
# Candidate generation (fake)
# -----------------------------

@dataclass
class Candidate:
    text: str
    meaning_score: float
    fluency_score: float
    final_score: float


class FakeLLM:
    """
    A stand-in for an LLM.
    Given an intended meaning, it proposes candidate utterances that are close in
    meaning-space but may vary in surface phrasing.
    """

    def __init__(self, vocab: Dict[str, int], rng: Optional[random.Random] = None):
        self.vocab = vocab
        self.rng = rng or random.Random(42)

        # "phrasal templates" mapping intent to typical verbiage
        self.templates: Dict[str, List[str]] = {
            "agreement": [
                "Yes, I agree with that.",
                "Absolutely, that makes sense.",
                "I concur—you're correct.",
            ],
            "disagreement": [
                "No, I don't agree with that.",
                "I disagree; that's not quite right.",
                "I can't accept that claim.",
            ],
            "clarification_question": [
                "Can you clarify what you mean?",
                "What exactly do you mean by that?",
                "Could you provide more details?",
            ],
            "instruction": [
                "Please do it now.",
                "Take the next step immediately.",
                "Execute the action as requested.",
            ],
            "summary": [
                "In short, the main idea is this.",
                "To summarize: the key points are X and Y.",
                "Overall, here's what we concluded.",
            ],
        }

    def propose_candidates(self, intent: Intent, k: int = 6) -> List[str]:
        base = self.templates[intent.name][:]
        # sprinkle small phrasing variations (surface form changes)
        # while preserving intended meaning via templates.
        variations = []
        for t in base:
            variations.append(t)
            # add mild variation
            if self.rng.random() < 0.7:
                variations.append(t.replace("Yes", "Sure").replace("Absolutely", "Indeed"))
            if self.rng.random() < 0.5:
                variations.append(t + " " + self.rng.choice(["Got it.", "Understood.", "Makes sense."]))
        # if need more than we have
        while len(variations) < k:
            variations.append(self.rng.choice(base))
        self.rng.shuffle(variations)
        return variations[:k]


# -----------------------------
# Scoring: semantic alignment & fluency
# -----------------------------

def semantic_embedding(text: str, vocab: Dict[str, int]) -> List[float]:
    tokens = tokenize(text)
    return bag_of_words(tokens, vocab)


def fluency_heuristic(text: str) -> float:
    """
    A toy fluency metric:
    - reward reasonable punctuation
    - reward not-too-short utterances
    """
    t = text.strip()
    words = tokenize(t)
    if not words:
        return 0.0

    length_score = min(1.0, len(words) / 10.0)
    has_period = 1.0 if t.endswith(".") else 0.6 if t.endswith("?") else 0.2
    has_capital = 1.0 if t[:1].isupper() else 0.6
    return 0.3 * length_score + 0.4 * has_period + 0.3 * has_capital


@dataclass
class AlignmentConfig:
    meaning_weight: float = 0.75
    fluency_weight: float = 0.25
    # "temperature" controls exploration (higher = more willingness to try diverse phrasing)
    temperature: float = 0.8


def align_meaning_to_verbiage(
    intended_intent: Intent,
    intended_meaning_text: str,
    candidates: List[str],
    vocab: Dict[str, int],
    cfg: AlignmentConfig,
) -> List[Candidate]:
    """
    Semantic alignment:
    - compute similarity between candidate semantic embedding and intended meaning embedding
    - then blend with fluency heuristic
    """
    intended_emb = semantic_embedding(intended_meaning_text, vocab)

    # Also anchor with intent's semantic signature to reduce weird matches.
    intent_emb = semantic_embedding(intended_intent.semantic_signature, vocab)

    out: List[Candidate] = []
    for c in candidates:
        cand_emb = semantic_embedding(c, vocab)

        # Similarity (cosine via dot because embeddings are L2-normalized)
        sim_meaning = dot(cand_emb, intended_emb)
        sim_intent = dot(cand_emb, intent_emb)

        # composite meaning alignment:
        meaning_score = 0.6 * sim_meaning + 0.4 * sim_intent

        # fluency:
        fluency_score = fluency_heuristic(c)

        final_score = cfg.meaning_weight * meaning_score + cfg.fluency_weight * fluency_score
        out.append(Candidate(c, meaning_score=meaning_score, fluency_score=fluency_score, final_score=final_score))

    out.sort(key=lambda x: x.final_score, reverse=True)
    return out


# -----------------------------
# Transpilation-like "assembly" loop
# -----------------------------

def constrained_refinement(
    intended_intent: Intent,
    intended_meaning_text: str,
    base_candidates: List[str],
    vocab: Dict[str, int],
    cfg: AlignmentConfig,
    iters: int = 2,
    topk: int = 3,
) -> str:
    """
    A loop that resembles: propose -> score -> refine.
    In a real system, refinement would call the LLM again using the score + errors.
    Here, we simulate refinement by re-ranking plus mild rewriting of the top candidates.
    """

    candidates = base_candidates[:]
    best = None

    for _ in range(iters):
        scored = align_meaning_to_verbiage(intended_intent, intended_meaning_text, candidates, vocab, cfg)
        best = scored[0]

        # If not "good enough", we produce slight surface adjustments:
        # (toy "repair" rules)
        improved: List[str] = []
        for cand in [s.text for s in scored[:topk]]:
            t = cand.strip()

            # repair surface markers based on intent type
            if intended_intent.name == "clarification_question" and "?" not in t:
                t = t + "?"
            if intended_intent.name == "instruction" and not re.search(r"\b(please|do|execute|take)\b", t.lower()):
                t = "Please " + t[0].lower() + t[1:]

            # small variations (romantic or style could be injected here)
            if random.random() < 0.15 * cfg.temperature:
                t = t + " (I mean it precisely.)"

            improved.append(t)

        # merge and proceed
        candidates = list(dict.fromkeys(improved + candidates))

    assert best is not None
    return best.text


# -----------------------------
# Demo / usage
# -----------------------------

def build_vocab() -> Dict[str, int]:
    # A small vocabulary sufficient for the demo.
    words = set()
    seed_texts = [i.semantic_signature for i in INTENTS] + [
        "i concur with the statement",
        "i oppose or do not concur",
        "i need more information to understand",
        "do this action now",
        "short restatement of main points",
        "yes i agree with that",
        "no i don't agree with that",
        "can you clarify what you mean",
        "please do it now",
        "to summarize the main idea",
        "understood got it makes sense",
    ]
    for s in seed_texts:
        for tok in tokenize(s):
            words.add(tok)

    words = sorted(words)
    return {w: idx for idx, w in enumerate(words)}


def example():
    vocab = build_vocab()
    rng = random.Random(7)
    llm = FakeLLM(vocab=vocab, rng=rng)

    cfg = AlignmentConfig(meaning_weight=0.78, fluency_weight=0.22, temperature=0.7)

    # Example scenario:
    # User wants: "instruction" with strong meaning intent
    intended_intent = Intent("instruction", "do this action now")
    intended_meaning_text = "The correct action is: execute the requested step immediately."

    base = llm.propose_candidates(intended_intent, k=8)
    best = constrained_refinement(
        intended_intent=intended_intent,
        intended_meaning_text=intended_meaning_text,
        base_candidates=base,
        vocab=vocab,
        cfg=cfg,
        iters=3,
        topk=3,
    )

    print("=== Intended meaning ===")
    print(intended_meaning_text)
    print("\n=== Selected verbiage ===")
    print(best)


if __name__ == "__main__":
    example()
