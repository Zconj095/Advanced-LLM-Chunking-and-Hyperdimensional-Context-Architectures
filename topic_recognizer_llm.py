# topic_recognizer_llm.py
# Concept: "An LLM recognizing and understanding a verbal speaking topic"
#
# This file is a game-design / quantum-flavored architecture,
# but implemented with practical Python.
#
# It does:
#  1) Text normalization
#  2) Lightweight "LLM-like" topic feature extraction
#  3) Topic embedding (hashed bag-of-ngrams)
#  4) Similarity-based topic classification
#  5) Confidence estimation
#
# You can extend:
#  - Replace embed_text() with a real embedding model (OpenAI, sentence-transformers, etc.)
#  - Replace topic_memory with your own knowledge base

from __future__ import annotations

import re
import math
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional


# -----------------------------
# Utility: normalization
# -----------------------------

def normalize_text(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"[\u2019']", "'", text)  # normalize apostrophes
    text = re.sub(r"[^a-z0-9\s\-\']", " ", text)  # keep alnum, space, dash, apostrophe
    text = re.sub(r"\s+", " ", text).strip()
    return text


# -----------------------------
# Topic feature extraction (LLM-ish)
# -----------------------------
# In a true LLM, you'd rely on transformer embeddings + attention.
# Here we create "semantic-ish" features:
#  - keywords
#  - n-grams
#  - lightweight "intent" heuristics
#  - small "verbal structure" cues (questions, commands, sentiment-ish)
# This is enough to demonstrate topic recognition end-to-end.

QUESTION_RE = re.compile(r"\?\s*$")
COMMAND_RE = re.compile(r"^(please\s+|could you\s+|tell me\s+|show me\s+|explain\s+|give me\s+)", re.I)


@dataclass
class VerbalFeatures:
    intent: str
    is_question: bool
    has_command_cue: bool
    keywords: List[str]
    ngrams: List[str]


def extract_keywords(text: str, keyword_bank: Optional[List[str]] = None) -> List[str]:
    if keyword_bank is None:
        # Minimal keyword bank; extend as needed.
        keyword_bank = [
            "ai", "artificial", "model", "llm", "language", "transformer", "quantum", "hyperdimensional",
            "game", "design", "equation", "physics", "probability", "algorithm", "code",
            "music", "song", "emotion", "love", "romance",
            "weather", "forecast", "rain", "temperature",
            "finance", "stock", "market", "investment",
            "health", "medicine", "symptom", "sleep",
            "sports", "game", "team", "score",
            "recipe", "cook", "ingredients"
        ]

    tokens = set(text.split())
    hits = [kw for kw in keyword_bank if kw in tokens]
    # Also allow simple substring hits for multiword terms
    for kw in keyword_bank:
        if kw not in hits and kw.replace(" ", "") in text.replace(" ", ""):
            hits.append(kw)
    return sorted(set(hits))


def extract_ngrams(text: str, n_min: int = 2, n_max: int = 3, max_total: int = 80) -> List[str]:
    words = text.split()
    out: List[str] = []
    for n in range(n_min, n_max + 1):
        for i in range(0, len(words) - n + 1):
            out.append(" ".join(words[i : i + n]))
    # Cap size for efficiency
    return out[:max_total]


def extract_verbal_features(text: str) -> VerbalFeatures:
    raw = text.strip()
    is_question = bool(QUESTION_RE.search(raw))
    has_command_cue = bool(COMMAND_RE.match(raw))

    if is_question:
        intent = "question"
    elif has_command_cue:
        intent = "request"
    else:
        intent = "statement"  # fallback

    keywords = extract_keywords(text)
    ngrams = extract_ngrams(text)

    return VerbalFeatures(
        intent=intent,
        is_question=is_question,
        has_command_cue=has_command_cue,
        keywords=keywords,
        ngrams=ngrams,
    )


# -----------------------------
# Topic embedding (hashed bag of ngrams)
# -----------------------------
# This is a deterministic "embedding" that behaves like a vector space.
# Replace with real embeddings for production.

def stable_hash(s: str) -> int:
    # Deterministic small hash for vector indexing
    # (Not cryptographic; just stable.)
    h = 2166136261
    for ch in s:
        h ^= ord(ch)
        h *= 16777619
        h &= 0xFFFFFFFF
    return h


def embed_text(text: str, dim: int = 256) -> List[float]:
    """
    Convert text into a normalized vector using hashed bag-of-ngrams + keywords.
    """
    feats = extract_verbal_features(text)

    vec = [0.0] * dim

    # Weight scheme (simple but effective)
    # keywords weigh more than ngrams
    for kw in feats.keywords:
        idx = stable_hash("kw:" + kw) % dim
        vec[idx] += 2.0

    for ng in feats.ngrams:
        idx = stable_hash("ng:" + ng) % dim
        vec[idx] += 1.0

    # Intent cue
    intent = feats.intent
    idx = stable_hash("intent:" + intent) % dim
    vec[idx] += 1.5

    # L2 normalize
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    vec = [v / norm for v in vec]
    return vec


def cosine_sim(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


# -----------------------------
# Topic memory / knowledge base
# -----------------------------

@dataclass
class Topic:
    name: str
    description: str
    exemplar_phrases: List[str]


def build_topic_memory(topics: List[Topic], dim: int = 256) -> Dict[str, List[float]]:
    memory: Dict[str, List[float]] = {}
    for t in topics:
        # Average embeddings over exemplars
        embeddings = [embed_text(normalize_text(p), dim=dim) for p in t.exemplar_phrases]
        avg = [0.0] * dim
        for e in embeddings:
            for i, v in enumerate(e):
                avg[i] += v
        # Normalize avg
        norm = math.sqrt(sum(v * v for v in avg)) or 1.0
        avg = [v / norm for v in avg]
        memory[t.name] = avg
    return memory


def confidence_from_scores(scores: Dict[str, float]) -> float:
    """
    Convert similarity scores into a pseudo-confidence:
    - take top score
    - compute softmax-like separation from others
    """
    vals = list(scores.values())
    if not vals:
        return 0.0
    # Softmax temperature
    temp = 0.08
    max_s = max(vals)
    exps = [math.exp((s - max_s) / temp) for s in vals]
    denom = sum(exps) or 1.0
    top_idx = vals.index(max(vals))
    p_top = exps[top_idx] / denom
    return float(p_top)


# -----------------------------
# LLM-like recognizer
# -----------------------------

@dataclass
class TopicRecognitionResult:
    topic: str
    description: str
    confidence: float
    candidate_scores: Dict[str, float]
    detected_intent: str
    normalized_transcript: str
    keywords: List[str]


class TopicRecognizer:
    def __init__(self, topics: List[Topic], dim: int = 256):
        self.dim = dim
        self.topics = {t.name: t for t in topics}
        self.topic_memory = build_topic_memory(topics, dim=dim)

    def recognize(self, transcript: str, top_k: int = 3) -> TopicRecognitionResult:
        norm = normalize_text(transcript)
        feats = extract_verbal_features(norm)
        query_vec = embed_text(norm, dim=self.dim)

        scores: Dict[str, float] = {}
        for name, topic_vec in self.topic_memory.items():
            scores[name] = cosine_sim(query_vec, topic_vec)

        # Rank
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        top = ranked[:max(1, min(top_k, len(ranked)))]

        best_topic_name, best_score = top[0]
        best_topic = self.topics[best_topic_name]

        conf = confidence_from_scores({k: v for k, v in ranked})

        # Candidate scores trimmed for output
        candidate_scores = {k: v for k, v in ranked}

        return TopicRecognitionResult(
            topic=best_topic.name,
            description=best_topic.description,
            confidence=conf,
            candidate_scores=candidate_scores,
            detected_intent=feats.intent,
            normalized_transcript=norm,
            keywords=feats.keywords,
        )


# -----------------------------
# Demo usage
# -----------------------------

def default_topics() -> List[Topic]:
    return [
        Topic(
            name="Quantum AI & Hyperdimensional Algorithms",
            description="Computational topics involving quantum behavior, hyperdimensional representations, and algorithmic cognition.",
            exemplar_phrases=[
                "quantum algorithm for hyperdimensional embeddings",
                "llm in quantum space and hyperdimension reasoning",
                "create equations using quantum probability and tensor states",
                "game design logic with hyperdimensional rules",
            ],
        ),
        Topic(
            name="Machine Learning & LLMs",
            description="General AI/ML topics focusing on language models, transformers, training, inference, and evaluation.",
            exemplar_phrases=[
                "how do transformers work in an llm",
                "language model topic recognition using embeddings",
                "explain inference and training for llms",
                "evaluate model performance metrics and loss",
            ],
        ),
        Topic(
            name="Game Design & Equations",
            description="Designing game systems using equations, mechanics, and mathematical modeling.",
            exemplar_phrases=[
                "design a combat mechanic with equations",
                "generate balanced stats using probability models",
                "equation system for quests and progression",
                "algorithm for skill cooldown and damage",
            ],
        ),
        Topic(
            name="Weather & Forecasting",
            description="Topics about weather, forecasts, rain, and temperature trends.",
            exemplar_phrases=[
                "tomorrow weather forecast and chance of rain",
                "is it going to rain today temperature",
                "sunny windy weather update",
            ],
        ),
        Topic(
            name="Health & Sleep",
            description="Topics related to health, symptoms, sleep routines, and wellness.",
            exemplar_phrases=[
                "how to improve sleep quality",
                "symptoms and what they might mean",
                "medicine and dosage discussion",
            ],
        ),
    ]


def main():
    recognizer = TopicRecognizer(default_topics(), dim=256)

    samples = [
        "Could you explain how an LLM recognizes and understands a verbal speaking topic?",
        "I want quantum probability and hyperdimensional embeddings to drive game mechanics.",
        "What's the weather tomorrow and will it rain in the evening?",
        "I need help designing equations for a progression system with balanced stats.",
    ]

    for s in samples:
        result = recognizer.recognize(s, top_k=3)
        print("\n=== Input ===")
        print(s)
        print("\n=== Recognition ===")
        print(json.dumps({
            "topic": result.topic,
            "confidence": round(result.confidence, 4),
            "detected_intent": result.detected_intent,
            "keywords": result.keywords,
            "candidate_scores": {k: round(v, 4) for k, v in result.candidate_scores.items()},
        }, indent=2))


if __name__ == "__main__":
    main()
