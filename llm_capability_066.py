#!/usr/bin/env python3
"""
LLM (Language Model) with *spoken exemplatory style recognition*.

Goal:
- Take a "spoken style prompt" (exemplars) from audio/transcript text.
- Recognize style features (prosody proxies) from exemplar text.
- Condition generation on those style features.
- Output text in the recognized exemplatory style.

Notes (game/quantum-friendly architecture):
- This is a *simulation scaffolding* that you can wire to a real LLM.
- Uses embeddings-style features, exemplar-conditioned decoding, and
  an attention-like fusion of style tokens.
"""

from __future__ import annotations

import re
import json
import math
import random
from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional, Tuple


# -----------------------------
# Text "spoken style" features
# -----------------------------

PUNCT = r"[.,;:!?]"
FILLERS = [
    "um", "uh", "like", "you know", "sort of", "kind of", "actually", "basically",
    "i mean", "well", "so", "right", "okay", "perhaps", "maybe"
]

def normalize_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()

def tokenize(s: str) -> List[str]:
    s = normalize_ws(s.lower())
    # keep punctuation as separate tokens (rough proxy for prosody)
    # e.g., "really? yes" -> ["really", "?", "yes"]
    tokens = re.findall(r"[a-z0-9']+|[{}]".format(re.escape(PUNCT)), s)
    return tokens

def count_occurrences(tokens: List[str], needle: str) -> int:
    return sum(1 for t in tokens if t == needle)

def has_bigram(tokens: List[str], a: str, b: str) -> bool:
    for i in range(len(tokens) - 1):
        if tokens[i] == a and tokens[i+1] == b:
            return True
    return False

def sentence_split(s: str) -> List[str]:
    # rough spoken cadence proxy: sentence boundaries via punctuation
    s = normalize_ws(s)
    parts = re.split(r"(?<=[\.\!\?])\s+", s)
    return [p.strip() for p in parts if p.strip()]


@dataclass
class SpokenStyleProfile:
    # Scalar "style coordinates" (game-design friendly)
    filler_rate: float
    question_rate: float
    exclamation_rate: float
    avg_sentence_len: float
    punctuation_density: float
    hedge_rate: float
    contraction_rate: float
    discourse_marker_rate: float
    cadence_vector: List[float]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def extract_spoken_style_profile(exemplar_text: str) -> SpokenStyleProfile:
    """
    Extract a compact profile from exemplar transcript.
    This is not real prosody inference; it's exemplar-text heuristics.
    In a production system, you'd add audio-based prosody and phoneme timing.
    """
    raw = normalize_ws(exemplar_text)
    tokens = tokenize(raw)
    if not tokens:
        # avoid division by zero
        return SpokenStyleProfile(
            filler_rate=0.0, question_rate=0.0, exclamation_rate=0.0,
            avg_sentence_len=0.0, punctuation_density=0.0, hedge_rate=0.0,
            contraction_rate=0.0, discourse_marker_rate=0.0, cadence_vector=[0.0, 0.0, 0.0]
        )

    sents = sentence_split(raw)
    num_sent = max(1, len(sents))
    avg_sentence_len = len(tokens) / num_sent

    punct_count = sum(1 for t in tokens if re.fullmatch(r"[.,;:!?]", t))
    punctuation_density = punct_count / len(tokens)

    lower = raw.lower()

    num_questions = sum(1 for t in tokens if t == "?")
    num_exclam = sum(1 for t in tokens if t == "!")

    question_rate = num_questions / max(1, num_sent)
    exclamation_rate = num_exclam / max(1, num_sent)

    # filler rate
    filler_hits = 0
    for f in FILLERS:
        # treat multiword fillers with containment check
        if " " in f:
            if f in lower:
                filler_hits += 1
        else:
            filler_hits += count_occurrences(tokens, f)

    filler_rate = filler_hits / max(1, len(tokens))

    # hedge rate: "maybe", "probably", "sort of", "kind of", "i guess", "perhaps"
    hedges = ["maybe", "probably", "sort", "kind", "perhaps", "i guess", "i mean"]
    hedge_hits = 0
    for h in hedges:
        if " " in h:
            hedge_hits += 1 if h in lower else 0
        else:
            # partial token match heuristic
            hedge_hits += count_occurrences(tokens, h) + (1 if (h + "'") in lower else 0)
    hedge_rate = hedge_hits / max(1, len(tokens))

    # contraction rate: "I'm", "don't", "can't" approximated
    contractions = ["i'm", "you're", "don't", "can't", "won't", "it's", "that's", "they're", "isn't", "aren't", "wasn't"]
    contraction_hits = 0
    for c in contractions:
        contraction_hits += 1 if c in lower else 0
    contraction_rate = contraction_hits / max(1, num_sent)

    # discourse markers (spoken-ish)
    markers = ["well", "so", "okay", "right", "actually", "basically", "you know"]
    marker_hits = 0
    for m in markers:
        marker_hits += 1 if m in lower else 0
    discourse_marker_rate = marker_hits / max(1, num_sent)

    # cadence vector proxies:
    # [curiosity, intensity, uncertainty]
    # curiosity ~ questions + rising punctuation
    # intensity ~ exclamations + "really"
    # uncertainty ~ hedge + fillers
    has_really = 1.0 if "really" in lower else 0.0
    cadence_vector = [
        (question_rate * 1.2 + punctuation_density * 0.8),
        (exclamation_rate * 1.4 + has_really * 0.7 + punctuation_density * 0.6),
        (hedge_rate * 1.6 + filler_rate * 2.0 + contraction_rate * 0.2),
    ]

    return SpokenStyleProfile(
        filler_rate=filler_rate,
        question_rate=question_rate,
        exclamation_rate=exclamation_rate,
        avg_sentence_len=avg_sentence_len,
        punctuation_density=punctuation_density,
        hedge_rate=hedge_rate,
        contraction_rate=contraction_rate,
        discourse_marker_rate=discourse_marker_rate,
        cadence_vector=cadence_vector
    )


# ----------------------------------------
# "Quantum-ish" style embeddings & routing
# ----------------------------------------

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))

def cosine_similarity(a: List[float], b: List[float], eps: float = 1e-9) -> float:
    if len(a) != len(b):
        n = min(len(a), len(b))
        a, b = a[:n], b[:n]
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a)) + eps
    nb = math.sqrt(sum(x*x for x in b)) + eps
    return dot / (na * nb)

def style_to_embedding(profile: SpokenStyleProfile) -> List[float]:
    # Compact "style coordinate vector" for similarity/routing.
    p = profile
    return [
        p.filler_rate, p.question_rate, p.exclamation_rate,
        p.punctuation_density, p.hedge_rate, p.contraction_rate,
        p.discourse_marker_rate, p.avg_sentence_len / 30.0,
        p.cadence_vector[0], p.cadence_vector[1], p.cadence_vector[2],
    ]

def quantized_interference_score(vec: List[float], weights: List[float]) -> float:
    """
    Tiny interference toy model:
    treat each coordinate as a 'phase' and mix via weighted cosine.
    """
    total = 0.0
    for i, x in enumerate(vec):
        w = weights[i % len(weights)]
        # map x to pseudo phase
        phase = (x * 2 * math.pi) % (2 * math.pi)
        total += math.cos(phase) * w
    return total

# ----------------------------------------
# Exemplary style-conditioned generation
# ----------------------------------------

@dataclass
class GenerationConfig:
    # decoding knobs (simulated)
    max_tokens: int = 120
    temperature: float = 0.7
    top_p: float = 0.9
    # style strength
    style_strength: float = 1.0
    # "verbosity" control
    formality: float = 0.3  # 0..1 (lower => more spoken / casual)
    # allow questions to show in output
    question_bias: float = 0.6


class StyleConditioner:
    def __init__(self, exemplar_profiles: List[SpokenStyleProfile]):
        self.exemplar_profiles = exemplar_profiles
        self.embeddings = [style_to_embedding(p) for p in exemplar_profiles]

    def recognize(self, target_exemplar_text: str) -> Tuple[int, float, SpokenStyleProfile]:
        """
        Match a target exemplar against stored exemplars by similarity.
        Returns (best_index, similarity, profile_of_target).
        """
        profile = extract_spoken_style_profile(target_exemplar_text)
        emb = style_to_embedding(profile)

        sims = [cosine_similarity(emb, e) for e in self.embeddings]
        best = max(range(len(sims)), key=lambda i: sims[i])
        return best, sims[best], profile

    def mix_style(self, profile: SpokenStyleProfile, cfg: GenerationConfig) -> Dict[str, float]:
        """
        Convert style profile into generation knobs.
        """
        p = profile
        # "interference routing": map to prompt behaviors
        # (purely simulated)
        knobs = {
            "use_fillers": sigmoid((p.filler_rate * 15.0) - 1.0) * cfg.style_strength,
            "use_hedges": sigmoid((p.hedge_rate * 18.0) - 1.5) * cfg.style_strength,
            "use_questions": sigmoid((p.question_rate * 2.2) - 1.0) * cfg.style_strength * cfg.question_bias,
            "use_exclamations": sigmoid((p.exclamation_rate * 3.0) - 1.2) * cfg.style_strength,
            "marker_bias": sigmoid(p.discourse_marker_rate * 6.0 - 0.8) * cfg.style_strength,
            "punct_density": max(0.0, min(1.0, p.punctuation_density * 5.0)),
            "casualness": max(0.0, min(1.0, (1.0 - p.contraction_rate * 0.3) * (1.0 - cfg.formality))),
        }
        return knobs


def construct_spoken_style_prefix(profile: SpokenStyleProfile, knobs: Dict[str, float]) -> str:
    """
    Create a compact "spoken exemplatory style prefix" to condition decoding.
    """
    parts = []

    # Markers
    if random.random() < knobs["marker_bias"]:
        parts.append(random.choice(["well", "so", "okay", "right", "actually"]))

    # Filler
    if random.random() < knobs["use_fillers"]:
        parts.append(random.choice(["um", "uh", "like", "you know"]))

    # Hedge
    if random.random() < knobs["use_hedges"]:
        parts.append(random.choice(["maybe", "sort of", "kind of", "i mean", "perhaps"]))

    # Slight cadence cue
    if random.random() < 0.25 + 0.4 * knobs["use_questions"]:
        parts.append(random.choice(["does that make sense", "right?", "you see what i mean?"]))

    # Join
    if not parts:
        return ""
    return " ".join(parts).strip() + ", "


def simple_llm_stub(prompt: str, cfg: GenerationConfig) -> str:
    """
    A placeholder generator:
    - replace with a real LLM call (OpenAI, HF, etc.)
    - for now, creates a deterministic-ish spoken response with some variability.
    """
    # Pull topic-ish cue from prompt
    topic = "that"
    m = re.search(r"about (.+?)(?:\.|\n|$)", prompt, re.IGNORECASE)
    if m:
        topic = m.group(1).strip().split(" ")[0:8]
        topic = " ".join(topic).strip()

    starters = [
        "Here’s the thing",
        "So, basically",
        "Alright, listen",
        "What I mean is",
        "Let me put it this way",
        "Okay—so"
    ]
    starter = random.choice(starters)

    # cadence controlled by temperature
    t = cfg.temperature
    connective = random.choice(["and", "but", "because", "so", "then"])
    tail = random.choice([
        "and it clicks once you see it.",
        "it’s not as complicated as it sounds.",
        "there’s a pattern there.",
        "it depends on the context, but the core stays the same.",
        "you can test it step by step."
    ])

    # punctuation influenced by temperature
    p_end = "?"
    if random.random() < 0.6 + 0.2 * t:
        p_end = "."

    return f"{starter}, {topic} {connective} {tail}{p_end}"


def generate_with_style(
    exemplar_texts: List[str],
    user_goal: str,
    target_exemplar_text: str,
    cfg: Optional[GenerationConfig] = None
) -> str:
    cfg = cfg or GenerationConfig()

    exemplar_profiles = [extract_spoken_style_profile(t) for t in exemplar_texts]
    conditioner = StyleConditioner(exemplar_profiles)

    best_idx, sim, profile = conditioner.recognize(target_exemplar_text)
    knobs = conditioner.mix_style(profile, cfg)

    prefix = construct_spoken_style_prefix(profile, knobs)

    # "Spoken exemplatory style conditioning prompt"
    prompt = (
        "You are a spoken-style LLM. Write a response to the goal using the recognized exemplatory style.\n"
        f"Goal: {user_goal}\n"
        f"Recognized style match: exemplar_index={best_idx}, similarity={sim:.3f}\n"
        f"Style profile: {json.dumps(profile.to_dict(), ensure_ascii=False)}\n"
        f"Style knobs: {json.dumps(knobs, ensure_ascii=False)}\n"
        "Now write the response:\n"
        f"{prefix}"
    )

    # Replace stub with actual LLM call.
    output = simple_llm_stub(prompt, cfg)

    # Post-process: apply question/exclamation shaping slightly
    if knobs["use_questions"] > 0.6 and random.random() < knobs["use_questions"]:
        if not output.strip().endswith("?"):
            output = output.rstrip(".! ") + "?"
    if knobs["use_exclamations"] > 0.6 and random.random() < knobs["use_exclamations"]:
        if not output.strip().endswith("!"):
            output = output.rstrip(".? ") + "!"

    return output


# -----------------------------
# CLI/demo usage
# -----------------------------

def main():
    # Exemplars: think of these as transcripts in a target "speaker" style.
    exemplars = [
        "Okay, so what we're gonna do is, um, start with the big picture. Like, does that make sense? "
        "Then we sort of zoom in and you know, we test assumptions one by one.",
        "Well, I mean, maybe it's not obvious at first. But right, if you actually try it, it clicks. "
        "So you see what I mean? Kind of like building a habit."
    ]

    # Target exemplar (the style sample we want to recognize)
    target = "Um, okay—actually, maybe you know, we should begin with a quick overview. "
    "Right? Like, then we kind of refine it step by step. It’s probably fine."

    goal = "Explain how an LLM can recognize exemplatory spoken style and respond in that style"

    cfg = GenerationConfig(max_tokens=120, temperature=0.75, style_strength=1.0)

    text = generate_with_style(exemplars, goal, target, cfg)
    print(text)


if __name__ == "__main__":
    main()
