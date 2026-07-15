"""
llm_emphasis.py

A lightweight, game-design-friendly Python concept of an LLM that uses
"communicative emphasis"—i.e., it explicitly models which tokens/segments
should be stressed (semantics) vs. supported (context) vs. bridged (coherence).

This is NOT a full neural LLM. It is a compact computational framework that
*resembles* how an emphasis-aware generator can be built.

Core ideas:
- Segment-level emphasis weights (content importance / rhetorical force)
- Token-level emphasis shaping (length, salience, attention-like scaling)
- A tiny "planning + decoding" loop (draft → emphasize → finalize)
- Communicative objectives: clarity, persuasion, coherence, brevity
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import math
import random


# -----------------------------
# Utility
# -----------------------------

def softmax(xs: List[float], temperature: float = 1.0) -> List[float]:
    if not xs:
        return []
    t = max(1e-9, temperature)
    m = max(xs)
    exps = [math.exp((x - m) / t) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


# -----------------------------
# Data structures
# -----------------------------

@dataclass
class Segment:
    """A segment of text with a role in communication."""
    text: str
    role: str  # one of: "emphasis", "support", "bridge"
    keywords: List[str]


@dataclass
class CommunicativeGoal:
    """How the generator should behave."""
    clarity: float = 0.65      # prioritize understandable output
    persuasion: float = 0.25   # prioritize rhetorical force
    coherence: float = 0.80    # prioritize logical linkage
    brevity: float = 0.35      # prioritize shorter output


# -----------------------------
# Emphasis model
# -----------------------------

class CommunicativeEmphasisModel:
    """
    Emphasis-aware scoring that assigns weights to segments and tokens.

    Conceptual mapping:
    - "communicative emphasis" = explicit rhetorical control layer
    - segment weights influence token sampling (attention-like scaling)
    - goals shape how emphasis is distributed
    """

    def __init__(self, vocab: List[str], seed: int = 42):
        self.vocab = vocab
        self.rng = random.Random(seed)

    def keyword_overlap(self, seg: Segment, token: str) -> float:
        if not seg.keywords:
            return 0.0
        t = token.lower().strip()
        keys = [k.lower().strip() for k in seg.keywords]
        return 1.0 if t in keys else 0.0

    def role_bias(self, role: str, goal: CommunicativeGoal) -> float:
        # Higher = more emphasis force
        if role == "emphasis":
            return 0.70 + 0.30 * goal.persuasion
        if role == "support":
            return 0.45 + 0.25 * goal.clarity
        if role == "bridge":
            return 0.55 + 0.30 * goal.coherence
        return 0.50

    def segment_weight(self, seg: Segment, goal: CommunicativeGoal) -> float:
        # Weight based on:
        #  - role bias
        #  - keyword density (salience)
        #  - brevity penalty (avoid too much)
        text_len = max(1, len(seg.text.split()))
        keyword_density = len(seg.keywords) / max(1, text_len)
        role = self.role_bias(seg.role, goal)

        # Brevity: larger segments get slightly down-weighted
        brevity_pen = 1.0 - 0.35 * goal.brevity * clamp(text_len / 25.0, 0.0, 1.0)

        # Combine
        w = role * (0.75 + 0.75 * keyword_density) * brevity_pen
        return clamp(w, 0.05, 2.0)

    def token_emphasis_logits(
        self,
        segments: List[Segment],
        goal: CommunicativeGoal,
        token: str
    ) -> float:
        """
        Produce a logit-like score for token selection conditioned on emphasis.

        This is a toy "attention summation":
          logit(token) ~ Σ_seg (weight_seg * overlap(seg, token))
                        + coherence baseline from bridge roles
        """
        token_l = token.lower().strip()
        score = 0.0

        for seg in segments:
            w_seg = self.segment_weight(seg, goal)

            overlap = self.keyword_overlap(seg, token_l)
            if seg.role == "bridge":
                # Bridge roles contribute to coherence even without direct keyword overlap
                bridge_bonus = 0.12 * goal.coherence
            else:
                bridge_bonus = 0.0

            score += w_seg * (1.2 * overlap + bridge_bonus)

        # A slight clarity bias encourages "plain" tokens:
        # (In a real model you'd use a language prior; here we approximate.)
        if token_l in {"the", "and", "to", "of", "a", "in", "is", "are", "it"}:
            score += 0.08 * goal.clarity

        return score

    def sample_token(
        self,
        segments: List[Segment],
        goal: CommunicativeGoal,
        temperature: float = 0.8
    ) -> str:
        logits = [self.token_emphasis_logits(segments, goal, tok) for tok in self.vocab]
        probs = softmax(logits, temperature=temperature)
        # Sample from distribution
        r = self.rng.random()
        c = 0.0
        for tok, p in zip(self.vocab, probs):
            c += p
            if r <= c:
                return tok
        return self.vocab[-1]


# -----------------------------
# Planning + decoding loop (toy LLM concept)
# -----------------------------

class EmphasisLLM:
    """
    A communicative emphasis "LLM concept":
    - Plan segments (draft semantic content)
    - Emphasize tokens using a rhetorical control layer
    - Decode final text via token sampling + templated rendering
    """

    def __init__(self, model: CommunicativeEmphasisModel, seed: int = 7):
        self.model = model
        self.rng = random.Random(seed)

    def _make_segments(self, prompt: str) -> List[Segment]:
        """
        Simple heuristic segmenter: in a real LLM this is learned.
        Here we use punctuation + keywords to create emphasis zones.
        """
        p = prompt.strip()
        words = [w.strip(".,!?;:").lower() for w in p.split()]
        # naive keyword extraction: top frequent-ish words
        freq: Dict[str, int] = {}
        for w in words:
            if len(w) >= 3:
                freq[w] = freq.get(w, 0) + 1
        top = sorted(freq, key=freq.get, reverse=True)[:6]

        # Roles:
        # - emphasis: headline / thesis-like token set
        # - support: explanation tokens
        # - bridge: connective tokens
        emphasis_text = f"{p}"
        support_text = f"Key idea: " + " ".join(top) if top else "Key idea: clarity"
        bridge_text = "So the next step is to connect that to the whole message."

        return [
            Segment(text=emphasis_text, role="emphasis", keywords=top),
            Segment(text=support_text, role="support", keywords=top[:3]),
            Segment(text=bridge_text, role="bridge", keywords=top[3:5]),
        ]

    def generate(
        self,
        prompt: str,
        goal: CommunicativeGoal = CommunicativeGoal(),
        max_tokens: int = 34,
        temperature: float = 0.9
    ) -> str:
        segments = self._make_segments(prompt)

        # "Draft" stage: sample a short token stream biased by emphasis.
        stream: List[str] = []
        for _ in range(max_tokens):
            tok = self.model.sample_token(segments, goal, temperature=temperature)
            stream.append(tok)

        # Render stage: turn token stream into readable text.
        # We'll also force a mild structure if emphasis is high.
        emphasis_level = self.model.segment_weight(segments[0], goal)
        emphasis_level_norm = clamp(emphasis_level / 2.0, 0.0, 1.0)

        # Create a rhetorical rendering using the original prompt.
        # This keeps it "communicative emphasis" rather than purely random tokens.
        base = prompt.strip()
        if emphasis_level_norm > 0.55:
            # More declarative, stress markers
            rendered = f"★ {base}\n\nThen: " + " ".join(stream[: max(8, max_tokens // 2)])
        else:
            rendered = f"{base}\n\nThen: " + " ".join(stream[: max(8, max_tokens // 2)])

        # Clean up spacing around punctuation if any tokens include punctuation
        rendered = rendered.replace("  ", " ").strip()
        return rendered


# -----------------------------
# Demo / quick test
# -----------------------------

def build_toy_vocab() -> List[str]:
    # A small toy vocabulary.
    # Add more tokens to make output richer.
    return [
        "clarity", "coherence", "emphasis", "persuasion", "bridge", "support",
        "therefore", "however", "so", "because", "next", "key", "idea", "message",
        "the", "and", "to", "of", "a", "in", "is", "are", "it", "you", "we",
        "strong", "important", "simple", "precise", "together", "focus", "now",
        "understand", "connect", "explain", "learn", "write", "think", "answer",
        "truth", "meaning", "intent", "signal", "tone"
    ]


if __name__ == "__main__":
    vocab = build_toy_vocab()
    model = CommunicativeEmphasisModel(vocab=vocab, seed=42)
    llm = EmphasisLLM(model=model, seed=7)

    prompt = "Generate a concept of an LLM with communicative emphasis"
    goal = CommunicativeGoal(clarity=0.7, persuasion=0.35, coherence=0.85, brevity=0.25)

    print(llm.generate(prompt, goal=goal, max_tokens=28, temperature=0.85))
