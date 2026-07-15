"""
llm_style_correlator.py

Concept: An LLM that correlates the correct speaking style accurately within a conversation.
This is a *game-design-ready* "Style Correlator" module: given conversation context + a
target interlocutor/persona, it estimates style parameters (tone, formality, intent)
and generates the next response in the correlated style.

No magical feel: everything is implemented as probabilistic scoring and a small
style-embedding + decoding router.

How it works (high level):
1) Extract style-relevant features from the conversation.
2) Maintain a rolling "style state" (Bayesian-ish update / EMA).
3) Compute a style match score between candidate styles and desired target style.
4) Generate response with a style-conditioned system prompt (or template).
5) Provide diagnostics: correlation scores, chosen style vector, and confidence.

You can plug any real LLM in `generate_with_llm(...)`.
This file currently includes:
- style/state estimation
- candidate style routing
- lightweight feature extraction (heuristics)
- a Typescript-friendly JSON interface style output (optional)

Run:
  python llm_style_correlator.py
"""

from __future__ import annotations

import math
import json
import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Any


# ----------------------------
# Utilities
# ----------------------------

def softmax(xs: List[float], temperature: float = 1.0) -> List[float]:
    if not xs:
        return []
    t = max(temperature, 1e-9)
    m = max(xs)
    exps = [math.exp((x - m) / t) for x in xs]
    s = sum(exps) + 1e-12
    return [e / s for e in exps]


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


# ----------------------------
# Style Vector Model
# ----------------------------

@dataclass
class StyleVector:
    """
    Style dimensions (toy but useful):
      - formality: 0 informal -> 1 formal
      - warmth: 0 cold -> 1 warm
      - directness: 0 indirect -> 1 direct
      - verbosity: 0 concise -> 1 verbose
      - politeness: 0 blunt -> 1 polite
    """
    formality: float
    warmth: float
    directness: float
    verbosity: float
    politeness: float

    def as_list(self) -> List[float]:
        return [self.formality, self.warmth, self.directness, self.verbosity, self.politeness]

    @staticmethod
    def zeros() -> "StyleVector":
        return StyleVector(0, 0, 0, 0, 0)

    def lerp(self, other: "StyleVector", alpha: float) -> "StyleVector":
        a = clamp(alpha, 0.0, 1.0)
        return StyleVector(
            formality=self.formality + (other.formality - self.formality) * a,
            warmth=self.warmth + (other.warmth - self.warmth) * a,
            directness=self.directness + (other.directness - self.directness) * a,
            verbosity=self.verbosity + (other.verbosity - self.verbosity) * a,
            politeness=self.politeness + (other.politeness - self.politeness) * a,
        )

    def dot(self, other: "StyleVector") -> float:
        a = self.as_list()
        b = other.as_list()
        return sum(x * y for x, y in zip(a, b))


# ----------------------------
# Feature Extraction (Heuristic)
# ----------------------------

class StyleFeatureExtractor:
    """
    Converts text into style cues using lightweight heuristics.
    Replace this with real embeddings if you have an embedding model.
    """

    # Simple lexicons (you can expand):
    FORMAL_MARKERS = [
        "regarding", "pursuant", "therefore", "kindly", "moreover", "however",
        "i appreciate", "sincerely", "respectfully"
    ]
    POLITE_MARKERS = ["please", "thank you", "thanks", "would you", "could you", "appreciate"]
    WARM_MARKERS = ["love", "dear", "glad", "wonderful", "happy", "excited", "honestly"]
    DIRECT_MARKERS = ["i will", "you should", "do this", "answer:", "specifically", "directly"]
    HEDGES = ["maybe", "perhaps", "might", "could", "possibly", "i think"]

    def extract(self, text: str) -> StyleVector:
        text_l = text.lower()

        # Formality
        formal_hits = sum(1 for m in self.FORMAL_MARKERS if m in text_l)
        formality = clamp(formal_hits / 4.0, 0.0, 1.0)

        # Politeness
        polite_hits = sum(1 for m in self.POLITE_MARKERS if m in text_l)
        politeness = clamp(polite_hits / 3.0, 0.0, 1.0)

        # Warmth
        warm_hits = sum(1 for m in self.WARM_MARKERS if m in text_l)
        warmth = clamp(warm_hits / 3.0, 0.0, 1.0)

        # Directness vs hedging
        direct_hits = sum(1 for m in self.DIRECT_MARKERS if m in text_l)
        hedge_hits = sum(1 for m in self.HEDGES if m in text_l)
        # If hedges dominate, directness decreases
        directness = clamp(0.55 + 0.12 * direct_hits - 0.14 * hedge_hits, 0.0, 1.0)

        # Verbosity proxy: token length normalized
        # (toy metric: longer messages tend to be more verbose)
        words = re.findall(r"\b[\w']+\b", text_l)
        w = len(words)
        # Map ~ [5..60] -> [0..1]
        verbosity = clamp((w - 5) / 55.0, 0.0, 1.0)

        return StyleVector(
            formality=formality,
            warmth=warmth,
            directness=directness,
            verbosity=verbosity,
            politeness=politeness
        )


# ----------------------------
# Target Style Profiles
# ----------------------------

class StyleProfiles:
    """
    Defines "desired speaking styles" (personas / interlocutors).
    For game design, these are like loadouts.
    """

    def __init__(self):
        self.profiles: Dict[str, StyleVector] = {
            "coach_formal": StyleVector(formality=0.9, warmth=0.6, directness=0.75, verbosity=0.55, politeness=0.85),
            "friend_informal": StyleVector(formality=0.2, warmth=0.85, directness=0.65, verbosity=0.6, politeness=0.55),
            "support_agent": StyleVector(formality=0.6, warmth=0.75, directness=0.4, verbosity=0.7, politeness=0.9),
            "sharp_direct": StyleVector(formality=0.55, warmth=0.25, directness=0.9, verbosity=0.25, politeness=0.45),
            "academic_succinct": StyleVector(formality=0.85, warmth=0.35, directness=0.6, verbosity=0.3, politeness=0.8),
        }

    def get(self, name: str) -> StyleVector:
        if name not in self.profiles:
            # fallback neutral
            return StyleVector(0.5, 0.5, 0.5, 0.5, 0.5)
        return self.profiles[name]


# ----------------------------
# Style Correlation Engine
# ----------------------------

@dataclass
class CorrelationResult:
    target_profile: str
    style_state: StyleVector
    desired_style: StyleVector
    match_scores: Dict[str, float]
    chosen_profile: str
    confidence: float
    system_prompt: str


class StyleCorrelator:
    """
    Maintains a rolling style state from conversation history and correlates it
    with desired profile styles to pick the best style-conditioned prompt.
    """

    def __init__(
        self,
        extractor: Optional[StyleFeatureExtractor] = None,
        profiles: Optional[StyleProfiles] = None,
        ema_alpha: float = 0.35,
        temperature: float = 0.6
    ):
        self.extractor = extractor or StyleFeatureExtractor()
        self.profiles = profiles or StyleProfiles()
        self.ema_alpha = clamp(ema_alpha, 0.01, 0.99)
        self.temperature = temperature

        self.style_state = StyleVector.zeros()

    def update_from_message(self, message: str) -> StyleVector:
        obs = self.extractor.extract(message)
        self.style_state = self.style_state.lerp(obs, self.ema_alpha)
        return obs

    def compute_match(self, desired: StyleVector, observed: StyleVector) -> float:
        """
        Correlation-ish score:
          - maximize dot similarity
          - penalize absolute distance
        """
        dot = observed.dot(desired)
        # Normalize dot by magnitude-ish (toy)
        # Distance penalty:
        dist = sum(abs(a - b) for a, b in zip(observed.as_list(), desired.as_list())) / 5.0
        score = dot - 0.9 * dist
        return score

    def choose_profile(
        self,
        target_profile: str,
        candidate_profiles: Optional[List[str]] = None
    ) -> Tuple[str, Dict[str, float], float]:
        """
        target_profile: what the conversation "wants"
        candidate_profiles: what we can switch into
        """
        candidates = candidate_profiles or list(self.profiles.profiles.keys())
        desired = self.profiles.get(target_profile)

        # Score each candidate against the current observed style state + desired.
        # We treat "desired" as a guiding prior.
        scores: Dict[str, float] = {}
        for p in candidates:
            prof = self.profiles.get(p)
            # Combine correlation to observed + closeness to desired profile
            # (ensemble / mixture routing)
            score_obs = self.compute_match(prof, self.style_state)
            score_desired = self.compute_match(prof, desired)
            # Weighted fusion
            scores[p] = 0.65 * score_obs + 0.35 * score_desired

        # Softmax to get confidence
        score_list = [scores[p] for p in candidates]
        probs = softmax(score_list, temperature=self.temperature)
        best_idx = max(range(len(candidates)), key=lambda i: probs[i])
        chosen = candidates[best_idx]
        confidence = probs[best_idx]
        return chosen, scores, confidence

    def build_system_prompt(self, chosen_profile: str, desired_profile: str) -> str:
        desired = self.profiles.get(desired_profile)
        chosen = self.profiles.get(chosen_profile)

        # Condense into an instruction template:
        # (In practice you'd feed this as system message.)
        return (
            "You are a style-locked conversational agent. "
            "Match the interlocutor's speaking style by adhering to these constraints:\n"
            f"- Formality: {chosen.formality:.2f}\n"
            f"- Warmth: {chosen.warmth:.2f}\n"
            f"- Directness: {chosen.directness:.2f}\n"
            f"- Verbosity: {chosen.verbosity:.2f}\n"
            f"- Politeness: {chosen.politeness:.2f}\n"
            f"Primary target profile: {desired_profile}\n"
            f"Chosen correlated profile: {chosen_profile}\n"
            "\n"
            "Conversation rules:\n"
            "- Keep tone consistent with the last few turns.\n"
            "- Use short paragraphs if verbosity is low; otherwise provide structured detail.\n"
            "- Prefer polite closings if politeness is high.\n"
            "- If directness is high, answer with clear claims and actionable steps.\n"
            "Output must be in the same language as the user."
        )

    def correlate(
        self,
        conversation: List[Dict[str, str]],
        target_profile: str,
        candidate_profiles: Optional[List[str]] = None
    ) -> CorrelationResult:
        """
        conversation: list of messages like [{"role":"user","content":"..."}, ...]
        """
        # Reset style state each call if you want strict correlation per request.
        self.style_state = StyleVector.zeros()

        # Update from last N turns for context sensitivity
        last_msgs = conversation[-8:]
        for m in last_msgs:
            self.update_from_message(m.get("content", ""))

        chosen, scores, confidence = self.choose_profile(
            target_profile=target_profile,
            candidate_profiles=candidate_profiles
        )

        desired_style = self.profiles.get(target_profile)
        system_prompt = self.build_system_prompt(chosen, target_profile)

        return CorrelationResult(
            target_profile=target_profile,
            style_state=self.style_state,
            desired_style=desired_style,
            match_scores=scores,
            chosen_profile=chosen,
            confidence=confidence,
            system_prompt=system_prompt
        )


# ----------------------------
# LLM Hook (Stub)
# ----------------------------

def generate_with_llm(system_prompt: str, conversation: List[Dict[str, str]], **kwargs) -> str:
    """
    Replace this with a real LLM call.
    For now, this stub demonstrates the interface.
    """
    # In a real system you would call your provider with:
    # messages=[{"role":"system","content":system_prompt}, *conversation]
    # return model_output_text
    return (
        "/* STYLE-CORRELATED RESPONSE (stub) */\n"
        f"System constraints applied:\n{system_prompt}\n\n"
        "Assistant response would go here, matching the chosen speaking style."
    )


# ----------------------------
# Demo
# ----------------------------

def demo():
    correlator = StyleCorrelator(ema_alpha=0.4, temperature=0.7)

    conversation = [
        {"role": "user", "content": "Hi! Could you please help me understand this concept?"},  # warm/polite/informal
        {"role": "assistant", "content": "Sure—here’s a clear explanation. First, identify the key variables."},
        {"role": "user", "content": "Thank you. Also, be concise. I want the short version."},
    ]

    # The "target profile" is what the conversation needs next.
    # Example: support agent
    result = correlator.correlate(conversation, target_profile="support_agent")

    payload = asdict(result)
    print("=== Correlation Diagnostics ===")
    print(json.dumps(payload, indent=2))

    response = generate_with_llm(result.system_prompt, conversation)
    print("\n=== Generated Response (stub) ===")
    print(response)


if __name__ == "__main__":
    demo()
