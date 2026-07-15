# quantum_context_words.py
# Concept: using words with contextual meaning (dynamic, memory-aware semantics)
#
# Game/fiction→science translation (clean + usable):
# - Words are tokens.
# - Context is a state vector.
# - Meaning is a probability distribution over latent intents.
# - A "contextualizer" updates intent weights as new text arrives.
#
# No external dependencies.

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import math
import random
import re


# -----------------------------
# Tokenization utilities
# -----------------------------
_WORD_RE = re.compile(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]")


def tokenize(text: str) -> List[str]:
    return [t.lower() for t in _WORD_RE.findall(text)]


# -----------------------------
# Lightweight hypercontext model
# -----------------------------
@dataclass
class ContextVector:
    """
    A compact "latent state" capturing conversational context.

    In quantum-cognition terms:
    - context acts like a latent state vector
    - word-choice influences amplitude updates
    """
    weights: Dict[str, float] = field(default_factory=dict)

    def add_energy(self, feature: str, amount: float) -> None:
        self.weights[feature] = self.weights.get(feature, 0.0) + amount

    def normalize(self) -> None:
        s = sum(abs(v) for v in self.weights.values())
        if s <= 1e-12:
            return
        for k in list(self.weights.keys()):
            self.weights[k] /= s

    def as_items(self) -> List[Tuple[str, float]]:
        return list(self.weights.items())


@dataclass
class ContextualMeaningEngine:
    """
    Contextual meaning:
    P(intent | word, context) is approximated by a softmax over similarity scores.

    - intents: abstract meanings (game design "tags")
    - anchors: how words relate to intents
    - context memory: running context vector updated by the dialog so far
    """
    intents: List[str]
    anchors: Dict[str, Dict[str, float]]  # word -> intent -> strength
    context_memory_decay: float = 0.92

    # "ROMANTIC/LEON" twist: a tiny "resonance" term that prefers coherent
    # shifts instead of random jumps.
    resonance_strength: float = 0.15

    # runtime state
    context: ContextVector = field(default_factory=ContextVector)
    last_intent: str | None = None

    def _softmax(self, scores: Dict[str, float], temperature: float = 1.0) -> Dict[str, float]:
        # numerically stable softmax
        t = max(1e-6, float(temperature))
        max_score = max(scores.values()) if scores else 0.0
        exps = {k: math.exp((v - max_score) / t) for k, v in scores.items()}
        denom = sum(exps.values()) + 1e-12
        return {k: exps[k] / denom for k in exps}

    def _score_intents(self, words: List[str]) -> Dict[str, float]:
        """
        Build an intent score using:
        - word→intent anchor strengths
        - context vector dot-product
        - coherence resonance with last_intent
        """
        scores = {intent: 0.0 for intent in self.intents}

        # Context dot-product: features like "topic:*" can accumulate
        # Here we treat features as generic influence terms.
        for w in words:
            if w in self.anchors:
                for intent, strength in self.anchors[w].items():
                    scores[intent] += strength

            # Local contextual features: basic trigram-ish "aboutness" heuristics
            # (keeps it simple but functional)
            if len(w) >= 3:
                feature = f"char_{w[:2]}_{w[-2:]}"
                if feature in self.context.weights:
                    for intent in self.intents:
                        scores[intent] += 0.01 * self.context.weights.get(feature, 0.0)

        # Add context influence
        # (context weights act as latent amplitudes affecting all intents)
        # We map context features to intent via anchors when possible.
        for feat, val in self.context.as_items():
            # "Intent projection": if feat resembles a known word anchor,
            # it can directly bias intents.
            if feat in self.anchors:
                for intent, strength in self.anchors[feat].items():
                    scores[intent] += 0.3 * val * strength

        # Coherence resonance: if last_intent exists, keep distribution smooth
        if self.last_intent is not None and self.last_intent in scores:
            scores[self.last_intent] += self.resonance_strength

        return scores

    def _update_context(self, words: List[str], chosen_intent: str | None) -> None:
        """
        Update latent conversational context by "fusing" new evidence.
        We decay old memory to allow shifting meanings over time.
        """
        # decay old
        for k in list(self.context.weights.keys()):
            self.context.weights[k] *= self.context_memory_decay

        # incorporate new evidence:
        for w in words:
            if w in self.anchors:
                # amplify intent-aligned features into the context vector
                for intent, strength in self.anchors[w].items():
                    # use the intent itself as a feature channel
                    if chosen_intent is None or intent == chosen_intent:
                        self.context.add_energy(f"intent:{intent}", 0.15 * strength)

            # also add a generic lexical feature so context can remember style/topics
            if len(w) >= 4:
                self.context.add_energy(f"lex:{w[:3]}*", 0.04)

        # normalize so magnitudes remain stable
        self.context.normalize()

    def interpret(self, text: str, temperature: float = 0.9) -> Dict[str, float]:
        """
        Return a probability distribution over intents for the given text,
        using current context and learned anchors.

        Also updates internal context using the most likely intent.
        """
        words = tokenize(text)
        scores = self._score_intents(words)
        probs = self._softmax(scores, temperature=temperature)

        # choose best intent for context update
        chosen_intent = max(probs, key=probs.get) if probs else None
        if chosen_intent is not None and probs[chosen_intent] > 1e-6:
            self.last_intent = chosen_intent
            self._update_context(words, chosen_intent=chosen_intent)
        else:
            self._update_context(words, chosen_intent=None)

        return probs

    def contextual_rewrite(self, text: str) -> str:
        """
        A tiny 'semantic disambiguator' that annotates ambiguous words
        with the inferred intent label.

        This is deliberately simple and safe:
        - it does not change meaning drastically
        - it shows how contextual meaning is applied
        """
        probs = self.interpret(text)
        best = max(probs, key=probs.get) if probs else "unknown"
        return f"[intent={best}] {text}"


# -----------------------------
# Example: a small "semantic anchor" lexicon
# -----------------------------
DEFAULT_INTENTS = ["greeting", "question", "request", "complaint", "agreement", "farewell"]

# word -> intent -> strength
DEFAULT_ANCHORS: Dict[str, Dict[str, float]] = {
    # greetings
    "hi": {"greeting": 1.0},
    "hello": {"greeting": 1.0},
    "hey": {"greeting": 1.0},

    # questions
    "how": {"question": 0.9},
    "what": {"question": 0.9},
    "why": {"question": 0.9},
    "when": {"question": 0.7},
    "where": {"question": 0.7},
    "is": {"question": 0.35},
    "?": {"question": 1.0},

    # requests
    "please": {"request": 1.0},
    "can": {"request": 0.7},
    "could": {"request": 0.9},
    "help": {"request": 0.8},
    "do": {"request": 0.2},

    # complaint
    "hate": {"complaint": 1.0},
    "bad": {"complaint": 0.7},
    "wrong": {"complaint": 0.6},
    "annoying": {"complaint": 0.7},

    # agreement
    "yes": {"agreement": 0.9},
    "sure": {"agreement": 0.8},
    "ok": {"agreement": 0.6},
    "agree": {"agreement": 0.7},

    # farewell
    "bye": {"farewell": 1.0},
    "goodbye": {"farewell": 1.0},
    "later": {"farewell": 0.8},
}


# -----------------------------
# CLI-like demo
# -----------------------------
def demo():
    engine = ContextualMeaningEngine(intents=DEFAULT_INTENTS, anchors=DEFAULT_ANCHORS)

    dialogs = [
        "Hi there!",
        "How does this work?",
        "Please help me.",
        "This is wrong and annoying.",
        "Yes, I agree.",
        "Bye."
    ]

    for line in dialogs:
        probs = engine.interpret(line)
        best = max(probs, key=probs.get)
        print(f"IN: {line}")
        print(f"OUT: intent={best} | probs={ {k: round(v,3) for k,v in probs.items()} }")
        print("-" * 60)


if __name__ == "__main__":
    demo()
