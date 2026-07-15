"""
speaking_llm.py

A minimal “LLM using a speaking method” concept.

Interpretation:
- The model is not a real LLM—this file provides an architectural pattern:
  a speaking loop that generates short utterances (“turns”) until an end condition.
- It simulates:
  - token-level generation
  - stop conditions
  - conversation state (“memory tape”)
  - a “speaking method” that produces responses as a sequence of utterances.

You can plug in a real backend later (OpenAI/transformers/etc.) by replacing
the `backend_generate_logits()` function.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Callable
import math
import random


# -----------------------------
# Utilities
# -----------------------------

def softmax(xs: List[float], temperature: float = 1.0) -> List[float]:
    if temperature <= 0:
        temperature = 1e-8
    m = max(xs)
    exps = [math.exp((x - m) / temperature) for x in xs]
    s = sum(exps) if exps else 1.0
    return [e / s for e in exps]


def pick_weighted(items: List[str], weights: List[float]) -> str:
    r = random.random()
    c = 0.0
    for item, w in zip(items, weights):
        c += w
        if r <= c:
            return item
    return items[-1] if items else ""


# -----------------------------
# Core data structures
# -----------------------------

@dataclass
class Message:
    role: str  # "user" | "assistant" | "system"
    content: str


@dataclass
class SpeakingMethodConfig:
    max_turns: int = 8                 # number of utterances in a response
    max_tokens_per_turn: int = 18    # cap length of each utterance
    temperature: float = 0.9
    stop_tokens: List[str] = field(default_factory=lambda: ["</s>", "\n\n"])
    end_on_punctuation: bool = True   # stop utterance when punctuation appears
    utterance_joiner: str = " "      # join turns with space


@dataclass
class ConversationState:
    memory_tape: List[str] = field(default_factory=list)
    # In a real LLM you would store embeddings, KV cache, summaries, etc.


# -----------------------------
# Mock “speaking LLM” backend
# -----------------------------

def backend_generate_logits(prompt: str, vocab: List[str]) -> Dict[str, float]:
    """
    Placeholder backend.

    For demo purposes, we generate a probability distribution that loosely reacts to prompt.
    Replace this with a real model call:
      - transformers: model.generate / logits
      - OpenAI: chat.completions
      - etc.

    Returns:
      dict token -> logit score (higher = more likely)
    """
    # Heuristic: choose tokens influenced by prompt keywords
    lower = prompt.lower()
    bias: Dict[str, float] = {t: 0.0 for t in vocab}

    def boost(token: str, amt: float):
        if token in bias:
            bias[token] += amt

    # Simple keyword steering
    if "hello" in lower or "hi" in lower:
        boost("Hello", 2.0)
        boost("Hi", 2.0)
        boost("I’m", 0.5)

    if "your name" in lower or "who are you" in lower:
        boost("I’m", 2.0)
        boost("an", 0.8)
        boost("assistant", 2.0)
        boost("ready", 0.6)

    if "explain" in lower or "how" in lower or "what is" in lower:
        boost("Sure", 1.5)
        boost("Let’s", 1.2)
        boost("step-by-step", 1.3)
        boost("because", 0.8)

    # Default: encourage natural language tokens
    for t in ["Sure", "Let’s", "step-by-step", "Okay", "I", "you", "the", "and", "to", "a", "can", "will"]:
        boost(t, 0.25)

    # Convert bias to logits with some noise
    logits = {}
    for t in vocab:
        logits[t] = bias[t] + random.uniform(-0.15, 0.15)

    return logits


# -----------------------------
# Speaking method: utterance-by-utterance
# -----------------------------

class SpeakingLLM:
    """
    A “speaking method” controller:
    - Think in terms of multiple short utterances (turns).
    - Each utterance is generated token-by-token until a stop rule hits.
    """

    def __init__(
        self,
        vocab: Optional[List[str]] = None,
        config: SpeakingMethodConfig = SpeakingMethodConfig(),
        seed: Optional[int] = None,
    ):
        if seed is not None:
            random.seed(seed)

        # A tiny vocabulary for demonstration
        self.vocab = vocab or [
            "Sure", "Okay", "Hello", "Hi", "I’m", "I", "you", "can", "will", "ready",
            "an", "assistant", "to", "a", "the", "and", "because", "Let’s",
            "step-by-step", "explain", "think", "say", "answer", "about", "with",
            "quantum", "logic", "method", "speak", "turn", "token", "model",
            ".", ",", "!", "?", "\n\n", "</s>"
        ]
        self.config = config

    def _should_stop_utterance(self, text: str) -> bool:
        # Stop if stop tokens appear
        for st in self.config.stop_tokens:
            if st in text:
                return True
        if self.config.end_on_punctuation and text and text[-1] in [".", "!", "?"]:
            return True
        return False

    def generate_utterance(self, prompt: str, state: ConversationState) -> str:
        """
        Generate a single utterance (short segment) token-by-token.
        """
        tokens: List[str] = []
        current_text = ""

        for _ in range(self.config.max_tokens_per_turn):
            logits = backend_generate_logits(prompt + " " + current_text, self.vocab)
            items = list(logits.keys())
            logit_vals = [logits[t] for t in items]

            probs = softmax(logit_vals, temperature=self.config.temperature)
            next_token = pick_weighted(items, probs)

            # Append token with simple spacing rules
            if next_token in [".", ",", "!", "?", "\n\n", "</s>"]:
                # punctuation attaches; newlines preserved
                current_text = current_text + next_token
            else:
                if current_text and not current_text.endswith("\n\n"):
                    current_text += " "
                current_text += next_token

            tokens.append(next_token)

            # stop rule
            if self._should_stop_utterance(current_text):
                break

        # Update state memory tape with utterance
        state.memory_tape.append(current_text.strip())
        return current_text.strip()

    def speak(self, messages: List[Message]) -> str:
        """
        Produce the assistant response using multiple utterances (“turns”).
        """
        state = ConversationState()

        # Build a conversational prompt (simplified)
        prompt = "\n".join([f"{m.role}: {m.content}" for m in messages])

        utterances: List[str] = []
        for _ in range(self.config.max_turns):
            utter = self.generate_utterance(prompt, state)
            if utter:
                utterances.append(utter)

            # If we ended naturally (punctuation or stop token), break
            if self._should_stop_utterance(utterances[-1]) if utterances else False:
                break

            # Slightly refine prompt with last utterance (speaking loop effect)
            prompt = prompt + "\nassistant: " + (utterances[-1] if utterances else "")

        # Join utterances into final response
        final = self.config.utterance_joiner.join(utterances).strip()
        # Clean stop markers if any
        for st in self.config.stop_tokens:
            final = final.replace(st, "").strip()
        return final


# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    model = SpeakingLLM(seed=42)

    msgs = [
        Message(role="system", content="You are a helpful assistant."),
        Message(role="user", content="Hello! Can you explain how you speak?"),
    ]

    resp = model.speak(msgs)
    print("Assistant:", resp)
