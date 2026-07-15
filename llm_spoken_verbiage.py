"""
llm_spoken_verbiage.py

A lightweight simulation of an “LLM spoken verbiage style” engine.

Concept:
- An LLM is modeled as a decoder that generates text token-by-token.
- “Spoken verbiage” is implemented as a controllable speaking style layer:
  punctuation cadence, filler/repair phrases, and sentence length rhythm.
- This is NOT a real LLM; it’s a demonstrative text-generation scaffold
  you can later wire to a real model (OpenAI/Transformers/local).
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# -----------------------------
# Utilities
# -----------------------------

def normalize_whitespace(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def softmax(logits: List[float], temperature: float = 1.0) -> List[float]:
    """
    Numerically stable softmax over logits.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")

    m = max(logits)
    exps = [math.exp((z - m) / temperature) for z in logits]
    s = sum(exps)
    return [e / s for e in exps]


# -----------------------------
# “Spoken verbiage” style
# -----------------------------

@dataclass
class VerbiageStyle:
    """
    Controls how the text 'sounds' like speech.
    """
    warmth: float = 0.55     # adds gentle phrasing
    clarity: float = 0.75    # reduces ambiguity
    hesitation: float = 0.25 # adds "um/so/..." repairs
    cadence: float = 0.60    # sentence length rhythm
    intimacy: float = 0.10   # optional romantic flavor (keep low by default)

    # Common spoken filler/repair sets
    fillers: Tuple[str, ...] = ("um", "uh", "so", "like", "you know")
    repairs: Tuple[str, ...] = ("I mean", "what I’m saying is", "let me rephrase", "actually")
    closers: Tuple[str, ...] = ("does that make sense", "right", "okay", "got it")

    def style_bias_vector(self, prompt: str) -> Dict[str, float]:
        """
        Produces a feature-ish bias map from prompt tone.
        """
        p = prompt.lower()

        bias = {
            "question": 1.0 if "?" in prompt or p.strip().endswith(("what", "how", "why", "when", "where")) else 0.0,
            "command": 1.0 if any(w in p for w in ("do", "make", "generate", "write", "create")) else 0.0,
            "technical": 1.0 if any(w in p for w in ("equation", "python", "code", "model", "transformer", "llm", "token")) else 0.0,
        }

        # Slight warmth boost if prompt is conversational
        if any(w in p for w in ("please", "help", "talk", "explain", "i want", "can you")):
            bias["warmth"] = 1.0
        else:
            bias["warmth"] = 0.0

        return bias


# -----------------------------
# A tiny “token” abstraction
# -----------------------------

DEFAULT_VOCAB = [
    # discourse scaffolding
    "Alright,", "so", "here’s", "the", "thing:", "I’ll", "explain", "it", "step-by-step.",
    "First,", "then,", "after", "that,", "finally,", "in", "short,", "look,", "basically,",
    # spoken cadence
    "um,", "like,", "you", "know,", "I", "mean,", "actually,", "let", "me", "rephrase,",
    # content-ish
    "an", "LLM", "generates", "text", "token-by-token.", "It", "predicts", "the", "next",
    "word", "given", "the", "context.", "Temperature", "controls", "how", "random",
    "the", "choices", "are.", "Higher", "means", "more", "variety.", "Lower",
    "means", "more", "deterministic.", "You", "can", "layer", "style", "to",
    "make", "it", "sound", "more", "spoken.",
    # endings
    "Does", "that", "make", "sense?", "Got", "it.", "Okay.", "Right."
]


def tokenize_basic(s: str) -> List[str]:
    # Simple tokenizer: keep punctuation as separate tokens when possible.
    s = normalize_whitespace(s)
    # Split on spaces, but keep punctuation attached (for simplicity).
    return s.split(" ")


# -----------------------------
# LLM Verbiage Simulator
# -----------------------------

class SpokenVerbiageLLM:
    """
    A scaffold that simulates LLM-like spoken output.

    You can replace the `generate_next_token` logic with a real LLM call later.
    """

    def __init__(self, vocab: Optional[List[str]] = None, seed: Optional[int] = None):
        self.vocab = vocab or DEFAULT_VOCAB
        self.rng = random.Random(seed)

    def generate_next_token(
        self,
        prompt_tokens: List[str],
        style: VerbiageStyle,
        target_length: int,
        step: int
    ) -> str:
        """
        Picks a “next token” with style-conditioned probabilities.
        """
        prompt_text = " ".join(prompt_tokens).lower()
        bias = style.style_bias_vector(prompt_text)

        # Create heuristic logits: tokens get higher weights if they match discourse needs.
        logits = []
        for tok in self.vocab:
            score = 0.0

            # Cadence: early steps favor scaffolding words
            if step < 3 and tok in ("Alright,", "so", "here’s", "the"):
                score += 1.2
            if step > target_length - 4 and tok in ("Does", "Got", "Okay.", "Right."):
                score += 1.0

            # If prompt asks a question, favor question ending
            if bias.get("question", 0.0) > 0 and tok in ("Does",):
                score += 1.0

            # Technical prompt: favor "LLM generates" content
            if bias.get("technical", 0.0) > 0 and tok in ("LLM", "generates", "token-by-token.", "predicts"):
                score += 0.9

            # Hesitation: occasionally allow fillers/repairs depending on style
            if tok in style.fillers:
                score += style.hesitation * 1.1
            if tok in style.repairs:
                score += style.hesitation * 0.9

            # Warmth: gentle connectors
            if tok in ("Alright,", "Okay.", "Right.", "Got", "basically,"):
                score += style.warmth * 0.6

            # Intimacy: optional spicy flavor (kept subtle)
            # (We’ll keep it clean: no explicit content; just a “soft” conversational tone.)
            if style.intimacy > 0 and tok in ("Got", "Okay.", "Right."):
                score += style.intimacy * 0.4

            logits.append(score)

        # Temperature shaped by cadence/clarity:
        # higher clarity => lower temperature => more deterministic
        temperature = clamp(0.9 - style.clarity * 0.5 + (1.0 - style.cadence) * 0.2, 0.2, 1.2)

        probs = softmax(logits, temperature=temperature)

        # Sample token
        r = self.rng.random()
        cum = 0.0
        for tok, p in zip(self.vocab, probs):
            cum += p
            if r <= cum:
                return tok

        return self.vocab[-1]

    def generate(
        self,
        prompt: str,
        style: Optional[VerbiageStyle] = None,
        max_tokens: int = 80,
        stop: Tuple[str, ...] = ("Does",)  # stop-like behavior: crude
    ) -> str:
        style = style or VerbiageStyle()
        prompt_tokens = tokenize_basic(prompt)

        # Start with prompt context (spoken continuation)
        output_tokens = []
        step = 0
        target_length = max_tokens

        # Often, a real spoken LLM continues with an explanation.
        # We seed with a gentle opener for “spoken verbiage” vibe.
        if not prompt_tokens:
            output_tokens.append("Alright,")
        else:
            # If prompt seems question-like, we answer directly.
            if "?" in prompt:
                output_tokens.append("Alright,")
                output_tokens.append("so")
            else:
                output_tokens.append("So")

        while step < target_length:
            nxt = self.generate_next_token(
                prompt_tokens=(prompt_tokens + output_tokens)[-24:],  # limited context window
                style=style,
                target_length=target_length,
                step=step
            )

            output_tokens.append(nxt)
            step += 1

            # crude stop: if we reach question marker phrase
            if "Does" in nxt and "sense" in self.vocab:
                # Let it finish a couple tokens
                if step > 5:
                    break

        # Post-process: spacing around punctuation
        text = " ".join(output_tokens)
        # Clean up space before punctuation
        text = re.sub(r"\s+([,?.!])", r"\1", text)
        text = normalize_whitespace(text)

        # If closers are desired, add a soft ending
        if style.cadence > 0.55 and not text.endswith((".", "?", "!", ",")):
            text += "."

        return text


# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    engine = SpokenVerbiageLLM(seed=42)

    prompt = "Explain like I'm coding: how does an LLM speak?"
    style = VerbiageStyle(warmth=0.6, clarity=0.8, hesitation=0.25, cadence=0.65, intimacy=0.08)

    print("PROMPT:", prompt)
    print("OUTPUT:", engine.generate(prompt, style=style, max_tokens=70))
