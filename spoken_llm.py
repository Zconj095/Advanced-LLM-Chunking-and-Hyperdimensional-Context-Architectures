"""
spoken_llm.py

A tiny “conceptual” Python file that models an LLM as a spoken-style system.
It does NOT call a real LLM API. Instead, it demonstrates:
- token-like synthesis (conceptual)
- “spoken” response shaping (prosody-like heuristics)
- minimal safeguards and style control

Use it as a design artifact for game/creative systems, where the “voice”
of the model is part of the gameplay logic.
"""

from __future__ import annotations

import re
import random
from dataclasses import dataclass
from typing import List, Dict, Optional, Tuple


# ----------------------------
# Utilities
# ----------------------------

def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def tokenize_spoken(text: str) -> List[str]:
    """
    Tokenizer (conceptual): splits into words + punctuation while keeping punctuation tokens.
    This is for “spoken feel”, not strict NLP.
    """
    # Split on spaces but keep punctuation groups
    parts = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[^\sA-Za-z0-9]", text)
    return parts or []


def detokenize_spoken(tokens: List[str]) -> str:
    """
    Put spaces back in a readable way for spoken text.
    """
    out = []
    no_space_before = set([",", ".", "!", "?", ":", ";", ")", "]", "}", "…"])
    no_space_after = set(["(", "[", "{", "“", "‘", "—"])

    for i, t in enumerate(tokens):
        if i == 0:
            out.append(t)
            continue

        prev = tokens[i - 1]
        if t in no_space_before or prev in no_space_after:
            out.append(t)
        else:
            out.append(" " + t)
    return "".join(out)


# ----------------------------
# “Spoken LLM” Core Concept
# ----------------------------

@dataclass
class VoiceProfile:
    """
    Style knobs for spoken delivery.
    """
    warmth: float = 0.65   # how human/affectionate
    brevity: float = 0.55  # shorter vs longer
    confidence: float = 0.60  # directness
    cadence: float = 0.60   # rhythm / clause pacing
    question_rate: float = 0.25  # ask clarifying questions


class SpokenLLM:
    """
    Conceptual LLM that generates spoken-style responses.
    Generation is rule-based + sampling from a small “verbal palette”.
    """

    def __init__(self, profile: Optional[VoiceProfile] = None, seed: Optional[int] = None):
        self.profile = profile or VoiceProfile()
        self.rng = random.Random(seed)

    def _verbal_palette(self) -> Dict[str, List[str]]:
        """
        Small library of spoken phrases to imitate an LLM “voice”.
        """
        return {
            "openers": [
                "Alright—here’s the thing.",
                "Okay, listen carefully.",
                "Got it. I hear you.",
                "Let me put it plainly.",
                "Sure. I’ll say it like this:"
            ],
            "bridges": [
                "So the core idea is…",
                "What matters most is…",
                "If we zoom out for a second:",
                "The pattern looks like this:",
                "In other words—"
            ],
            "clarifiers": [
                "Quick question so I don’t miss the point:",
                "Before I continue, which part do you mean?",
                "Tell me one detail and I’ll lock it in:"
            ],
            "closers": [
                "That’s the shape of it.",
                "If you want, I can refine it further.",
                "Want a shorter version or a deeper dive?",
                "If that’s right, we can build from there."
            ],
            "fillers": [
                "um—",
                "like—",
                "you know—",
                "basically—",
                "right—"
            ],
        }

    def _sentence_plan(self, prompt: str) -> List[str]:
        """
        Create a mini plan (list of sentence fragments) shaped like spoken delivery.
        """
        palette = self._verbal_palette()
        p = self.profile

        opener = self.rng.choice(palette["openers"])
        bridge = self.rng.choice(palette["bridges"])

        # Heuristic: if prompt contains a question mark, respond with a question at end more often
        prompt_has_question = "?" in prompt
        ask = self.rng.random() < (p.question_rate + (0.15 if prompt_has_question else 0.0))

        # Brevity affects number of fragments
        base_len = 2 if p.brevity > 0.6 else 3
        if p.brevity < 0.4:
            base_len += 1

        # Confidence affects whether we add “certainty language”
        certainty = "I’m pretty sure" if p.confidence > 0.65 else "It seems like"
        cadence_tag = "—and then" if p.cadence > 0.6 else "then"

        # Extract a “topic keyword” (very rough)
        words = [w.lower() for w in tokenize_spoken(prompt) if re.match(r"[A-Za-z]", w)]
        topic = words[0] if words else "this"

        clarifier = self.rng.choice(palette["clarifiers"]) + " " if ask else ""

        filler = ""
        if p.warmth > 0.65 and self.rng.random() < 0.25:
            filler = self.rng.choice(palette["fillers"]) + " "

        # We’ll build fragments in a spoken-friendly rhythm
        fragments = [opener, bridge]
        fragments.append(f"{filler}{certainty}, the main thing about {topic} is that it follows a simple structure {cadence_tag} you clarify intent, then you produce steps.")
        fragments.append(f"Try this: (1) restate your goal, (2) choose constraints, (3) generate an answer in layers—short first, details second.")

        if ask:
            fragments.append(clarifier + "What outcome are you aiming for: explanation, solution, or brainstorming?")
        else:
            if self.rng.random() < 0.6:
                fragments.append(self.rng.choice(palette["closers"]))

        # Trim to base_len sentences (roughly)
        # We'll treat each fragment as a sentence-ish block.
        return fragments[:base_len + (2 if ask else 1)]

    def _spoken_transform(self, fragments: List[str]) -> str:
        """
        Transform fragments into a single spoken-style response.
        """
        # Add slight “spoken cadence” punctuation
        joined = []
        for i, f in enumerate(fragments):
            f = f.strip()
            if not f:
                continue
            # Sprinkle em-dash if cadence is high
            if self.profile.cadence > 0.65 and self.rng.random() < 0.25:
                f = f.replace("—", "—")
            # Ensure ending punctuation
            if i < len(fragments) - 1:
                if not f.endswith((".", "!", "?", "…")):
                    f += "."
            else:
                if ask_like := ("?" in f) and not f.endswith("?"):
                    f += "?"
                elif not f.endswith((".", "!", "?", "…")):
                    f += "."
            joined.append(f)

        text = " ".join(joined)

        # Light polishing: collapse spaces
        text = re.sub(r"\s+", " ", text).strip()

        # Optional: warmth adds a gentle tag
        if self.profile.warmth > 0.7 and self.rng.random() < 0.35:
            text += " You’ve got this."

        return text

    def generate(self, prompt: str) -> str:
        """
        Main generate method: conceptually “LLM-like”, but spoken-style and offline.
        """
        if not prompt or not prompt.strip():
            return "Say something—then I’ll talk back in a clean, spoken way."

        fragments = self._sentence_plan(prompt)
        return self._spoken_transform(fragments)


# ----------------------------
# Demo / CLI
# ----------------------------

def main():
    import argparse

    ap = argparse.ArgumentParser(description="Conceptual spoken-style LLM (offline).")
    ap.add_argument("--warmth", type=float, default=0.65)
    ap.add_argument("--brevity", type=float, default=0.55)
    ap.add_argument("--confidence", type=float, default=0.60)
    ap.add_argument("--cadence", type=float, default=0.60)
    ap.add_argument("--question-rate", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=None)
    args = ap.parse_args()

    profile = VoiceProfile(
        warmth=clamp(args.warmth),
        brevity=clamp(args.brevity),
        confidence=clamp(args.confidence),
        cadence=clamp(args.cadence),
        question_rate=clamp(args.question_rate),
    )

    bot = SpokenLLM(profile=profile, seed=args.seed)

    print("SpokenLLM (concept). Type 'exit' to quit.\n")
    while True:
        prompt = input("You: ").strip()
        if prompt.lower() in {"exit", "quit", "q"}:
            print("Bot: Bye.")
            break
        print("Bot:", bot.generate(prompt))


if __name__ == "__main__":
    main()
