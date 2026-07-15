#!/usr/bin/env python3
"""
Word/Paragraph-Counting "LLM" Computation Simulator

This file implements a toy "language model" cognition loop that DOES NOT use tokens.
Instead, it measures input/output via:
  - word count
  - paragraph count
  - optional sentence count (heuristic)

It then "computes" an answer by a simple deterministic synthesis policy:
  - estimates "effort" budget from word/paragraph metrics
  - produces an output structured into paragraphs
  - optionally uses a small unigram/templating mechanism (not a real LLM)

Design goal:
  Demonstrate an interface where "compute" and "reasoning" are budgeted
  by word/paragraph counts rather than tokenization.

Note:
  This is a simulation / scaffold. A real LLM is token-based internally, but
  this shows how you'd build a system constrained by word/paragraph metrics.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


WORD_RE = re.compile(r"[A-Za-z0-9_']+")
SENT_SPLIT_RE = re.compile(r"[.!?]+")


def count_words(text: str) -> int:
    """Count 'words' using a regex definition. No external tokenizer."""
    return len(WORD_RE.findall(text))


def count_paragraphs(text: str) -> int:
    """
    Count paragraphs by blank-line separation.
    A paragraph is any non-empty block after stripping.
    """
    blocks = [b.strip() for b in re.split(r"\n\s*\n", text.strip())] if text.strip() else []
    return sum(1 for b in blocks if b)


def count_sentences(text: str) -> int:
    """Heuristic sentence count."""
    s = SENT_SPLIT_RE.split(text)
    # Filter out empty-ish segments
    return sum(1 for seg in s if seg.strip())


def clamp(x: float, a: float, b: float) -> float:
    return max(a, min(b, x))


@dataclass
class WordParagraphBudget:
    """
    Budget model that replaces 'token budget' with word/paragraph metrics.

    You can tune how strongly paragraphs matter vs words.
    """
    max_words: int
    max_paragraphs: int

    # weights control "compute cost" from each metric
    w_words: float = 1.0
    w_paragraphs: float = 30.0

    def compute_cost(self, text: str) -> float:
        wc = count_words(text)
        pc = count_paragraphs(text)
        return self.w_words * wc + self.w_paragraphs * pc

    def fits(self, text: str) -> bool:
        return count_words(text) <= self.max_words and count_paragraphs(text) <= self.max_paragraphs

    def remaining_capacity(self, text: str) -> float:
        """
        A soft remaining capacity based on cost model.
        """
        used = self.compute_cost(text)
        cap = self.w_words * self.max_words + self.w_paragraphs * self.max_paragraphs
        return cap - used


class WordParagraphLLMSim:
    """
    A tiny system that 'computes' under a word/paragraph constraint.

    It:
      1) Measures input metrics.
      2) Chooses an output paragraph structure.
      3) Fills paragraphs using a simple templating policy.
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)

        # Simple phrase bank for deterministic-ish structured outputs.
        self.lead_ins = [
            "In short,",
            "Here is the core idea:",
            "Conceptually,",
            "Pragmatically,",
            "The intuition is:",
            "At a high level,"
        ]
        self.transitions = [
            "First,",
            "Next,",
            "Then,",
            "After that,",
            "Finally,"
        ]
        self.closings = [
            "That’s the shape of it.",
            "This is the resulting structure.",
            "The budgeted logic follows.",
            "Now the constraint is satisfied.",
            "So the answer is ready."
        ]

    def _summarize_prompt_style(self, prompt: str) -> Dict[str, str]:
        """
        Create a rough 'intent' summary without semantic modeling.
        This is purely heuristic based on keywords.
        """
        p = prompt.lower()
        if "paragraph" in p:
            intent = "paragraph-focused"
        elif "word" in p or "count" in p:
            intent = "word-focused"
        elif "both" in p:
            intent = "mixed"
        else:
            intent = "general"

        # Choose a tone
        if any(k in p for k in ["formal", "phd", "equation", "latex"]):
            tone = "formal"
        elif any(k in p for k in ["romantic", "love", "dirty", "talk"]):
            tone = "playful"
        else:
            tone = "neutral"
        return {"intent": intent, "tone": tone}

    def _generate_paragraph(self, topic: str, lead: str, transition: str, target_words: int) -> str:
        """
        Generate one paragraph approximately target_words in length.
        Uses templating + filler words; no tokenization.
        """
        # Skeleton sentences (kept short so we can hit word count)
        skeleton = [
            f"{lead} {transition} {topic}.",
            f"This is expressed with measurable constraints rather than token mechanics.",
            f"We track word count and paragraph count, then steer output to fit.",
        ]

        # Optional extra line for flavor / density
        extra = [
            "The system behaves like a budgeted generator under structure limits.",
            "Each paragraph contributes a controllable portion of the total capacity."
        ]

        # Shuffle extra insertion deterministically-ish
        extra = self.rng.choice(extra)

        # Assemble then adjust by adding/removing filler.
        text = "\n".join(skeleton + [extra])

        # Word count adjustment via filler
        fillers = [
            "therefore", "in practice", "as a rule", "conceptually", "structurally", "safely",
            "consistently", "methodically", "carefully", "simply", "directly"
        ]

        # Adjust towards target_words
        words = WORD_RE.findall(text)
        wc = len(words)

        # If too long, truncate by word list
        if wc > target_words:
            kept = words[:target_words]
            return " ".join(kept).strip() + "."

        # If too short, append fillers until close
        while wc < target_words:
            f = self.rng.choice(fillers)
            text = text + " " + f
            words = WORD_RE.findall(text)
            wc = len(words)
            if wc >= target_words:
                break

        return text.strip()

    def generate(
        self,
        prompt: str,
        budget: WordParagraphBudget,
        max_output_retry: int = 10,
    ) -> str:
        """
        Produce an output constrained by word and paragraph counts.

        We attempt multiple times to hit budgets more closely.
        """
        style = self._summarize_prompt_style(prompt)
        intent = style["intent"]
        tone = style["tone"]

        # Decide paragraph count: small by default, increase if prompt asks
        # or if capacity allows.
        cap_pc = budget.max_paragraphs
        cap_wc = budget.max_words

        # Estimate desired paragraphs based on capacity
        # (soft rule; not real reasoning)
        base_pc = 1
        if cap_pc >= 2 and (intent in ["paragraph-focused", "mixed"]):
            base_pc = 2
        elif cap_pc >= 3 and cap_wc >= 250:
            base_pc = 2

        desired_paras = min(cap_pc, base_pc)

        # Split word budget across paragraphs
        # Give a slightly longer first paragraph.
        remaining_words = budget.max_words
        if desired_paras == 1:
            splits = [remaining_words]
        else:
            first = int(remaining_words * 0.45)
            rest_total = remaining_words - first
            each_rest = rest_total // (desired_paras - 1)
            splits = [first] + [each_rest] * (desired_paras - 1)
            # distribute leftover
            leftover = remaining_words - sum(splits)
            idx = 0
            while leftover > 0:
                splits[idx % len(splits)] += 1
                leftover -= 1
                idx += 1

        # Choose a topic string that stays close to prompt intent
        if "paragraph" in prompt.lower():
            topic = "paragraph-structured generation"
        elif "word" in prompt.lower():
            topic = "word-count-based computation"
        else:
            topic = "budgeted computation by measurable structure"

        # Tone adjustments (still lightweight)
        if tone == "formal":
            topic = topic + " under explicit constraints"
        elif tone == "playful":
            topic = topic + " with a playful constraint-aware voice"

        best = ""
        best_cost = float("inf")

        for _ in range(max_output_retry):
            paras: List[str] = []
            for i in range(desired_paras):
                lead = self.rng.choice(self.lead_ins) if i == 0 else self.rng.choice(self.transitions)
                transition = self.rng.choice(self.transitions) if i == 0 else self.rng.choice(self.transitions)
                target_words = max(10, splits[i])

                para = self._generate_paragraph(topic=topic, lead=lead, transition=transition, target_words=target_words)
                paras.append(para)

            out = "\n\n".join(paras).strip()

            # Enforce strict constraints
            if not budget.fits(out):
                # Try trimming if over-words but still within paragraphs
                if count_words(out) > budget.max_words:
                    words = WORD_RE.findall(out)
                    trimmed = " ".join(words[: budget.max_words]).strip()
                    # Keep paragraph structure minimal on trim
                    out = trimmed + "."
                # Paragraph constraint correction if needed
                # (If we overshot paragraphs, compress into one paragraph)
                if count_paragraphs(out) > budget.max_paragraphs:
                    out = out.replace("\n\n", " ").strip()
                # Final guard
                if not budget.fits(out):
                    continue

            cost = budget.compute_cost(out)
            # Choose lowest cost that still fits (usually implies closer to capacity)
            if cost < best_cost:
                best_cost = cost
                best = out

            # early exit if almost full utilization (optional heuristic)
            if budget.remaining_capacity(out) < 0.25 * (budget.w_words * 10 + budget.w_paragraphs):
                break

        return best if best else "Unable to satisfy the word/paragraph constraints with current policy."


def _demo():
    prompt = "Generate an answer by word count and paragraph count instead of tokens."
    budget = WordParagraphBudget(max_words=120, max_paragraphs=2)
    sim = WordParagraphLLMSim(seed=42)
    out = sim.generate(prompt, budget)
    print("=== PROMPT ===")
    print(prompt)
    print("\n=== OUTPUT ===")
    print(out)
    print("\n=== METRICS ===")
    print("words:", count_words(out))
    print("paragraphs:", count_paragraphs(out))


if __name__ == "__main__":
    _demo()
