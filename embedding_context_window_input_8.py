#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Language-Arts LLM: an illustrative Python concept
----------------------------------------------------
This module defines a tiny “LLM speaking with only Language Arts styles”
framework: the model is forced to produce text that matches selected
literary modes (sonnet, haiku, gothic, epistolary, etc.) and rhetorical
constraints.

NOTE:
- This is a standalone concept scaffold (no external model calls).
- It demonstrates how you would structure prompting + constrained
  generation via rule-based “style transformers”.
"""

from __future__ import annotations

import re
import random
import textwrap
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple


# -----------------------------
# Style primitives (rules)
# -----------------------------

@dataclass(frozen=True)
class StyleSpec:
    name: str
    description: str
    modes: Tuple[str, ...]
    constraints: Dict[str, object]


def _count_syllables_rough(word: str) -> int:
    """
    Rough syllable estimation (toy heuristic).
    Game-design note: replace with a proper syllabifier if needed.
    """
    w = word.lower()
    w = re.sub(r"[^a-z]", "", w)
    if not w:
        return 0
    # crude heuristic: count vowel groups
    groups = re.findall(r"[aeiouy]+", w)
    return max(1, len(groups))


def _word_tokens(text: str) -> List[str]:
    return [w for w in re.findall(r"[A-Za-z']+|[.,!?;:]", text) if w.strip()]


def _wrap_sentences(text: str, width: int = 72) -> str:
    lines = []
    for para in text.split("\n"):
        lines.append("\n".join(textwrap.wrap(para, width=width)) if para else "")
    return "\n".join(lines)


# -----------------------------
# Core "Language Arts only" speaker
# -----------------------------

class LanguageArtsLLMSpeaker:
    """
    A constrained text generator that ensures output stays within
    language-arts style patterns.

    In a real LLM pipeline, you’d:
    1) detect user intent / topic
    2) set a style prompt
    3) enforce constraints with decoding (e.g., regex / classifier / rejection sampling)
    4) optionally post-process for meter/structure
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)

        self.styles: Dict[str, StyleSpec] = {
            "sonnet": StyleSpec(
                name="sonnet",
                description="Shakespearean-ish: 14 lines, rhetorical turn after line 8.",
                modes=("poem", "meter-ish"),
                constraints={"lines": 14, "turn_line": 9},
            ),
            "haiku": StyleSpec(
                name="haiku",
                description="3 lines with ~5-7-5 syllables (rough heuristic).",
                modes=("poem", "meter-ish"),
                constraints={"syllables": (5, 7, 5)},
            ),
            "gothic": StyleSpec(
                name="gothic",
                description="Veiled dread, candlelight imagery, and ornate cadence.",
                modes=("prose",),
                constraints={"tone": "dark"},
            ),
            "epistolary": StyleSpec(
                name="epistolary",
                description="Letter form with salutation and closing.",
                modes=("prose", "form"),
                constraints={"has_salutation": True, "has_closing": True},
            ),
            "microfiction": StyleSpec(
                name="microfiction",
                description="Brevity, emotional pivot, and a closing sting.",
                modes=("prose",),
                constraints={"max_sentences": 6},
            ),
        }

        self.cadence_lexicon = {
            "gothic": [
                "hollow", "ember", "vaulted", "whispered", "candle", "shadow", "nameless",
                "marrow", "gloom", "velvet", "unforgiven", "moonlit", "withered"
            ],
            "epistolary": [
                "I write", "your last letter", "I confess", "in closing", "with patience",
                "my thoughts return", "regretfully", "I remain", "most sincerely"
            ],
            "poem": [
                "catches", "unfolds", "lingers", "bends", "draws", "threads", "breaks",
                "carves", "hums", "remembers"
            ],
        }

    def _force_language_arts(self, text: str) -> str:
        """
        Post-check: ensure output looks like language-arts text:
        - not too many URLs
        - keep punctuation variety
        - forbid code-like tokens (as a proxy)
        """
        if re.search(r"\b(def|class|import|for\s+\w+\s+in|function)\b", text):
            text = re.sub(r"\b(def|class|import|for\s+\w+\s+in|function)\b", "", text, flags=re.I)

        # Encourage artistic cadence by cleaning repeated whitespace
        text = re.sub(r"[ \t]+", " ", text).strip()
        return text

    def _pick(self, key: str) -> str:
        return self.rng.choice(self.cadence_lexicon.get(key, ["light"]))

    def _sentence(self, subject: str, verb: str, obj: str, mood: str = "neutral") -> str:
        spice = ""
        if mood == "gothic":
            spice = f"{self._pick('gothic')} "
        if mood == "epistolary":
            spice = f"{self._pick('epistolary')} "
        return f"{spice}{subject} {verb} {obj}."

    def generate(self, topic: str, style: str = "microfiction", seed: Optional[int] = None) -> str:
        """
        Generate text in the requested language arts style.
        """
        if seed is not None:
            self.rng.seed(seed)

        if style not in self.styles:
            raise ValueError(f"Unknown style: {style}. Choose from: {list(self.styles.keys())}")

        spec = self.styles[style]

        # Shared vocabulary anchored to the topic (no real semantics—conceptual scaffold)
        subject = topic.strip().title() if topic.strip() else "The Theme"
        mood = "neutral"  # used by helper sentence builder

        if style == "gothic":
            mood = "gothic"
        elif style == "epistolary":
            mood = "epistolary"

        if style == "microfiction":
            # Tiny arc: setup -> pivot -> sting
            lines = [
                f"{subject} arrived without footsteps, wearing ordinary silence like a borrowed coat.",
                f"I thought I knew its shape—until the smallest detail turned, and the room remembered me back.",
                f"By morning, it was gone; yet something in my mouth still tasted of truth."
            ]
            if self.rng.random() < 0.5:
                lines.insert(1, f"The candle of attention burned low, and every shadow learned my name.")
            text = "\n".join(lines)[:1_000]
            return self._force_language_arts(text)

        if style == "gothic":
            lines = [
                f"{subject} entered beneath a moonlit shadow.",
                f"A hollow whisper followed, and every candle bent away.",
                f"By dawn, {subject.lower()} had written its warning on the wall.",
            ]
            return self._force_language_arts("\n".join(lines))

        if style == "epistolary":
            # Letter form with salutation and closing
            salutation = f"Dear {self.rng.choice(['Friend', 'Beloved', 'Reader', 'Companion'])},"
            body = [
                f"I write with a careful hand, for {subject} has been circling my thoughts like a gentle storm.",
                f"Tonight, I try to explain what cannot be held: how meaning changes when we look again.",
                f"If you can hear me, do not chase certainty—only listen to what insists softly."
            ]
            closing = self.rng.choice(["Yours sincerely,", "Most tenderly,", "With reverent regard,"])
            signature = self.rng.choice(["A Writer in Waiting", "—Someone Who Remembers", "Yours, at last"])
            text = "\n".join([salutation, "", *body, "", closing, signature])
            return self._force_language_arts(text)

        if style == "haiku":
            # Build ~5-7-5 syllables with a greedy approach.
            target = spec.constraints["syllables"]  # (5,7,5)

            # Candidate word bank (topic words + literary filler)
            topic_words = re.findall(r"[A-Za-z]+", topic.lower())
            fillers = [
                "moon", "hush", "stone", "breath", "thread", "rose", "shadow",
                "quiet", "rain", "ember", "rift", "dawn", "echo"
            ]
            word_bank = (topic_words + fillers) or ["quiet", "dawn"]

            def build_line(t_syl: int) -> str:
                # greedy: pick words that fit syllable budget
                chosen: List[str] = []
                syl = 0
                tries = 0
                while syl < t_syl and tries < 200:
                    w = self.rng.choice(word_bank)
                    s = _count_syllables_rough(w)
                    # allow small overfill sometimes to keep flow
                    if syl + s <= t_syl or (t_syl - syl) <= 1:
                        chosen.append(w)
                        syl += s
                    tries += 1
                # If underfilled, pad with 'hush' / 'moon' etc.
                while syl < t_syl:
                    pad = self.rng.choice(["hush", "moon", "echo", "dawn"])
                    syl += _count_syllables_rough(pad)
                    chosen.append(pad)
                return " ".join(chosen[:10]).strip()

            lines = [build_line(t) for t in target]
            text = "\n".join(lines)
            return self._force_language_arts(text)

        if style == "sonnet":
            # 14 lines; Shakespearean-ish turn after line 8.
            # We'll make each line short and image-driven.
            turn_line = spec.constraints["turn_line"]  # 9

            pre_turn = [
                f"{subject} walks in velvet absence, {self._pick('poem')} like rain.",
                f"Each thought becomes a lantern, then a wound of light.",
                f"I hear the quiet grammar of your shadow, patient and strange.",
                f"My hands are bridges, though the river will not stay.",
                f"The world rehearses loss with ceremonious breath.",
                f"Even silence learns a name and keeps it close.",
                f"{subject} promises nothing; still it alters me.",
                f"Night folds its raven ledger—inked with almost-truth."
            ]
            post_turn = [
                f"And yet, the bruise of wonder is a door I choose.",
                f"I do not ask for answers; I ask for courage.",
                f"So let the dread be dressed in metaphor and breathe.",
                f"Tomorrow is not fate—it is the way we speak to it.",
                f"{subject} dissolves, but the consequence remains.",
                f"I close the book, and something in me opens."
            ]
            all_lines = pre_turn + post_turn
            # Ensure exactly 14
            all_lines = all_lines[:14]
            # Add rhetorical turn marker on line 9 by tweaking line 9
            if len(all_lines) >= turn_line:
                all_lines[turn_line - 1] = all_lines[turn_line - 1].replace(
                    "And yet", "Yet"
                )
            text = "\n".join(all_lines)
            return self._force_language_arts(text)

        raise RuntimeError("Unhandled style branch.")


# -----------------------------
# CLI demo
# -----------------------------

def main():
    speaker = LanguageArtsLLMSpeaker(seed=7)

    examples = [
        ("time", "sonnet"),
        ("a broken compass", "haiku"),
        ("the moon in the attic", "gothic"),
        ("regret", "epistolary"),
        ("a promise you can't return", "microfiction"),
    ]

    for topic, style in examples:
        print("=" * 72)
        print(f"STYLE: {style.upper()} | TOPIC: {topic}")
        print("-" * 72)
        print(speaker.generate(topic, style=style))
        print()

if __name__ == "__main__":
    main()
