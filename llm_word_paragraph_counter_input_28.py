# imaginative_llm.py
"""
A toy “LLM that speaks imaginatively” simulator.

This file is intentionally game/dev-friendly:
- It uses a small set of “imagination drives” (modes) to steer output style.
- It performs lightweight probabilistic token selection from a curated lexicon.
- It can optionally stitch together tiny story arcs using reusable motifs.
- No real model weights are used—this is a simulation of *behavior*.

Run:
    python imaginative_llm.py

Example:
    python imaginative_llm.py "Tell me a story about a quantum librarian."
"""

from __future__ import annotations

import math
import random
import re
import sys
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# -----------------------------
# Utilities
# -----------------------------

def softmax(xs: List[float], temperature: float = 1.0) -> List[float]:
    t = max(1e-9, temperature)
    mx = max(xs)
    exps = [math.exp((x - mx) / t) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


def pick_weighted(items: List[str], weights: List[float], temperature: float = 1.0) -> str:
    probs = softmax(weights, temperature=temperature)
    r = random.random()
    acc = 0.0
    for it, p in zip(items, probs):
        acc += p
        if r <= acc:
            return it
    return items[-1]


def clamp01(x: float) -> float:
    return max(0.0, min(1.0, x))


def normalize_prompt(prompt: str) -> str:
    prompt = prompt.strip()
    prompt = re.sub(r"\s+", " ", prompt)
    return prompt


# -----------------------------
# Imagination drives
# -----------------------------

@dataclass
class ImaginationMode:
    name: str
    # Drives how likely it is to use: metaphor, sensory detail, wonder, structure.
    metaphor: float
    sensory: float
    wonder: float
    structure: float
    risk: float  # higher => more surprising word choice


DEFAULT_MODES: Dict[str, ImaginationMode] = {
    "lyric": ImaginationMode("lyric", metaphor=0.95, sensory=0.85, wonder=0.80, structure=0.30, risk=0.50),
    "mythic": ImaginationMode("mythic", metaphor=0.75, sensory=0.55, wonder=0.95, structure=0.50, risk=0.65),
    "noir": ImaginationMode("noir", metaphor=0.40, sensory=0.70, wonder=0.45, structure=0.80, risk=0.35),
    "scientific_wonder": ImaginationMode("scientific_wonder", metaphor=0.55, sensory=0.45, wonder=0.90, structure=0.75, risk=0.55),
    "tender": ImaginationMode("tender", metaphor=0.60, sensory=0.80, wonder=0.55, structure=0.55, risk=0.25),
}


# -----------------------------
# Curated lexicon (behavioral)
# -----------------------------

MOTIFS = {
    "metaphor_verbs": ["weave", "echo", "unfurl", "translate", "ignite", "braid", "tilt", "drift", "fold"],
    "sensory": [
        "like ink on moonlight",
        "warm as breath behind a door",
        "cool as rain on brass",
        "bright as a quiet sunrise",
        "soft as a page turning",
        "sharp as a held note",
    ],
    "wonder_nouns": ["starlight", "hinge of fate", "impossible key", "unwritten corridor", "clockwork mercy", "hush of probabilities"],
    "structure_markers": ["First,", "Then,", "After that,", "Meanwhile,", "Finally,", "In the end,"],
    "turns": ["but", "and yet", "until", "so", "because", "as if", "like"],
    "end_tags": [
        "The world listens.",
        "Somewhere, a door remembers your name.",
        "The sentence becomes a doorway.",
        "You feel it—soft, certain, alive.",
        "The air learns a new shape.",
    ],
}

LEXICON: Dict[str, List[str]] = {
    "openers": [
        "Picture this:",
        "Listen closely—",
        "I can’t help it; I have to say it this way:",
        "Imagine a voice made of lantern-smoke:",
        "Let me translate the dream into words:",
        "Here is the beginning of a better angle:",
    ],
    "verbs": ["drift", "spark", "carve", "hums", "spirals", "glints", "breathes", "threads", "converges"],
    "nouns": [
        "a librarian of quantum dust",
        "a cartographer of hush",
        "a tide of tiny decisions",
        "a corridor that remembers",
        "a clock that learned to dream",
        "a constellation of questions",
    ],
    "adjectives": ["subtle", "luminous", "tender", "restless", "feral", "elegant", "strange", "gentle", "bright"],
    "connectors": ["as", "because", "until", "while", "so that", "where", "when"],
    "finishers": ["and the story changes shape.", "and you feel it in your ribs.", "and the air agrees.", "and the meaning arrives.", "and the night smiles."],
}


# -----------------------------
# Imaginative generator
# -----------------------------

class ImaginativeSpeaker:
    def __init__(
        self,
        mode: str = "lyric",
        seed: Optional[int] = None,
        creativity: float = 0.9,
        max_words: int = 160,
    ):
        if seed is not None:
            random.seed(seed)
        self.mode = DEFAULT_MODES.get(mode, DEFAULT_MODES["lyric"])
        self.creativity = clamp01(creativity)
        self.max_words = max_words

    def _temperature(self) -> float:
        # creativity raises randomness; mode.risk adds spice
        return 0.6 + 1.2 * self.creativity + 0.6 * self.mode.risk

    def _motif_strengths(self) -> Dict[str, float]:
        # Turn mode parameters into selection weights for different motif categories.
        # Higher => more likely.
        m = self.mode.metaphor
        s = self.mode.sensory
        w = self.mode.wonder
        st = self.mode.structure
        return {
            "metaphor": 0.4 + m,
            "sensory": 0.3 + s,
            "wonder": 0.35 + w,
            "structure": 0.2 + st,
        }

    def _extract_topic(self, prompt: str) -> str:
        # Very light heuristic: if prompt contains "about X" use X; else take a few words.
        m = re.search(r"\babout\s+(.+)$", prompt, flags=re.IGNORECASE)
        if m:
            topic = m.group(1).strip()
            # trim trailing punctuation
            topic = re.sub(r"[.!?]+$", "", topic).strip()
            return topic[:80]
        # fallback: take first sentence fragment
        parts = re.split(r"[.!?]", prompt)
        first = parts[0].strip() if parts else prompt.strip()
        return first[:80]

    def _sentence(self, prompt: str, kind: str) -> str:
        topic = self._extract_topic(prompt)
        motifs = self._motif_strengths()
        temp = self._temperature()

        # Build sentences by category with controlled chaos.
        if kind == "opening":
            opener = pick_weighted(
                LEXICON["openers"],
                weights=[1.0 + motifs["wonder"] for _ in LEXICON["openers"]],
                temperature=temp,
            )
            return f"{opener} {topic}"

        if kind == "incantation":
            verb = pick_weighted(MOTIFS["metaphor_verbs"], [1.0 + motifs["metaphor"]] * len(MOTIFS["metaphor_verbs"]), temperature=temp)
            adj = pick_weighted(LEXICON["adjectives"], [1.0 + motifs["sensory"]] * len(LEXICON["adjectives"]), temperature=temp)
            noun = pick_weighted(LEXICON["nouns"], [1.0 + motifs["wonder"]] * len(LEXICON["nouns"]), temperature=temp)
            sensory = pick_weighted(MOTIFS["sensory"], [1.0 + motifs["sensory"]] * len(MOTIFS["sensory"]), temperature=temp)
            return f"{verb} {adj} {noun}, {sensory}"

        if kind == "structure":
            marker = pick_weighted(
                MOTIFS["structure_markers"],
                weights=[1.0 + motifs["structure"]] * len(MOTIFS["structure_markers"]),
                temperature=temp,
            )
            v = pick_weighted(LEXICON["verbs"], [1.0 + motifs["metaphor"]] * len(LEXICON["verbs"]), temperature=temp)
            conn = pick_weighted(LEXICON["connectors"], [1.0 + motifs["wonder"]] * len(LEXICON["connectors"]), temperature=temp)
            wonder = pick_weighted(MOTIFS["wonder_nouns"], [1.0 + motifs["wonder"]] * len(MOTIFS["wonder_nouns"]), temperature=temp)
            return f"{marker} you {v} {conn} {wonder}; the meaning turns its face."

        if kind == "turn":
            turn = pick_weighted(MOTIFS["turns"], [1.0 + self.mode.risk * 1.5] * len(MOTIFS["turns"]), temperature=temp)
            adjective = pick_weighted(LEXICON["adjectives"], [1.0 + self.mode.metaphor] * len(LEXICON["adjectives"]), temperature=temp)
            noun = pick_weighted(LEXICON["nouns"], [1.0 + self.mode.wonder] * len(LEXICON["nouns"]), temperature=temp)
            return f"And yet, it is {adjective} {noun}—{turn} you keep walking."

        if kind == "closing":
            end = pick_weighted(MOTIFS["end_tags"], [1.0 + motifs["structure"]] * len(MOTIFS["end_tags"]), temperature=temp)
            fin = pick_weighted(LEXICON["finishers"], [1.0 + motifs["wonder"]] * len(LEXICON["finishers"]), temperature=temp)
            return f"{end} {fin}"

        return "..."

    def generate(self, prompt: str) -> str:
        prompt = normalize_prompt(prompt)
        parts = []

        # Decide how many sentences based on max_words and creativity.
        base = 4 + int(4 * self.creativity)
        n = min(8, max(3, base))

        # Always include opening, then mix.
        parts.append(self._sentence(prompt, "opening"))

        kinds = ["incantation", "structure", "turn", "structure", "incantation", "turn"]
        random.shuffle(kinds)

        # Fill remaining slots
        for k in kinds[: max(0, n - 2)]:
            parts.append(self._sentence(prompt, k))

        parts.append(self._sentence(prompt, "closing"))

        text = " ".join(parts)

        # Enforce max words
        words = text.split()
        if len(words) > self.max_words:
            text = " ".join(words[: self.max_words]).rstrip()
            if not text.endswith((".", "!", "?")):
                text += "…"
        return text


# -----------------------------
# CLI
# -----------------------------

def main(argv: List[str]) -> int:
    seed = None
    mode = "lyric"
    creativity = 0.9
    max_words = 160

    args = argv[1:]
    if not args:
        prompt = "Tell me something imaginatively."
    else:
        prompt = " ".join(args)

    speaker = ImaginativeSpeaker(mode=mode, seed=seed, creativity=creativity, max_words=max_words)
    print(speaker.generate(prompt))
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
