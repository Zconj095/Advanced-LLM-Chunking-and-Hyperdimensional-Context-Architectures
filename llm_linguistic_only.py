# llm_linguistic_only.py
# Concept: An "LLM" that only speaks in linguistic styles.
# No semantic truth claims are produced; it only generates stylistic language
# (prosody, register, rhetoric, syntax patterns) based on a target "style profile".

from __future__ import annotations

import re
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional


# -----------------------------
# Style-only "Model" Data Types
# -----------------------------

@dataclass
class StyleProfile:
    """A purely linguistic profile: register, cadence, rhetorical devices, formality."""
    name: str = "linguistic-only"
    register: str = "formal"           # formal | neutral | casual | archaic
    tone: str = "measured"            # measured | intense | playful | solemn | tender
    rhythm: str = "balanced"         # balanced | syncopated | flowing | staccato
    syntax: str = "periodic"         # periodic | fragmented | inverted | parallel
    rhetoric: str = "rhetorical"    # rhetorical | concise | lyrical | persuasive
    constraints: Dict[str, int] = field(default_factory=lambda: {
        "max_sentences": 6,
        "max_words": 55,
    })


# -----------------------------
# Linguistic Building Blocks
# -----------------------------

REGISTER_TOKENS: Dict[str, List[str]] = {
    "formal": [
        "Therefore", "Moreover", "However", "Consequently", "Indeed",
        "In light of this", "I submit that"
    ],
    "neutral": [
        "So", "Then", "And", "Also", "As for", "In short"
    ],
    "casual": [
        "Honestly", "Basically", "Kinda", "Look", "Anyway"
    ],
    "archaic": [
        "Lo,", "Verily", "Wherefore", "Hark,", "Thusly"
    ],
}

TONE_MODIFIERS: Dict[str, List[str]] = {
    "measured": [
        "it appears", "to a reasonable degree", "in careful terms"
    ],
    "intense": [
        "without hesitation", "with unwavering clarity", "at full force"
    ],
    "playful": [
        "like a wink", "in a curious way", "with a grin"
    ],
    "solemn": [
        "with solemn attention", "in reverent cadence", "with gravity"
    ],
    "tender": [
        "with gentle emphasis", "in quiet warmth", "softly, yet certain"
    ],
}

RHYTHM_PATTERNS: Dict[str, List[str]] = {
    "balanced": [
        "I speak in measured phrases.",
        "We proceed step by step, and still the sentence turns.",
    ],
    "flowing": [
        "I thread the clauses forward, letting them braid into one another.",
        "The rhythm carries the meaning like water carries light."
    ],
    "staccato": [
        "Short. Clear. Precise. Again.",
        "Not one flourish more than necessary."
    ],
    "syncopated": [
        "I say it—then I cut it—then I return to it with intent.",
        "A pause, a pivot, a sharper cadence."
    ],
}

SYNTAX_PATTERNS: Dict[str, List[str]] = {
    "periodic": [
        "Though the clause arrives first, the conclusion waits—until it is compelled.",
        "The premise holds; the cadence completes; the final phrase lands."
    ],
    "fragmented": [
        "Briefly. Then sharply. Then again.",
        "Half-phrases. Lean syntax. A deliberate omission."
    ],
    "inverted": [
        "In the end, it is the rhythm that commands the line.",
        "What I say, I shape—sentence by sentence."
    ],
    "parallel": [
        "I frame, I rotate, I refine; I repeat, I revise, I resolve.",
        "Not once, but twice; not softly, but cleanly."
    ],
}

RHETORIC_PATTERNS: Dict[str, List[str]] = {
    "rhetorical": [
        "What else could language do, if not steer itself through its own tracks?",
        "Why should the line stop now, when cadence begs to continue?"
    ],
    "concise": [
        "Less explanation. More pattern.",
        "Style first; style last."
    ],
    "lyrical": [
        "Words drift like silk over quiet air, then catch on meaning-shaped hooks.",
        "I write as if the sentence were a lantern."
    ],
    "persuasive": [
        "You will find that the construction holds together, and the cadence convinces.",
        "Let the syntax persuade you: it does not argue, it arranges."
    ],
}

CONNECTORS = ["and", "but", "so", "therefore", "however", "while", "whereas", "thus", "indeed"]
PUNCT = [".", ".", "!", "—", ";"]


# -----------------------------
# Utility: Constrain length
# -----------------------------

def approx_word_count(text: str) -> int:
    return len(re.findall(r"\b[\w']+\b", text))

def clamp_by_words(sentences: List[str], max_words: int) -> List[str]:
    out: List[str] = []
    count = 0
    for s in sentences:
        wc = approx_word_count(s)
        if count + wc > max_words and out:
            break
        out.append(s)
        count += wc
    return out


# -----------------------------
# The "LLM": Linguistic-only generator
# -----------------------------

class LinguisticOnlyLLM:
    """
    Generates text that is *style-driven only*.
    It avoids direct factual/semantic claims by:
      - using meta-linguistic commentary (cadence, syntax, rhythm)
      - composing with rhetorical/formal patterns
      - not grounding in external facts
    """

    def __init__(self, seed: Optional[int] = None):
        self.rng = random.Random(seed)

    def _pick(self, items: List[str]) -> str:
        return self.rng.choice(items)

    def generate(self, prompt: str = "", style: Optional[StyleProfile] = None) -> str:
        style = style or StyleProfile()

        max_sentences = style.constraints.get("max_sentences", 6)
        max_words = style.constraints.get("max_words", 55)

        # "Responding" to prompt only as a *linguistic cue* (style transfer).
        # We extract soft cues: length, punctuation, and capitalization.
        cues = self._extract_linguistic_cues(prompt)
        local_register = cues["register_override"] or style.register
        local_tone = cues["tone_override"] or style.tone

        # Build sentences from patterns (style blocks).
        sentences: List[str] = []

        # Always start with a register marker, if possible.
        sentences.append(f"{self._pick(REGISTER_TOKENS.get(local_register, REGISTER_TOKENS['neutral']))}, "
                          f"{self._pick(TONE_MODIFIERS.get(local_tone, TONE_MODIFIERS['measured']))} "
                          f"{self._pick(RHYTHM_PATTERNS[style.rhythm])}")

        # Add syntax block(s)
        for _ in range(max_sentences - 1):
            syntax_sentence = self._pick(SYNTAX_PATTERNS[style.syntax])
            rhetoric_sentence = self._pick(RHETORIC_PATTERNS[style.rhetoric])
            connector = self._pick(CONNECTORS)

            # Light connective assembly: purely linguistic adjacency.
            s = f"{syntax_sentence} {connector} {rhetoric_sentence}"
            # Slight punctuation variation for cadence.
            s = self._punctuate_for_cadence(s)
            sentences.append(s)

        sentences = clamp_by_words(sentences, max_words)
        # Ensure final punctuation cleanly.
        text = " ".join(sentences)
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _extract_linguistic_cues(self, prompt: str) -> Dict[str, Optional[str]]:
        # Extremely simple cue detector: purely linguistic, not semantic.
        p = prompt.strip()
        if not p:
            return {"register_override": None, "tone_override": None}

        # Register cue: archaic via "thou/wherefore" tokens (style marker only).
        lower = p.lower()
        register_override = None
        tone_override = None

        if re.search(r"\b(thou|hark|verily|wherefore|lo)\b", lower):
            register_override = "archaic"
        elif re.search(r"[!?]{2,}", p) and len(p) < 140:
            tone_override = "intense"
        elif re.search(r"\b(please|kindly)\b", lower):
            tone_override = "tender"
        elif re.search(r"\b(haha|lol|lmao)\b", lower):
            tone_override = "playful"
        elif re.search(r"\b(sincerely|regret|solemn)\b", lower):
            tone_override = "solemn"
        elif len(p) > 220:
            tone_override = "measured"

        return {"register_override": register_override, "tone_override": tone_override}

    def _punctuate_for_cadence(self, s: str) -> str:
        # Cadence tweaking: replace a couple of sentence breaks with em-dashes/semicolons.
        s = s.replace("— —", "—")
        # Avoid too many special chars.
        if self.rng.random() < 0.35:
            s = s.replace(";", self._pick(PUNCT))
        if self.rng.random() < 0.25:
            s = s + self._pick([".", ".", "!", ""])
        # Make sure it ends with sentence punctuation for fluency.
        if s and s[-1] not in ".!?":
            s += "."
        return s


# -----------------------------
# Example usage (optional)
# -----------------------------
if __name__ == "__main__":
    llm = LinguisticOnlyLLM(seed=7)

    style = StyleProfile(
        name="yin-cadence",
        register="formal",
        tone="tender",
        rhythm="flowing",
        syntax="parallel",
        rhetoric="lyrical",
        constraints={"max_sentences": 4, "max_words": 60},
    )

    prompt = "Write a thing, but only in linguistic style—no meaning claims."
    print(llm.generate(prompt=prompt, style=style))
