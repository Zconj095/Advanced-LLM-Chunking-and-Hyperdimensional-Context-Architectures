# llm_style_switcher.py
# Purpose: Demonstrate an "LLM" speaking with selectable/combined grammar styles:
#   - Formal grammar
#   - Casual grammar
#   - Proper grammar (baseline correctness)
# plus dynamic switching rules to mix styles as needed.
#
# Note: This is a deterministic text engine demo (no external LLM calls).
# It uses grammar heuristics + templates to produce well-formed outputs.

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum
import random
import re
from typing import Dict, List, Optional, Tuple


class StyleMode(str, Enum):
    PROPER_ONLY = "proper"
    FORMAL_ONLY = "formal"
    CASUAL_ONLY = "casual"
    SWITCH = "switch"          # Switch between styles as needed
    ALL_COMBINED = "combined" # Use all three in one output


@dataclass
class StyleConfig:
    formal_prefix: str = "Accordingly"
    casual_disclaimer: str = "Honestly"
    formal_adv_markers: Tuple[str, ...] = ("therefore", "moreover", "however", "consequently")
    casual_markers: Tuple[str, ...] = ("like", "kinda", "basically", "yeah", "totally")

    # Casual contractions to optionally insert
    contractions: Dict[str, str] = None

    # Punctuation preferences
    formal_punct: Tuple[str, ...] = (".", ";", ".")
    casual_punct: Tuple[str, ...] = (".", "!", "...")


def default_contractions() -> Dict[str, str]:
    return {
        "do not": "don't",
        "does not": "doesn't",
        "did not": "didn't",
        "cannot": "can't",
        "won't": "won't",
        "it is": "it's",
        "I am": "I'm",
        "I will": "I'll",
        "we are": "we're",
        "they are": "they're",
        "you are": "you're",
        "there is": "there's",
        "there are": "there're",  # informal
        "would not": "wouldn't",
        "should not": "shouldn't",
        "could not": "couldn't",
    }


class GrammarEngine:
    """
    A small grammar "orchestrator" that:
      1) Ensures baseline proper grammar (capitalization, punctuation, spacing).
      2) Applies style transformations:
         - Formal: more connective markers, fewer contractions, more structured sentences.
         - Casual: more contractions, interjections, shorter fragments sometimes.
      3) Allows switching between styles per-sentence segments.
    """

    def __init__(self, seed: Optional[int] = None, cfg: Optional[StyleConfig] = None):
        self.rng = random.Random(seed)
        self.cfg = cfg or StyleConfig()
        if self.cfg.contractions is None:
            self.cfg.contractions = default_contractions()

    # ---------------------------
    # Baseline "proper grammar"
    # ---------------------------

    def _normalize_whitespace(self, text: str) -> str:
        text = re.sub(r"\s+", " ", text).strip()
        return text

    def _capitalize_sentences(self, text: str) -> str:
        # Capitalize the first alphabetic character after start or after .!? newline
        def cap(match: re.Match) -> str:
            s = match.group(0)
            # last char of boundary is the punctuation; we add a space and uppercase next
            # but match includes boundary+space
            return s[0] + s[1].upper()

        # Handle newlines + punctuation boundaries
        text = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), text)
        return text

    def _ensure_final_punctuation(self, text: str, style_punct: Tuple[str, ...]) -> str:
        text = text.rstrip()
        if not text:
            return text
        if text[-1] not in ".!?":
            text += self.rng.choice(style_punct)
        return text

    def _proper_cleanup(self, text: str) -> str:
        text = self._normalize_whitespace(text)
        text = self._capitalize_sentences(text)
        return text

    # ---------------------------
    # Style transforms
    # ---------------------------

    def _apply_contractions(self, text: str) -> str:
        # Only replace when exact substring matches; keep simple heuristic.
        # This is not a full tokenizer; fine for a demo.
        for k, v in self.cfg.contractions.items():
            # Case-insensitive replacement that preserves capitalization lightly
            pattern = re.compile(re.escape(k), re.IGNORECASE)
            text = pattern.sub(lambda m: self._match_case(m.group(0), v), text)
        return text

    def _match_case(self, src: str, dst: str) -> str:
        if src and src[0].isupper():
            return dst[0].upper() + dst[1:]
        return dst

    def _formalize(self, text: str) -> str:
        t = text
        # Prefer connective markers
        if self.rng.random() < 0.7:
            marker = self.rng.choice(self.cfg.formal_adv_markers).title() if self.rng.random() < 0.5 else self.rng.choice(self.cfg.formal_adv_markers)
            t = f"{self.cfg.formal_prefix}, {marker}, {t[0].lower() + t[1:]}" if t else t

        # Reduce contractions
        # (We can "undo" common ones; simplest: ensure we rewrite a few.)
        # If contractions exist, convert back to expanded forms probabilistically.
        t = self._expand_contractions_formally(t)
        # Slightly longer cadence by ensuring semicolons occasionally
        if self.rng.random() < 0.25:
            t = t.replace(",", ";", 1)
        return t

    def _expand_contractions_formally(self, text: str) -> str:
        reverse = {v.lower(): k for k, v in self.cfg.contractions.items()}
        # Also add common standalone expansions heuristically
        for contracted, expanded in reverse.items():
            pattern = re.compile(re.escape(contracted), re.IGNORECASE)
            text = pattern.sub(lambda m: self._match_case(m.group(0), expanded), text)
        return text

    def _casualize(self, text: str) -> str:
        t = text

        # Add casual interjection
        if self.rng.random() < 0.55:
            t = f"{self.cfg.casual_disclaimer}, {t[0].lower() + t[1:]}" if t else t

        # Insert casual marker sometimes
        if self.rng.random() < 0.45:
            marker = self.rng.choice(self.cfg.casual_markers)
            t = f"{t} {marker}".strip()

        # Apply contractions
        if self.rng.random() < 0.85:
            t = self._apply_contractions(t)

        # Casual punctuation
        return t

    # ---------------------------
    # Sentence-level orchestration
    # ---------------------------

    def _split_into_sentences(self, text: str) -> List[str]:
        # Naive sentence splitting for demo
        parts = re.split(r"(?<=[.!?])\s+", text.strip())
        if len(parts) == 1 and parts[0] == "":
            return []
        # remove empties
        return [p for p in parts if p.strip()]

    def _render_sentence(self, sentence: str, style: str) -> str:
        # sentence should already be roughly complete
        if style == "formal":
            sentence = self._formalize(sentence)
            sentence = self._proper_cleanup(sentence)
            return self._ensure_final_punctuation(sentence, self.cfg.formal_punct)
        if style == "casual":
            sentence = self._casualize(sentence)
            sentence = self._proper_cleanup(sentence)
            return self._ensure_final_punctuation(sentence, self.cfg.casual_punct)
        # "proper" baseline
        sentence = self._proper_cleanup(sentence)
        return self._ensure_final_punctuation(sentence, (".",))

    def speak(self, prompt: str, mode: StyleMode = StyleMode.SWITCH) -> str:
        """
        Generate a styled response that maintains proper grammar,
        then applies style policies:
          - SWITCH: formal for explanatory segments, casual for agreement/closing
          - ALL_COMBINED: blends all three within one cohesive response
        """
        base = self._normalize_whitespace(prompt)
        # Template-like response skeleton (demo).
        # In a real system you'd replace this with model output + style post-editing.
        intents = self._infer_intent(base)

        # Construct a "raw" response in baseline proper grammar terms
        raw = self._draft_response(base, intents)

        sentences = self._split_into_sentences(raw)
        if not sentences:
            sentences = [raw]

        if mode == StyleMode.PROPER_ONLY:
            return self._proper_cleanup(" ".join(self._render_sentence(s, "proper") for s in sentences))

        if mode == StyleMode.FORMAL_ONLY:
            return self._proper_cleanup(" ".join(self._render_sentence(s, "formal") for s in sentences))

        if mode == StyleMode.CASUAL_ONLY:
            return self._proper_cleanup(" ".join(self._render_sentence(s, "casual") for s in sentences))

        if mode == StyleMode.SWITCH:
            return self._proper_cleanup(" ".join(self._render_sentence(s, self._pick_style_switch(i, len(sentences))) for i, s in enumerate(sentences)))

        # ALL_COMBINED
        # Strategy: first sentence formal, second proper, third casual (repeat/cycle)
        style_cycle = ["formal", "proper", "casual"]
        out = []
        for i, s in enumerate(sentences):
            out.append(self._render_sentence(s, style_cycle[i % len(style_cycle)]))
        return self._proper_cleanup(" ".join(out))

    def _pick_style_switch(self, idx: int, n: int) -> str:
        # Heuristic:
        # - early: formal
        # - middle: proper
        # - last: casual (sometimes)
        if n <= 1:
            return "proper"
        if idx == 0:
            return "formal"
        if idx == n - 1:
            return "casual" if self.rng.random() < 0.85 else "proper"
        # middle sentences
        return "proper" if self.rng.random() < 0.75 else "formal"

    # ---------------------------
    # Intent inference (lightweight)
    # ---------------------------

    def _infer_intent(self, text: str) -> str:
        t = text.lower()
        if any(k in t for k in ["explain", "why", "how", "theory", "method", "details"]):
            return "explain"
        if any(k in t for k in ["hello", "hi", "hey", "greetings"]):
            return "greet"
        if any(k in t for k in ["thanks", "thank you", "thx"]):
            return "thanks"
        if any(k in t for k in ["help", "can you", "could you", "solve", "assist"]):
            return "help"
        return "general"

    # ---------------------------
    # Response drafting (demo)
    # ---------------------------

    def _draft_response(self, prompt: str, intents: str) -> str:
        p = prompt.strip()
        # Keep this baseline proper and grammatically clean.
        if intents == "greet":
            return (
                f"Hello. I am ready to help with your request.\n"
                f"Please tell me what you would like to accomplish, and I will respond accordingly."
            )

        if intents == "thanks":
            return (
                f"You're welcome. I appreciate your message.\n"
                f"If you have further questions, I will be glad to assist."
            )

        if intents == "help":
            return (
                f"Certainly. I can help with that.\n"
                f"First, I will clarify your goal, then propose a solution with appropriate details."
            )

        if intents == "explain":
            return (
                f"To explain this clearly, I will break the idea into small parts.\n"
                f"Then I will summarize the key takeaways in a straightforward way."
            )

        # general
        return (
            f"I understand your point: {p}\n"
            f"Next, I will provide a concise and well-structured response that fits what you need."
        )


def main():
    engine = GrammarEngine(seed=42)

    examples = [
        ("Can you explain how style switching works?", StyleMode.SWITCH),
        ("Please help me draft a message to my professor.", StyleMode.FORMAL_ONLY),
        ("Hey, can you do the thing?", StyleMode.CASUAL_ONLY),
        ("Thanks! That was great.", StyleMode.ALL_COMBINED),
        ("I want a clean and correct sentence.", StyleMode.PROPER_ONLY),
    ]

    for prompt, mode in examples:
        print("=" * 72)
        print(f"MODE: {mode.value}\nPROMPT: {prompt}\n")
        print(engine.speak(prompt, mode=mode))
        print()


if __name__ == "__main__":
    main()
