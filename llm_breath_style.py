"""
llm_breath_style.py

Generate a lightweight "LLM speaking model" that inserts:
- Long pauses
- Short pauses
- Intermittent breaths
between spoken segments.

This is *not* real speech synthesis. It produces a scripted text plan
with timing + tags you can feed into a TTS/audio pipeline.

Usage:
  python llm_breath_style.py
"""

from __future__ import annotations
from dataclasses import dataclass
import random
import re
from typing import List, Dict, Any, Optional


@dataclass
class BreathTiming:
    long_pause_s: float = 0.55
    short_pause_s: float = 0.18
    breath_min_s: float = 0.06
    breath_max_s: float = 0.14
    inter_breath_gap_s: float = 0.08  # tiny "gasp spacing" inside bursts


@dataclass
class TokenEvent:
    kind: str  # "text" | "short_pause" | "long_pause" | "breath"
    text: str = ""
    seconds: float = 0.0
    meta: Optional[Dict[str, Any]] = None


class IntermittentBreathLLMScript:
    """
    A deterministic-ish generator (seedable) that:
    1) splits text into chunks (sentences / clauses)
    2) inserts short pauses and occasional long pauses
    3) inserts intermittent breaths during generation-like playback
    """

    def __init__(
        self,
        timings: BreathTiming = BreathTiming(),
        seed: int = 7,
        breath_probability: float = 0.22,   # chance to breathe near a boundary
        long_pause_probability: float = 0.26,  # chance to use long pause instead of short
    ):
        self.timings = timings
        self.rng = random.Random(seed)
        self.breath_probability = breath_probability
        self.long_pause_probability = long_pause_probability

    @staticmethod
    def _normalize_spaces(s: str) -> str:
        return re.sub(r"\s+", " ", s).strip()

    def _sentence_chunks(self, text: str) -> List[str]:
        """
        Chunk by sentence-ish boundaries while keeping punctuation.
        """
        text = self._normalize_spaces(text)
        if not text:
            return []

        # Split while keeping delimiter
        parts = re.split(r"([.!?]+)", text)
        chunks = []
        for i in range(0, len(parts), 2):
            seg = parts[i].strip()
            if not seg:
                continue
            punct = parts[i + 1].strip() if i + 1 < len(parts) else ""
            chunks.append(f"{seg}{punct}".strip())
        return chunks

    def _clause_chunks(self, sentence: str) -> List[str]:
        """
        Further split a sentence into smaller "spoken units" using commas/semicolons.
        """
        sentence = sentence.strip()
        if not sentence:
            return []
        parts = re.split(r"([,;:]+)", sentence)
        chunks = []
        for i in range(0, len(parts), 2):
            seg = parts[i].strip()
            if not seg:
                continue
            punct = parts[i + 1].strip() if i + 1 < len(parts) else ""
            chunks.append(f"{seg}{punct}".strip())
        return chunks

    def generate_plan(self, text: str, max_events: int = 200) -> List[TokenEvent]:
        """
        Returns a list of TokenEvents that alternate between:
        - text segments
        - short/long pauses
        - intermittent breaths
        """
        sentences = self._sentence_chunks(text)
        if not sentences:
            return [TokenEvent(kind="text", text="", seconds=0.0)]

        events: List[TokenEvent] = []
        first_chunk = True

        def maybe_pause():
            # Choose pause type
            if self.rng.random() < self.long_pause_probability:
                return TokenEvent(
                    kind="long_pause",
                    seconds=self.timings.long_pause_s
                )
            return TokenEvent(
                kind="short_pause",
                seconds=self.timings.short_pause_s
            )

        def maybe_breathe() -> Optional[TokenEvent]:
            if self.rng.random() < self.breath_probability:
                # Breath length jitter
                dur = self.rng.uniform(self.timings.breath_min_s, self.timings.breath_max_s)
                return TokenEvent(
                    kind="breath",
                    seconds=dur,
                    meta={"style": "intermittent"}
                )
            return None

        for si, s in enumerate(sentences):
            clauses = self._clause_chunks(s)

            # Add some pause at sentence boundaries (but not before the very first text)
            if not first_chunk:
                events.append(maybe_pause())
                b = maybe_breathe()
                if b:
                    events.append(TokenEvent(kind="breath", seconds=b.seconds, meta=b.meta))
                    # micro-gap so breath doesn't feel glued to pause
                    events.append(TokenEvent(kind="short_pause", seconds=self.timings.inter_breath_gap_s))

            first_chunk = False

            for ci, c in enumerate(clauses):
                if not c:
                    continue

                # Sometimes breathe between clauses mid-sentence
                # (kept intermittent and not too frequent)
                b = maybe_breathe()
                if b and (events and events[-1].kind != "breath"):
                    # tiny pause then breath
                    events.append(TokenEvent(kind="short_pause", seconds=self.timings.short_pause_s * 0.55))
                    events.append(TokenEvent(kind="breath", seconds=b.seconds, meta=b.meta))
                    events.append(TokenEvent(kind="short_pause", seconds=self.timings.inter_breath_gap_s))

                # Add the clause as text
                events.append(TokenEvent(kind="text", text=c, seconds=0.0))

                # Insert pauses after clause (not always after the last clause)
                is_last_clause = (ci == len(clauses) - 1)
                if not is_last_clause:
                    # Usually short pauses; occasional long for dramatic pacing
                    if self.rng.random() < 0.18:
                        events.append(TokenEvent(kind="long_pause", seconds=self.timings.long_pause_s * 0.85))
                    else:
                        events.append(TokenEvent(kind="short_pause", seconds=self.timings.short_pause_s))

                # Avoid runaway
                if len(events) >= max_events:
                    return events[:max_events]

        return events

    def render_script(self, events: List[TokenEvent]) -> str:
        """
        Render to a human-readable "playback plan".
        """
        out = []
        for e in events:
            if e.kind == "text":
                out.append(e.text)
            elif e.kind == "short_pause":
                out.append(f"[pause:{e.seconds:.2f}s]")
            elif e.kind == "long_pause":
                out.append(f"[long_pause:{e.seconds:.2f}s]")
            elif e.kind == "breath":
                out.append(f"[breath:{e.seconds:.2f}s]")
            else:
                out.append(f"[{e.kind}]")
        return " ".join(out)


def main():
    sample = (
        "I can speak in measured beats—long pauses when the thought is heavy, "
        "short pauses when it wants to move. "
        "Between clauses, I breathe just enough to stay human, "
        "so the voice feels present rather than mechanical."
    )

    generator = IntermittentBreathLLMScript(
        seed=11,
        breath_probability=0.24,      # more intermittent breaths
        long_pause_probability=0.30   # more dramatic pacing
    )

    events = generator.generate_plan(sample)
    print("=== Playback Script ===")
    print(generator.render_script(events))


if __name__ == "__main__":
    main()
