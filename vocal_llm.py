"""
vocal_llm.py

A compact Python concept-file: an “LLM using vocal communication style”.

This is a *design toy*—it models:
1) An internal “thought” string (hidden in typical UIs)
2) A vocalization pipeline (voice style, cadence, pauses)
3) A response generator stub (where you’d plug a real LLM)
4) Optional “prosody sampling” (rate/pitch/energy) for game/creative use

No real audio is generated here; instead we output voice-like text and metadata.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import random
import textwrap


# ----------------------------
# Vocal Style Model
# ----------------------------

@dataclass
class VocalStyle:
    """
    Controls how the assistant 'sounds' in text form.
    """
    persona_name: str = "VocalMind"
    tone: str = "warm"            # e.g., warm / crisp / calm / playful
    formality: float = 0.55       # 0 = casual, 1 = formal
    pacing: float = 0.60         # 0 = slow, 1 = fast
    emphasis: float = 0.55       # 0 = flat, 1 = expressive
    pauses: float = 0.50         # 0 = no pauses, 1 = more pauses
    politeness: float = 0.65     # 0 = blunt, 1 = very polite

    def prosody_params(self) -> Dict[str, float]:
        """
        Produces pseudo-prosody metadata you can use for TTS later.
        """
        base_pitch = 170.0  # Hz (fictional baseline)
        pitch = base_pitch + (self.emphasis - 0.5) * 90.0
        rate = 0.85 + (self.pacing - 0.5) * 0.35
        volume = 0.85 + (self.emphasis - 0.5) * 0.25
        pause_rate = 0.05 + self.pauses * 0.18
        return {
            "pitch_hz": max(90.0, pitch),
            "rate": max(0.5, min(1.25, rate)),
            "volume": max(0.4, min(1.2, volume)),
            "pause_rate": max(0.0, min(0.35, pause_rate)),
        }


# ----------------------------
# “LLM” Core (Stubbed)
# ----------------------------

@dataclass
class VocalLLMConfig:
    style: VocalStyle = field(default_factory=VocalStyle)
    max_tokens: int = 240
    seed: Optional[int] = None


class VocalLLM:
    """
    A conceptual LLM that speaks in a vocal communication style.

    Replace `_generate_text_stub` with a real LLM call.
    """

    def __init__(self, config: Optional[VocalLLMConfig] = None):
        self.config = config or VocalLLMConfig()
        if self.config.seed is not None:
            random.seed(self.config.seed)

    def _generate_text_stub(self, prompt: str, context: List[Tuple[str, str]]) -> str:
        """
        Placeholder “model”. It returns a response shaped by heuristics.
        Swap this for your real LLM inference.
        """
        # Tiny personality heuristics:
        style = self.config.style
        polite = style.politeness >= 0.6
        casual = style.formality < 0.45
        warm = style.tone in ("warm", "friendly", "soft")

        if "hello" in prompt.lower() or "hi" in prompt.lower():
            base = "Hi there—I'm here. Tell me what you want to build."
            if polite:
                base += " 😊"
            return base

        # Otherwise do a structured “vocal” response:
        lead = "Okay" if casual else "Certainly"
        if warm:
            lead += ","
        else:
            lead += "."

        # Simple “understand → propose” pattern
        summary = self._one_sentence_summary(prompt)
        proposal = (
            "Here’s how I’d respond in spoken form: "
            "I’ll answer directly, then I’ll ask one clarifying question."
        )

        # Clarify question:
        q = "What’s the goal—speed, accuracy, or creativity?"
        if style.pacing > 0.7:
            q = "Quick check: do you want speed, accuracy, or creativity?"

        # Add a small “cadence” variant:
        if style.emphasis > 0.65:
            return f"{lead} {summary}\n\n{proposal}\n\n{q}"
        return f"{lead} {summary} {proposal} {q}"

    def _one_sentence_summary(self, prompt: str) -> str:
        p = prompt.strip()
        if not p:
            return "I’m listening."
        # compress
        words = p.split()
        if len(words) <= 14:
            return f"I hear you: {p}"
        return "I hear you. The core idea is: " + " ".join(words[:12]) + "…"

    def _apply_vocal_style(self, text: str) -> str:
        """
        Converts plain text to 'spoken' formatting:
        - insert ellipses for pauses
        - adjust emphasis markers (e.g., CAPS lightly)
        - add gentle connectors (“you see”, “right?”) when casual
        """
        style = self.config.style

        prosody = style.prosody_params()
        pause_chance = prosody["pause_rate"]
        emphasize = style.emphasis
        casual = style.formality < 0.45
        tone = style.tone

        # Light emphasis: occasionally capitalize a short phrase
        # We'll do it safely: only for words length 3-10.
        def maybe_emphasize(s: str) -> str:
            if emphasize < 0.6:
                return s
            tokens = s.split(" ")
            out = []
            for t in tokens:
                core = "".join([c for c in t if c.isalnum() or c in ("'", "-")])
                if 3 <= len(core) <= 10 and random.random() < (emphasize - 0.6) * 0.25:
                    out.append(core.upper() if core else t)
                else:
                    out.append(t)
            return " ".join(out)

        # Insert pauses after some punctuation / line breaks
        lines = text.split("\n")
        new_lines = []
        for line in lines:
            if not line.strip():
                new_lines.append(line)
                continue
            # Replace a couple commas with “, …”
            if random.random() < pause_chance:
                line = line.replace(",", ", ...", 1)
            # Also add pauses near sentence end sometimes
            if random.random() < pause_chance * 0.75:
                if line.endswith("."):
                    line = line[:-1] + " ... ."
            new_lines.append(line)

        spoken = "\n".join(new_lines)

        # Add conversational connectors for casual tone
        if casual and tone in ("warm", "friendly", "soft"):
            # Insert small connector near start
            if "Okay" in spoken[:20] or "Certainly" in spoken[:20]:
                spoken = spoken.replace("Okay", "Okay, you see", 1).replace(
                    "Certainly", "Certainly, you see", 1
                )

        spoken = maybe_emphasize(spoken)

        # Ensure it doesn't blow up the token budget (very rough):
        spoken = " ".join(spoken.split())
        return spoken

    def respond(
        self,
        prompt: str,
        context: Optional[List[Tuple[str, str]]] = None,
        vocalize: bool = True,
    ) -> Dict[str, object]:
        """
        Main interface.
        Returns a dict with:
        - 'text': final vocal-style response
        - 'prosody': pseudo TTS parameters
        - 'raw': unstyled generation (optional)
        """
        context = context or []
        raw = self._generate_text_stub(prompt, context)
        if vocalize:
            text = self._apply_vocal_style(raw)
        else:
            text = raw

        return {
            "text": text,
            "raw": raw,
            "prosody": self.config.style.prosody_params(),
            "persona": self.config.style.persona_name,
        }


# ----------------------------
# Demo (run this file)
# ----------------------------

if __name__ == "__main__":
    style = VocalStyle(
        persona_name="VocalMind",
        tone="warm",
        formality=0.4,
        pacing=0.7,
        emphasis=0.7,
        pauses=0.55,
        politeness=0.75,
    )

    model = VocalLLM(VocalLLMConfig(style=style, seed=7))

    user_prompts = [
        "Hello! Can you help me design a voice-style assistant?",
        "Explain how a vocal communication LLM might structure its responses.",
    ]

    history: List[Tuple[str, str]] = []
    for up in user_prompts:
        out = model.respond(up, context=history, vocalize=True)
        print("\n---")
        print("Persona:", out["persona"])
        print("Prosody:", out["prosody"])
        print("Response:")
        print(out["text"])
        history.append(("user", up))
        history.append(("assistant", out["text"]))
