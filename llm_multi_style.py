# llm_multi_style.py
"""
A concept file for an "LLM using multiple speaking styles" implemented in Python.

Goal:
- Provide a lightweight, design-oriented architecture:
  1) A style registry (multiple speaking styles)
  2) A style-conditioned prompt assembler
  3) A mock "LLM" interface that illustrates how style affects output
  4) Optional multi-style blending (weighted mixture)

Note:
- This is not a real model runner. It’s a scaffold showing how you would
  transpile "speaking style" into structured instructions.
- Drop-in compatibility: replace MockLLM.generate() with your real backend
  call (OpenAI, vLLM, llama.cpp, etc.).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import re
import math
import random


# ----------------------------
# Style system
# ----------------------------

@dataclass(frozen=True)
class Style:
    """
    A speaking style is represented by:
    - name: human readable identifier
    - instruction: a compact instruction that conditions the model
    - tone_tags: optional tags used for template selection
    """
    name: str
    instruction: str
    tone_tags: Tuple[str, ...] = ()


class StyleRegistry:
    def __init__(self) -> None:
        self._styles: Dict[str, Style] = {}
        self._register_defaults()

    def _register_defaults(self) -> None:
        # You can add/remove styles here.
        self.register(
            Style(
                name="polite_formal",
                instruction=(
                    "Respond with polite, formal language. "
                    "Use complete sentences. Avoid slang."
                ),
                tone_tags=("formal", "polite", "structured"),
            )
        )
        self.register(
            Style(
                name="friendly_casual",
                instruction=(
                    "Respond in a friendly, casual tone. "
                    "Be warm and concise. Use everyday phrasing."
                ),
                tone_tags=("casual", "friendly"),
            )
        )
        self.register(
            Style(
                name="concise_engineer",
                instruction=(
                    "Respond like a pragmatic engineer. "
                    "Prefer bullet points and minimal fluff. "
                    "State assumptions and tradeoffs explicitly."
                ),
                tone_tags=("engineer", "concise"),
            )
        )
        self.register(
            Style(
                name="storyteller",
                instruction=(
                    "Respond as a vivid storyteller. "
                    "Use sensory details and a narrative arc. "
                    "Keep the user intent but dramatize the explanation."
                ),
                tone_tags=("narrative", "imagery"),
            )
        )
        self.register(
            Style(
                name="socratic_teacher",
                instruction=(
                    "Respond with Socratic questioning and guidance. "
                    "Ask clarifying questions and lead the user to the answer."
                ),
                tone_tags=("pedagogy", "questions"),
            )
        )

    def register(self, style: Style) -> None:
        self._styles[style.name] = style

    def get(self, style_name: str) -> Style:
        if style_name not in self._styles:
            raise KeyError(f"Unknown style: {style_name}. Available: {list(self._styles)}")
        return self._styles[style_name]

    def list_styles(self) -> List[str]:
        return list(self._styles.keys())


# ----------------------------
# Prompt assembly
# ----------------------------

def sanitize_user_text(text: str) -> str:
    # Minimal cleanup for safety/clarity in this scaffold.
    text = text.strip()
    text = re.sub(r"\s+", " ", text)
    return text


def assemble_prompt(
    user_text: str,
    style: Style,
    system_extra: Optional[str] = None,
    output_format: str = "plain",
) -> str:
    """
    Create a prompt that conditions the LLM on the chosen style.
    """
    user_text = sanitize_user_text(user_text)

    system = [
        "You are a large language model.",
        "Follow the user's instructions and the chosen speaking style precisely.",
        f"Speaking style instruction: {style.instruction}",
    ]
    if system_extra:
        system.append(system_extra)

    # Output format hints:
    if output_format == "json":
        fmt = (
            "Output MUST be valid JSON with keys: "
            '"answer", "style", "notes". '
            "No extra keys."
        )
        system.append(fmt)

    return (
        "<SYSTEM>\n"
        + "\n".join(system)
        + "\n</SYSTEM>\n"
        + "<USER>\n"
        + user_text
        + "\n</USER>\n"
        + "<ASSISTANT>\n"
    )


# ----------------------------
# Optional multi-style blending
# ----------------------------

def normalize_weights(weights: Dict[str, float]) -> Dict[str, float]:
    total = sum(max(0.0, w) for w in weights.values())
    if total <= 0:
        # fallback: uniform
        n = len(weights)
        return {k: 1.0 / n for k in weights}
    return {k: max(0.0, w) / total for k, w in weights.items()}


def blend_style_instructions(registry: StyleRegistry, weights: Dict[str, float]) -> str:
    """
    Weighted style blending via instruction interpolation.
    In practice, most real models respond better to:
      - choose one dominant style, or
      - provide a compact blended instruction.
    This function builds a compact blended instruction.
    """
    weights = normalize_weights(weights)
    parts = []
    for style_name, w in sorted(weights.items(), key=lambda x: -x[1]):
        style = registry.get(style_name)
        parts.append(f"[{style_name} ({w:.2f})]: {style.instruction}")
    return "Blend these speaking styles. " + " ".join(parts)


def assemble_prompt_blend(
    user_text: str,
    registry: StyleRegistry,
    style_weights: Dict[str, float],
    system_extra: Optional[str] = None,
    output_format: str = "plain",
) -> str:
    user_text = sanitize_user_text(user_text)
    blended_instruction = blend_style_instructions(registry, style_weights)

    system = [
        "You are a large language model.",
        "Follow the user's instructions and the blended speaking style precisely.",
        f"Blended speaking style instruction: {blended_instruction}",
    ]
    if system_extra:
        system.append(system_extra)

    if output_format == "json":
        system.append(
            'Output MUST be valid JSON with keys: "answer", "style", "notes".'
        )

    return (
        "<SYSTEM>\n"
        + "\n".join(system)
        + "\n</SYSTEM>\n"
        + "<USER>\n"
        + user_text
        + "\n</USER>\n"
        + "<ASSISTANT>\n"
    )


# ----------------------------
# Model interface (mock)
# ----------------------------

class MockLLM:
    """
    Mock LLM that demonstrates how style affects output.
    Replace generate() with a real model call.
    """

    def generate(self, prompt: str, temperature: float = 0.7) -> str:
        # Very simple "style-aware" heuristic:
        # We'll look for style keywords in the prompt to shape the answer.
        # This is purely illustrative.
        lowered = prompt.lower()

        # Extract user text (scaffold parsing)
        m = re.search(r"<USER>\s*(.*?)\s*</USER>", prompt, flags=re.DOTALL | re.IGNORECASE)
        user = m.group(1).strip() if m else "your request"

        # Determine style
        if "polite, formal" in lowered or "formal" in lowered:
            return (
                "Certainly. " +
                f"Regarding: \"{user}\", here is a formal, structured response:\n"
                "- First, clarify the objective.\n"
                "- Second, provide a method.\n"
                "- Finally, summarize expected outcomes."
            )
        if "friendly" in lowered and "casual" in lowered:
            return (
                "Hey! 😊 " +
                f"About \"{user}\":\n"
                "- Here’s the idea\n"
                "- Here’s how you do it\n"
                "- And a quick example"
            )
        if "pragmatic engineer" in lowered or "bullet points" in lowered or "tradeoffs" in lowered:
            return (
                "Engineer mode:\n"
                f"Intent: {user}\n"
                "- Assumptions: (none specified)\n"
                "- Approach: condition generation on style tokens/instructions\n"
                "- Tradeoff: tighter style control can reduce creativity"
            )
        if "storyteller" in lowered or "narrative arc" in lowered:
            return (
                "In a quiet corner of the mind, you ask: \"" + user + "\". "
                "A guide steps forward, weaving clarity from confusion—"
                "first naming the goal, then threading the steps, "
                "and finally letting the solution land like a final note."
            )
        if "socratic" in lowered or "questions" in lowered:
            return (
                "Let’s think together.\n"
                f"1) When you say \"{user}\", what outcome do you want—explain, solve, or decide?\n"
                "2) Who is the audience (you, a beginner, a peer)?\n"
                "3) What constraints matter most (length, tone, format)?"
            )

        # Default
        return f"Here’s a response to: \"{user}\"."


# ----------------------------
# Main "multi-style LLM" wrapper
# ----------------------------

class MultiStyleLLM:
    """
    An orchestrator:
    - chooses style
    - assembles prompt
    - calls backend model
    """

    def __init__(self, registry: Optional[StyleRegistry] = None, llm=None) -> None:
        self.registry = registry or StyleRegistry()
        self.llm = llm or MockLLM()

    def respond(
        self,
        user_text: str,
        style_name: str = "friendly_casual",
        system_extra: Optional[str] = None,
        output_format: str = "plain",
        temperature: float = 0.7,
    ) -> str:
        style = self.registry.get(style_name)
        prompt = assemble_prompt(
            user_text=user_text,
            style=style,
            system_extra=system_extra,
            output_format=output_format,
        )
        return self.llm.generate(prompt, temperature=temperature)

    def respond_blend(
        self,
        user_text: str,
        style_weights: Dict[str, float],
        system_extra: Optional[str] = None,
        output_format: str = "plain",
        temperature: float = 0.7,
    ) -> str:
        prompt = assemble_prompt_blend(
            user_text=user_text,
            registry=self.registry,
            style_weights=style_weights,
            system_extra=system_extra,
            output_format=output_format,
        )
        return self.llm.generate(prompt, temperature=temperature)


# ----------------------------
# Demo usage
# ----------------------------

if __name__ == "__main__":
    app = MultiStyleLLM()

    prompt = "Design an explanation of quantum teleportation for a beginner."

    for s in app.registry.list_styles():
        print("\n" + "=" * 80)
        print(f"STYLE: {s}")
        print(app.respond(prompt, style_name=s))

    print("\n" + "=" * 80)
    print("BLENDED STYLE: polite_formal (0.55) + socratic_teacher (0.45)")
    print(app.respond_blend(
        prompt,
        style_weights={"polite_formal": 0.55, "socratic_teacher": 0.45}
    ))
