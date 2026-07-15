# llm_speaking_concept.py
# Conceptual demo: a lightweight “LLM that speaks” (verbal topic → response)
# Note: This is an educational, architecture-level sketch—not a full LLM.

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Any
import re


# ----------------------------
# Core “Verbal Topic” Model
# ----------------------------

@dataclass
class Topic:
    """
    A topic that can be verbalized. In a real LLM, this would be embedded tokens
    and transformed by a transformer stack.
    """
    name: str
    prompt: str
    constraints: Optional[Dict[str, Any]] = None


class SimpleVerbalLLM:
    """
    Conceptual LLM:
    - Takes a topic/prompt
    - Produces an answer by assembling a response from learned-like heuristics
      (placeholder for actual neural generation)
    """

    def __init__(self, persona: str = "clear, helpful, verbal"):
        self.persona = persona

    def _extract_keywords(self, text: str, k: int = 8) -> List[str]:
        words = re.findall(r"[A-Za-z']+", text.lower())
        stop = {
            "the", "and", "or", "to", "of", "in", "a", "an", "is", "are", "be", "it",
            "that", "this", "for", "with", "as", "on", "at", "by", "from", "i", "you",
            "we", "they", "he", "she", "but", "not"
        }
        scored = [w for w in words if w not in stop and len(w) > 2]
        # naive frequency ranking
        freq: Dict[str, int] = {}
        for w in scored:
            freq[w] = freq.get(w, 0) + 1
        ranked = sorted(freq.keys(), key=lambda w: (-freq[w], w))
        return ranked[:k]

    def _plan_response(self, topic: Topic) -> List[str]:
        """
        “Verbal speaking” planning stage.
        In real LLMs, this is implicit inside transformer attention + decoding.
        Here we keep it explicit for concept clarity.
        """
        keywords = self._extract_keywords(topic.prompt)
        constraints = topic.constraints or {}

        max_len = int(constraints.get("max_chars", 600))
        style = constraints.get("style", "conversational")

        bullets = [
            f"{self.persona.title()}—here’s how I’d think about “{topic.name}”.",
            "1) Clarify the goal: what you’re trying to accomplish with the topic.",
            f"2) Pull out the main threads: {', '.join(keywords) if keywords else 'key ideas'}",
            "3) Give a compact explanation, then practical guidance.",
            "4) End with a question or next step so we can iterate."
        ]

        header = f"[{style}] Speaking topic: {topic.name}\n"
        draft = header + "\n".join(bullets)

        # enforce simple char limit
        if len(draft) > max_len:
            draft = draft[:max_len].rsplit(" ", 1)[0] + "..."

        return [draft]

    def speak(self, topic: Topic) -> str:
        """
        Generate a spoken verbal response.
        """
        parts = self._plan_response(topic)
        return "\n".join(parts)


# ----------------------------
# Example Usage
# ----------------------------

def main():
    llm = SimpleVerbalLLM(persona="warm, precise, verbal")

    topic = Topic(
        name="Quantum Conversations",
        prompt=(
            "Explain how an AI could turn a spoken topic into coherent answers, "
            "and how it might manage constraints like tone and length."
        ),
        constraints={"style": "conversational", "max_chars": 700}
    )

    response = llm.speak(topic)
    print(response)


if __name__ == "__main__":
    main()
