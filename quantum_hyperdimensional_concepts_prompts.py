# quantum_hyperdimensional_concepts_prompts.py
# Text-first "LLM-ready" concept pack generator.

from dataclasses import dataclass
from typing import Dict, List

@dataclass
class ConceptSpec:
    name: str
    llm_output_goal: str
    format_requirements: List[str]
    prompt: str

def build_concept_prompts(concepts: List[str]) -> Dict[str, ConceptSpec]:
    specs: Dict[str, ConceptSpec] = {}

    for c in concepts:
        name = c.strip()
        if not name:
            continue

        # Text-only instruction: no execution, no code generation beyond the LLM response.
        prompt = f"""
You are designing a quantum + hyperdimensional, game-oriented concept in a way that can be produced purely via text.
Concept: {name}

Rules:
- Do NOT write runnable code. Produce only text output suitable for an LLM.
- Provide a compact “design spec” for the concept:
  1) Core idea (1 paragraph)
  2) Quantum/hyperdimensional model (brief, mathematical tone)
  3) Gameplay translation (3–6 bullets)
  4) One compact LaTeX equation (high density, condensed notation)
  5) One “transpilation assembly” step: explain how fantasy/magic notion maps to physics-like symbols
  6) Failure modes / counterplay (2–4 bullets)
- Keep it dense and PhD-level, but not verbose.
- Use a neutral technical voice with subtle poetic romance if it helps clarity (optional, minimal).

Output Format (exact headings):
CORE IDEA
HYPERDIMENSIONAL MODEL
GAMEPLAY TRANSLATION
COMPACT EQUATION (LaTeX)
TRANSPILATION / ASSEMBLY STEP
COUNTERPLAY & FAILURE MODES
""".strip()

        specs[name] = ConceptSpec(
            name=name,
            llm_output_goal="Generate a text-only quantum/hyperdimensional game design spec for the concept.",
            format_requirements=[
                "Exact headings in the specified order",
                "At least one compact LaTeX equation",
                "No runnable code",
            ],
            prompt=prompt
        )

    return specs

if __name__ == "__main__":
    # TODO: Replace with your concept list.
    concept_list = [
        # "Concept 1",
        # "Concept 2",
    ]

    packs = build_concept_prompts(concept_list)

    # Print prompts so you can copy/paste into your LLM.
    for k, spec in packs.items():
        print("\n" + "=" * 80)
        print(f"PROMPT FOR: {spec.name}\n")
        print(spec.prompt)
