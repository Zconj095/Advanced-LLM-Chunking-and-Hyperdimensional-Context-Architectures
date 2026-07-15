"""
multi_llm_speaking_methods.py

A small, game-design/quantum-flavored framework that conceptually demonstrates an
"LLM using multiple speaking methods".

- Think of this as a router + ensemble of "speaking modes" (styles).
- Each mode can apply a different constraint/transform to the response.
- It’s written to be provider-agnostic: plug in your own LLM call in `call_llm`.
- Includes "speech" methods: instructive, conversational, Socratic, chain-of-impression,
  terse/telegraphic, roleplay, and formal.

No magical feel: everything is rule/transform based.
Quantum flavor is implemented as probabilistic mode mixing and uncertainty-aware routing.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple


# ---------------------------
# Utilities
# ---------------------------

def softmax(xs: List[float], temperature: float = 1.0) -> List[float]:
    """Numerically stable softmax."""
    if not xs:
        return []
    t = max(1e-9, temperature)
    m = max(xs)
    exps = [math.exp((x - m) / t) for x in xs]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def tokenize(text: str) -> List[str]:
    """Toy tokenizer for heuristic scoring."""
    return re.findall(r"\w+|[^\w\s]", text, re.UNICODE)


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def truncate_words(text: str, max_words: int) -> str:
    words = text.split()
    if len(words) <= max_words:
        return text
    return " ".join(words[:max_words]).rstrip() + "…"


# ---------------------------
# Core types
# ---------------------------

@dataclass
class Mode:
    name: str
    description: str
    # A function that transforms the final response (style/format constraints).
    transformer: Callable[[str, Dict[str, Any]], str]
    # A function that scores suitability for a prompt/context.
    scorer: Callable[[str, Dict[str, Any]], float]


@dataclass
class QuantumRouterConfig:
    temperature: float = 0.9           # sampling temperature for mode weights
    exploration: float = 0.15          # how much to keep non-top modes alive
    min_confidence: float = 0.20       # if all scores low, fallback to safe mode
    max_words_by_mode: int = 250       # hard cap (game-design guardrail)


# ---------------------------
# "LLM" provider placeholder
# ---------------------------

def call_llm(messages: List[Dict[str, str]], **kwargs) -> str:
    """
    Replace this with your actual LLM call.
    messages: [{"role":"system"|"user"|"assistant", "content": "..."}]
    Returns a string response.
    """
    # Stub behavior: echo with minimal transformation.
    # In real usage, connect to your model provider.
    user = next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")
    return f"(LLM_STUB) You said: {user}"


# ---------------------------
# Speaking methods (modes)
# ---------------------------

def mode_instruct(response: str, ctx: Dict[str, Any]) -> str:
    # Provide a clear plan + bullet steps.
    return (
        "Plan:\n"
        "- Identify the goal\n"
        "- Apply the relevant method\n"
        "- Produce a direct answer\n\n"
        f"Response:\n{response}"
    )


def mode_conversational(response: str, ctx: Dict[str, Any]) -> str:
    name = ctx.get("persona_name", "friend")
    return f"{name}, here’s the gist—{response}"


def mode_socratic(response: str, ctx: Dict[str, Any]) -> str:
    # Convert into question-led structure.
    qs = [
        "What exactly would success look like in one sentence?",
        "Which constraints matter most right now (time, accuracy, style, risk)?",
        "What’s the simplest model that still answers the question?"
    ]
    return f"Socratic pass:\n" + "\n".join(f"- {q}" for q in qs) + f"\n\nProvisional answer:\n{response}"


def mode_terse(response: str, ctx: Dict[str, Any]) -> str:
    max_words = ctx.get("max_words", 90)
    return truncate_words(response, max_words=max_words)


def mode_formal(response: str, ctx: Dict[str, Any]) -> str:
    return f"Formal response:\n\n{response}"


def mode_telegraphic(response: str, ctx: Dict[str, Any]) -> str:
    # Remove extra fluff, keep short segments.
    # Simple heuristic: compress whitespace and replace long sentences.
    compact = re.sub(r"\s+", " ", response).strip()
    compact = compact.replace(".", ". ")
    # Keep first 2-3 sentences.
    sentences = re.split(r"(?<=[.!?])\s+", compact)
    picked = sentences[:3] if len(sentences) >= 3 else sentences
    return " / ".join(s.strip() for s in picked if s.strip())


def mode_roleplay(response: str, ctx: Dict[str, Any]) -> str:
    # Lightweight roleplay wrapper—no magic, just narrative framing.
    role = ctx.get("roleplay_role", "analyst")
    tone = ctx.get("roleplay_tone", "precise")
    return f"[{role} • {tone}] {response}"


# Scorers: heuristics based on prompt/context
def scorer_instruct(prompt: str, ctx: Dict[str, Any]) -> float:
    p = prompt.lower()
    score = 0.0
    score += 1.2 if any(w in p for w in ["how", "steps", "guide", "instructions", "implement", "build"]) else 0.0
    score += 0.4 if "plan" in p else 0.0
    return score


def scorer_conversational(prompt: str, ctx: Dict[str, Any]) -> float:
    p = prompt.lower()
    score = 0.0
    score += 1.0 if any(w in p for w in ["explain", "chat", "tell me", "i want to understand", "friendly"]) else 0.0
    score += 0.3 if ctx.get("prefers_friendly", True) else 0.0
    return score


def scorer_socratic(prompt: str, ctx: Dict[str, Any]) -> float:
    p = prompt.lower()
    score = 0.0
    score += 1.1 if any(w in p for w in ["unclear", "what should", "not sure", "help me think", "decide", "tradeoffs"]) else 0.0
    score += 0.6 if "why" in p else 0.0
    return score


def scorer_terse(prompt: str, ctx: Dict[str, Any]) -> float:
    p = prompt.lower()
    score = 0.0
    score += 1.3 if any(w in p for w in ["short", "brief", "tl;dr", "few words", "concise"]) else 0.0
    score += 0.3 if ctx.get("verbosity", 0.5) < 0.5 else 0.0
    return score


def scorer_formal(prompt: str, ctx: Dict[str, Any]) -> float:
    p = prompt.lower()
    score = 0.0
    score += 1.2 if any(w in p for w in ["formal", "academic", "rigorous", "thesis", "report", "spec"]) else 0.0
    return score


def scorer_telegraphic(prompt: str, ctx: Dict[str, Any]) -> float:
    p = prompt.lower()
    score = 0.0
    score += 1.0 if any(w in p for w in ["bullet", "quick", "signal", "compressed", "commands"]) else 0.0
    return score


def scorer_roleplay(prompt: str, ctx: Dict[str, Any]) -> float:
    p = prompt.lower()
    score = 0.0
    score += 1.1 if any(w in p for w in ["act as", "roleplay", "in character", "persona", "as your"] ) else 0.0
    return score


MODES: List[Mode] = [
    Mode("instruct", "Step-by-step, plan-first guidance.", mode_instruct, scorer_instruct),
    Mode("conversational", "Warm summary + direct answer.", mode_conversational, scorer_conversational),
    Mode("socratic", "Question-led, clarifying assumptions.", mode_socratic, scorer_socratic),
    Mode("terse", "Concise response.", mode_terse, scorer_terse),
    Mode("formal", "Academic/formal tone.", mode_formal, scorer_formal),
    Mode("telegraphic", "Compressed, signal-like output.", mode_telegraphic, scorer_telegraphic),
    Mode("roleplay", "Persona framing wrapper.", mode_roleplay, scorer_roleplay),
]


# ---------------------------
# Quantum-ish router
# ---------------------------

class MultiSpeakingLLM:
    def __init__(self, config: Optional[QuantumRouterConfig] = None):
        self.config = config or QuantumRouterConfig()

    def _compute_mode_scores(
        self, prompt: str, context: Dict[str, Any]
    ) -> List[float]:
        scores = []
        for m in MODES:
            s = m.scorer(prompt, context)
            # Uncertainty heuristic: longer prompts tend to need instructive/socratic.
            # (Toy model: not claiming anything about real LLMs.)
            s += 0.15 * math.log(1 + len(tokenize(prompt)))
            # Exploration: give a tiny baseline to all modes
            s += 0.05
            scores.append(s)
        return scores

    def _choose_modes(self, scores: List[float]) -> Tuple[List[int], List[float]]:
        # Convert scores into weights; mixture sampling.
        weights = softmax(scores, temperature=self.config.temperature)

        # Keep top-k (k=2) but retain some probability mass for exploration.
        top_indices = sorted(range(len(weights)), key=lambda i: weights[i], reverse=True)
        k = 2
        keep = set(top_indices[:k])

        # Exploration: add one more mode probabilistically.
        if random.random() < self.config.exploration:
            extra = random.choice(top_indices[k:])
            keep.add(extra)

        kept = sorted(list(keep))
        kept_weights = [weights[i] for i in kept]

        # Renormalize
        s = sum(kept_weights) or 1.0
        kept_weights = [w / s for w in kept_weights]
        return kept, kept_weights

    def respond(
        self,
        prompt: str,
        context: Optional[Dict[str, Any]] = None,
        llm_kwargs: Optional[Dict[str, Any]] = None,
    ) -> str:
        """
        1) Score each speaking mode.
        2) Mixture-select a subset.
        3) Call the LLM once (or you can call multiple times).
        4) Transform final output according to chosen modes.
        """
        context = context or {}
        llm_kwargs = llm_kwargs or {}

        scores = self._compute_mode_scores(prompt, context)
        best = max(scores) if scores else 0.0

        # Fallback to conversational if everything seems low
        if best < self.config.min_confidence:
            chosen_modes = [MODES.index(next(m for m in MODES if m.name == "conversational"))]
            mode_weights = [1.0]
        else:
            chosen_modes, mode_weights = self._choose_modes(scores)

        # Build messages for the underlying LLM call.
        system_directive = (
            "You are an assistant that follows the user's intent. "
            "Return a helpful response. Speaking style will be applied afterward."
        )
        messages = [
            {"role": "system", "content": system_directive},
            {"role": "user", "content": prompt},
        ]

        base_response = call_llm(messages, **llm_kwargs)

        # Transform via mixture of modes
        transformed_candidates: List[str] = []
        for idx in chosen_modes:
            mode = MODES[idx]
            ctx2 = dict(context)
            # Mode-specific guards
            ctx2["max_words"] = min(
                self.config.max_words_by_mode,
                ctx2.get("max_words", self.config.max_words_by_mode),
            )
            transformed_candidates.append(mode.transformer(base_response, ctx2))

        # If multiple candidates, select one stochastically weighted by mode weights.
        if len(transformed_candidates) == 1:
            return transformed_candidates[0]

        chosen = random.choices(transformed_candidates, weights=mode_weights, k=1)[0]
        return chosen


# ---------------------------
# CLI demo
# ---------------------------

def _demo():
    router = MultiSpeakingLLM()
    prompts = [
        "How do I design a simple quantum-inspired router for an LLM?",
        "Explain it to me in a friendly way, but keep it short.",
        "I’m not sure how to choose between two approaches—help me think.",
        "Write a formal report style answer.",
        "Act as a roleplay analyst and give me compressed output.",
    ]

    for i, p in enumerate(prompts, 1):
        print("\n" + "=" * 80)
        print(f"DEMO {i} PROMPT: {p}")
        out = router.respond(
            p,
            context={
                "prefers_friendly": True,
                "verbosity": 0.35,
                "roleplay_role": "shadow-analyst",
                "roleplay_tone": "yin-precise",
                "persona_name": "Rin",
            },
            llm_kwargs={},
        )
        print("OUTPUT:\n", out)


if __name__ == "__main__":
    _demo()
