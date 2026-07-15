# innate_intent_llm.py
"""
Concept: An "innate" LLM that speaks across different intents without being explicitly
prompted to switch modes—i.e., it maintains an internal latent intent distribution
and renders responses that can drift/compose across intents.

This file implements a *simulator* of the concept (no external model calls).
It shows:
  - persistent latent "intent state"
  - Bayesian-ish intent updates from observed text features
  - decoding that blends intent-conditioned templates + semantic connectors
  - multi-intent compositionality (top-k intent mixture)

Game-design / quantum cognition flavor (lightweight):
  - "intent amplitudes" are maintained and renormalized
  - observed tokens act like measurement operators that collapse/amend intent weights
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import math
import random
import re
import json


# -----------------------------
# Utilities
# -----------------------------

def softmax(xs: List[float], temp: float = 1.0) -> List[float]:
    t = float(temp)
    mx = max(xs) if xs else 0.0
    exps = [math.exp((x - mx) / max(1e-9, t)) for x in xs]
    s = sum(exps) if exps else 1.0
    return [e / s for e in exps]


def normalize_prob(p: Dict[str, float]) -> Dict[str, float]:
    s = sum(p.values()) or 1.0
    return {k: (v / s) for k, v in p.items()}


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def tokenize(text: str) -> List[str]:
    # simple tokenizer for demo
    return re.findall(r"[a-zA-Z']+|[0-9]+|[^\s]", text.lower())


def jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / max(1, len(sa | sb))


# -----------------------------
# Intent space
# -----------------------------

@dataclass
class IntentProfile:
    """
    Each intent has:
      - a "prior" over the innate intent state
      - a keyword signature to 'measure' from observed text
      - a set of response templates and style vectors
    """
    name: str
    prior: float
    signature_keywords: List[str]
    templates: List[str]
    style_markers: List[str]


@dataclass
class InnateIntentModel:
    intents: List[IntentProfile]
    # persistent latent "intent amplitudes"
    intent_amplitude: Dict[str, float]
    # how strongly observed evidence shifts the latent state
    evidence_strength: float = 2.0
    # prevents collapse to a single intent too quickly
    diffusion: float = 0.08
    # decoding temperature for variety
    decode_temperature: float = 0.9

    def __post_init__(self):
        if not self.intent_amplitude:
            self.intent_amplitude = {i.name: i.prior for i in self.intents}
        self.intent_amplitude = normalize_prob(self.intent_amplitude)

    @classmethod
    def create_default(cls) -> "InnateIntentModel":
        intents = [
            IntentProfile(
                name="assist",
                prior=0.30,
                signature_keywords=["how", "help", "explain", "steps", "guide", "solve", "python"],
                templates=[
                    "Here’s a clear path: {plan}.",
                    "Let’s break it down—{plan}.",
                    "I can help with that. {plan}",
                ],
                style_markers=["clarity", "steps", "actionable", "structured"],
            ),
            IntentProfile(
                name="coach",
                prior=0.20,
                signature_keywords=["practice", "learn", "improve", "train", "habit", "focus", "coach"],
                templates=[
                    "We’ll build momentum: {plan}.",
                    "Keep going—try {plan}, then refine.",
                    "Coach mode: {plan}.",
                ],
                style_markers=["motivation", "iteration", "reflection", "growth"],
            ),
            IntentProfile(
                name="creative",
                prior=0.20,
                signature_keywords=["story", "write", "world", "character", "plot", "fantasy", "metaphor"],
                templates=[
                    "Picture this: {plan}.",
                    "Let’s craft it—{plan}.",
                    "Creative thread engaged: {plan}.",
                ],
                style_markers=["imagery", "tone", "worldbuilding", "voice"],
            ),
            IntentProfile(
                name="summarize",
                prior=0.15,
                signature_keywords=["summary", "tl;dr", "recap", "overview", "in short", "brief"],
                templates=[
                    "In short: {plan}.",
                    "Recap: {plan}.",
                    "Quick overview—{plan}.",
                ],
                style_markers=["brevity", "signal", "structure", "compression"],
            ),
            IntentProfile(
                name="plan",
                prior=0.15,
                signature_keywords=["roadmap", "next", "schedule", "timeline", "milestones", "plan"],
                templates=[
                    "Roadmap: {plan}.",
                    "Here’s the schedule: {plan}.",
                    "Let’s map it: {plan}.",
                ],
                style_markers=["sequencing", "milestones", "constraints", "order"],
            ),
        ]
        return cls(intents=intents, intent_amplitude={}, evidence_strength=2.2, diffusion=0.08)

    def measure_evidence(self, text: str) -> Dict[str, float]:
        """
        Measurement operator:
          For each intent, compute similarity between text tokens and its signature.
          Convert to evidence via a squashed score.
        """
        toks = tokenize(text)
        evidence: Dict[str, float] = {}
        for intent in self.intents:
            sig = intent.signature_keywords
            sim = jaccard(toks, sig)
            # squash: small sims still matter but don't dominate
            evidence[intent.name] = sigmoid(10 * (sim - 0.12))
        return evidence

    def update_latent_state(self, text: str) -> Dict[str, float]:
        """
        Hyperdimensional-ish blend:
          - evidence acts like a measurement that boosts intent amplitude
          - diffusion prevents premature collapse
        """
        evidence = self.measure_evidence(text)

        names = [i.name for i in self.intents]
        amps = [self.intent_amplitude.get(n, 0.0) for n in names]
        evs = [evidence.get(n, 0.0) for n in names]

        # "Amplitude update" (not true quantum, but amplitude-like):
        # new_amp ∝ old_amp^(1) * exp( strength * evidence )
        # plus diffusion mixing with priors
        priors = [next(i.prior for i in self.intents if i.name == n) for n in names]

        raw = []
        for a, e, pr in zip(amps, evs, priors):
            updated = (a + 1e-9) * math.exp(self.evidence_strength * e)
            # diffusion towards prior
            updated = (1.0 - self.diffusion) * updated + self.diffusion * pr
            raw.append(updated)

        probs = softmax([math.log(max(r, 1e-9)) for r in raw], temp=1.0)
        self.intent_amplitude = {n: p for n, p in zip(names, probs)}
        return self.intent_amplitude

    def top_intents(self, k: int = 2) -> List[Tuple[str, float]]:
        items = sorted(self.intent_amplitude.items(), key=lambda x: x[1], reverse=True)
        return items[:k]

    def craft_response(self, user_text: str, k: int = 3) -> str:
        """
        Decode by blending intent-conditioned templates.
        Composition:
          - choose top-k intents
          - create a "plan" fragment using each intent's style markers
          - render a response template weighted by intent amplitudes
        """
        # update innate state from text
        self.update_latent_state(user_text)

        measured = self.top_intents(k=k)
        names = [n for n, _ in measured]
        weights = {n: w for n, w in measured}

        # Create plan fragment(s) using weighted intent "style markers"
        toks = tokenize(user_text)
        hint = " / ".join(toks[:12]) if toks else "focus on the goal"

        # Small "transpiler" from intent amplitudes -> phrase operators
        # (game-design metaphor: convert latent intent into surface plan operators)
        ops = []
        for intent in self.intents:
            if intent.name not in weights:
                continue
            w = weights[intent.name]
            # pick a few markers deterministically-ish
            m = random.sample(intent.style_markers, k=min(2, len(intent.style_markers)))
            ops.append((w, f"{intent.name}:{'&'.join(m)}"))
        ops.sort(reverse=True, key=lambda x: x[0])
        operator_trace = ", ".join([o for _, o in ops])

        # Create a plan string by mixing user hints with intent operators
        # Keep it concise.
        plan_parts = []
        if any(n == "summarize" for n in names):
            plan_parts.append(f"compress the ask into the core question ({hint})")
        if any(n == "plan" for n in names):
            plan_parts.append("outline next milestones with 3 short phases")
        if any(n == "assist" for n in names):
            plan_parts.append("provide a minimal working example + explanation")
        if any(n == "coach" for n in names):
            plan_parts.append("suggest one practice step and a refinement loop")
        if any(n == "creative" for n in names):
            plan_parts.append("add one vivid metaphor to lock in understanding")

        # Ensure something exists even if no intents matched (shouldn't happen)
        if not plan_parts:
            plan_parts = [f"respond directly to: {hint}"]

        plan = "; ".join(plan_parts) + f" | ops={operator_trace}"

        # Choose a rendering intent (weighted random)
        r = random.random()
        cum = 0.0
        chosen_intent = measured[0][0]
        for name, w in measured:
            cum += w
            if r <= cum:
                chosen_intent = name
                break

        intent_obj = next(i for i in self.intents if i.name == chosen_intent)
        # pick a template with mild randomness
        idx = int(random.random() ** (1 / max(1e-6, self.decode_temperature)) * len(intent_obj.templates))
        idx = min(idx, len(intent_obj.templates) - 1)

        template = intent_obj.templates[idx]
        return template.format(plan=plan).replace("  ", " ").strip()

    def respond(self, user_text: str) -> Dict[str, object]:
        """
        Returns a structured response for introspection:
          - response text
          - latent state distribution
          - evidence signals
        """
        evidence = self.measure_evidence(user_text)
        state = self.update_latent_state(user_text)
        text = self.craft_response(user_text, k=3)

        return {
            "input": user_text,
            "response": text,
            "intent_amplitude": state,
            "evidence": evidence,
            "top_intents": self.top_intents(k=3),
        }


# -----------------------------
# Demo usage
# -----------------------------

if __name__ == "__main__":
    random.seed(7)
    model = InnateIntentModel.create_default()

    tests = [
        "Can you help me write a python script that does intent routing?",
        "Give me a brief recap and then a roadmap for improving it.",
        "Write a fantasy-like story about quantum cognition but keep it grounded.",
        "I want practice steps to learn how LLMs blend intents.",
        "Explain in short how to build a system that switches modes innately.",
    ]

    for t in tests:
        out = model.respond(t)
        print("\n" + "=" * 80)
        print("USER:", out["input"])
        print("TOP INTENTS:", out["top_intents"])
        print("RESPONSE:", out["response"])
        print("LATENT STATE:", json.dumps(out["intent_amplitude"], indent=2))
