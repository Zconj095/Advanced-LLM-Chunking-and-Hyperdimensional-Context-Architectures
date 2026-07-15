# llm_speaking_domain.py
"""
A tiny, game-design-friendly "LLM using a speaking domain" concept.

Idea:
- You define a "speaking domain" as an abstract space of discourse:
  topics, intents, style, constraints, and permitted transformations.
- The model is implemented as a differentiable-ish pipeline:
  - Encode input into a latent state
  - Perform "domain-guided" retrieval/transition in latent space
  - Decode into tokens that satisfy domain constraints
  - Score and iteratively self-correct under the domain
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional
import math
import random
import re


# -----------------------------
# Token utilities
# -----------------------------
def simple_tokenize(text: str) -> List[str]:
    # Very small tokenizer for demo purposes.
    # Splits words and keeps punctuation as tokens.
    return re.findall(r"\w+|[^\w\s]", text, flags=re.UNICODE)


def detokenize(tokens: List[str]) -> str:
    # Simple detokenizer that tries to be readable.
    out = []
    for t in tokens:
        if not out:
            out.append(t)
            continue
        if re.match(r"[^\w\s]", t):  # punctuation attaches
            out[-1] = out[-1] + t
        else:
            if out[-1] and re.match(r"[^\w\s]", out[-1]):
                out.append(t)
            else:
                out.append(" " + t)
    return "".join(out)


# -----------------------------
# Hyper-compact math helpers
# -----------------------------
def cosine_sim(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) + 1e-12
    nb = math.sqrt(sum(x * x for x in b)) + 1e-12
    return dot / (na * nb)


def softmax(xs: List[float], temp: float = 1.0) -> List[float]:
    m = max(xs)
    exps = [math.exp((x - m) / max(temp, 1e-9)) for x in xs]
    s = sum(exps) + 1e-12
    return [e / s for e in exps]


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


# -----------------------------
# "Speaking Domain" definition
# -----------------------------
@dataclass
class SpeakingDomain:
    """
    A speaking domain defines:
    - permitted topics
    - intent labels
    - style constraints
    - transformation rules (allowed operations) expressed as scoring biases
    """
    name: str

    # Example "vocabulary" of intents/topics (game-friendly)
    allowed_topics: List[str] = field(default_factory=lambda: ["general", "programming", "math", "story"])
    allowed_intents: List[str] = field(default_factory=lambda: ["explain", "summarize", "code", "roleplay"])

    # Style controls
    style: Dict[str, float] = field(default_factory=lambda: {
        "conciseness": 0.6,     # higher => more concise
        "formality": 0.5,       # higher => more formal
        "warmth": 0.4,          # higher => warmer
    })

    # A constraint set that biases decoding (not hard blocking—demo style)
    constraints: Dict[str, float] = field(default_factory=lambda: {
        "no_profanity": 1.0,
        "no_personal_data": 1.0,
        "be_useful": 1.0,
    })

    # "Latent transformation" weights for domain-guided transitions
    # (conceptually: a tiny quantum-like gating that prefers certain latent transitions)
    transition_bias: Dict[str, float] = field(default_factory=lambda: {
        "topic_alignment": 1.0,
        "intent_alignment": 1.0,
        "style_alignment": 1.0,
    })

    def score_text(self, text: str) -> float:
        """
        Domain scoring: higher is better.
        This is deliberately simple but structured so you can expand it.
        """
        # Topic heuristics
        topic_score = 0.0
        lowered = text.lower()

        topic_markers = {
            "programming": ["python", "code", "function", "class", "script", "typescript", "api"],
            "math": ["equation", "matrix", "vector", "probability", "latex", "integral"],
            "story": ["king", "queen", "magic", "sword", "fate", "chronicle"],
            "general": ["explain", "guide", "concept", "overview", "idea"],
        }
        for topic in self.allowed_topics:
            if topic == "general":
                continue
            for m in topic_markers.get(topic, []):
                if m in lowered:
                    topic_score += 1.0

        # Intent heuristics
        intent_score = 0.0
        intent_markers = {
            "explain": ["why", "how", "because", "concept", "explain"],
            "summarize": ["summary", "in short", "tl;dr", "brief"],
            "code": ["python", "def ", "class ", "import ", "code"],
            "roleplay": ["you are", "imagine", "as if", "in character", "dialogue"],
        }
        for intent in self.allowed_intents:
            for m in intent_markers.get(intent, []):
                if m in lowered:
                    intent_score += 1.0

        # Style constraints (soft heuristics)
        warmth = self.style.get("warmth", 0.4)
        conc = self.style.get("conciseness", 0.6)
        formal = self.style.get("formality", 0.5)

        len_norm = len(text.split()) / 80.0
        conc_score = 1.0 - clamp(len_norm - (0.2 + conc * 0.4), 0.0, 1.0)

        formal_score = 0.0
        if formal > 0.5:
            formal_score = 1.0 if any(w in lowered for w in ["therefore", "moreover", "however", "consequently"]) else 0.4
        else:
            formal_score = 1.0 if not any(w in lowered for w in ["therefore", "moreover", "consequently"]) else 0.7

        # Constraint penalties
        penalty = 0.0
        if self.constraints.get("no_profanity", 1.0) > 0:
            profanities = ["fuck", "shit", "asshole"]
            if any(p in lowered for p in profanities):
                penalty += 2.0
        if self.constraints.get("no_personal_data", 1.0) > 0:
            # crude heuristic: emails/phones
            if re.search(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", text) or re.search(r"\b\d{3}[- ]?\d{3}[- ]?\d{4}\b", text):
                penalty += 1.5

        be_useful = 0.8 if (":" in text or "->" in text or len(text) > 60) else 0.4

        # Weighted sum
        w_topic = self.transition_bias.get("topic_alignment", 1.0)
        w_intent = self.transition_bias.get("intent_alignment", 1.0)
        w_style = self.transition_bias.get("style_alignment", 1.0)

        raw = (
            w_topic * topic_score +
            w_intent * intent_score +
            w_style * (0.5 * conc_score + 0.4 * formal_score + 0.1 * warmth + 0.2 * be_useful)
        )

        return raw - penalty


# -----------------------------
# Tiny embedding / latent simulation
# -----------------------------
@dataclass
class TinyLatentEmbedder:
    dim: int = 32
    seed: int = 42

    def __post_init__(self):
        random.seed(self.seed)

        # Create a tiny random projection for "features"
        self.feature_vecs: Dict[str, List[float]] = {}
        self._rng = random.Random(self.seed)

    def _vec_for_feature(self, feature: str) -> List[float]:
        if feature in self.feature_vecs:
            return self.feature_vecs[feature]
        # Deterministic-ish random vector based on feature hash.
        r = random.Random(hash(feature) ^ self.seed)
        v = [r.uniform(-1, 1) for _ in range(self.dim)]
        # normalize
        n = math.sqrt(sum(x * x for x in v)) + 1e-12
        v = [x / n for x in v]
        self.feature_vecs[feature] = v
        return v

    def embed(self, text: str) -> List[float]:
        tokens = simple_tokenize(text.lower())
        # Feature counts via simple token categories
        # (topic/intents/stylistic cues)
        feats: Dict[str, float] = {}

        for t in tokens:
            if t.isdigit():
                feats["number"] = feats.get("number", 0) + 1
            elif len(t) <= 2 and t.isalpha():
                feats["shortword"] = feats.get("shortword", 0) + 1
            elif t in {"python", "code", "def", "class", "import"}:
                feats["programming"] = feats.get("programming", 0) + 1
            elif t in {"equation", "latex", "vector", "matrix"}:
                feats["math"] = feats.get("math", 0) + 1
            elif t in {"explain", "how", "why", "because"}:
                feats["explain"] = feats.get("explain", 0) + 1
            elif t in {"summary", "tl", "dr"}:
                feats["summarize"] = feats.get("summarize", 0) + 1
            elif t in {"roleplay", "imagine", "as", "dialogue"}:
                feats["roleplay"] = feats.get("roleplay", 0) + 1
            else:
                feats["other"] = feats.get("other", 0) + 0.15

        # Sum projected feature vectors
        z = [0.0 for _ in range(self.dim)]
        total = 0.0
        for f, c in feats.items():
            v = self._vec_for_feature(f)
            for i in range(self.dim):
                z[i] += c * v[i]
            total += c

        # normalize by total magnitude
        if total > 0:
            z = [x / math.sqrt(total) for x in z]

        return z


# -----------------------------
# Speaking-domain guided "generation"
# -----------------------------
@dataclass
class SpeakingDomainLLM:
    domain: SpeakingDomain
    embedder: TinyLatentEmbedder = field(default_factory=TinyLatentEmbedder)

    # "Memory" of candidate responses (game-friendly, no training required)
    canned_responses: List[str] = field(default_factory=lambda: [
        "Sure—here’s a clean, domain-aligned response.\n\n1) Context\n2) Method\n3) Result\n4) Notes",
        "I’ll explain the core idea first, then provide an implementation outline.\n\nKey points:\n- Constraints\n- Strategy\n- Example",
        "Below is a concise code-oriented answer that stays within the speaking domain.\n\n```python\n# example\n```",
        "Let’s approach this like a structured dialogue: define intent, propose steps, then verify against constraints.",
        "Summary (TL;DR): I will map the input into a latent speaking state, gate it by domain constraints, and decode an output that maximizes domain score."
    ])

    def _domain_gate_candidates(self, prompt: str) -> List[Tuple[str, float]]:
        pz = self.embedder.embed(prompt)
        scored = []
        for cand in self.canned_responses:
            cz = self.embedder.embed(cand)
            align = cosine_sim(pz, cz)  # "semantic" alignment proxy
            domain_score = self.domain.score_text(cand)  # speaking-domain compliance
            # Joint score: alignment * domain compliance
            score = (0.6 * align + 0.4 * math.tanh(domain_score))
            scored.append((cand, score))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored

    def generate(
        self,
        prompt: str,
        max_rounds: int = 3,
        diversity: float = 0.35,
        rng_seed: Optional[int] = None
    ) -> str:
        """
        A minimal iterative "self-correction" loop:
        - pick candidate(s) gated by speaking domain score
        - optionally "revise" by adding structure or trimming
        """
        rng = random.Random(rng_seed if rng_seed is not None else 1234)

        candidates = self._domain_gate_candidates(prompt)
        top_k = candidates[: min(3, len(candidates))]
        texts = [t for t, _ in top_k]

        # If prompt looks like code request, bias towards code-y canned responses.
        wants_code = any(w in prompt.lower() for w in ["code", "python", "typescript", "script", "implement"])
        if wants_code:
            texts = [t for t in texts if "```" in t] + texts

        # Iterative refinement: choose best among slight variants.
        best_text = None
        best_score = -1e9

        for round_idx in range(max_rounds):
            for base in texts:
                variant = self._revise_variant(base, prompt, round_idx, rng, diversity)
                s = self.domain.score_text(variant)
                # add mild preference for closeness to base candidate
                s += 0.15 * cosine_sim(self.embedder.embed(prompt), self.embedder.embed(variant))
                if s > best_score:
                    best_score = s
                    best_text = variant

        return best_text or texts[0]

    def _revise_variant(self, base: str, prompt: str, round_idx: int, rng: random.Random, diversity: float) -> str:
        lowered = prompt.lower()
        text = base

        # Light "transpilation" steps:
        # - If user asks for python, ensure code block present in this toy setting.
        wants_python = "python" in lowered
        wants_explain = any(w in lowered for w in ["explain", "concept", "idea", "why", "how"])

        # Make variant shorter if domain conciseness is high
        conc = self.domain.style.get("conciseness", 0.6)
        if conc > 0.65:
            # trim to first 3 lines
            lines = text.splitlines()
            text = "\n".join(lines[:3]).strip()

        # Add structure depending on round
        if round_idx == 1 and wants_explain:
            if "Key points" not in text:
                text = f"{text}\n\nKey points: {self._keypoints_for_prompt(prompt)}"

        # If wants python, wrap in a tiny code block (demo-only)
        if wants_python and "```python" not in text:
            code = (
                "# domain-aligned pseudo-LLM output (demo)\n"
                "def respond(prompt: str) -> str:\n"
                "    return 'Mapped into speaking-domain latent state; gated decode.'\n"
            )
            text = f"{text}\n\n```python\n{code}```"

        # Small diversification: sometimes add a single-line intent label
        if rng.random() < diversity:
            label = self._infer_intent(prompt)
            text = f"[intent={label}] {text}"

        return text.strip()

    def _infer_intent(self, prompt: str) -> str:
        p = prompt.lower()
        if any(w in p for w in ["summarize", "tl;dr", "brief"]):
            return "summarize"
        if any(w in p for w in ["code", "python", "typescript", "implement"]):
            return "code"
        if any(w in p for w in ["roleplay", "dialogue", "as if", "imagine"]):
            return "roleplay"
        return "explain"

    def _keypoints_for_prompt(self, prompt: str) -> str:
        p = prompt.lower()
        if "quantum" in p or "hyper" in p:
            return "latent state → domain gating → constrained decoding"
        if "python" in p or "code" in p:
            return "tokenize → embed → score by domain → revise"
        return "intent alignment → style compliance → helpful structure"


# -----------------------------
# Example usage
# -----------------------------
def main():
    domain = SpeakingDomain(
        name="SpeakingDomain:Assist",
        allowed_topics=["general", "programming", "math", "story"],
        allowed_intents=["explain", "summarize", "code", "roleplay"],
        style={"conciseness": 0.7, "formality": 0.45, "warmth": 0.35},
        constraints={"no_profanity": 1.0, "no_personal_data": 1.0, "be_useful": 1.0},
        transition_bias={"topic_alignment": 1.0, "intent_alignment": 1.0, "style_alignment": 1.0},
    )

    llm = SpeakingDomainLLM(domain=domain)

    prompt = "Generate a python file of the concept of an LLM using a speaking domain"
    out = llm.generate(prompt, max_rounds=3, rng_seed=7)
    print(out)


if __name__ == "__main__":
    main()
