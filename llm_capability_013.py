#!/usr/bin/env python3
"""
LLM Domain-Specific Lexicon Speaker (DSS-Lexicon)

Goal:
- Constrain an LLM-like speaker to use correct domain-specific vocabulary.
- Detect domain terms and ensure "they are used correctly" (lightweight heuristics).
- Generate responses that stay inside a chosen domain register.

This is a game-design / quantum-cognition inspired scaffold:
- Think of "domain correctness" as a scoring function over token usage patterns.
- Sampling is biased toward tokens that satisfy dictionary + context constraints.

Note:
- This file does NOT call an actual LLM API. It simulates a domain-aware speaker.
- You can plug in a real LLM later by replacing `generate_candidate`.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


# -----------------------------
# Domain model
# -----------------------------

@dataclass(frozen=True)
class DomainTerm:
    """A domain term with lightweight usage expectations."""
    term: str
    # Expected nearby "roles" (very heuristic; can be expanded)
    # Example: "backprop" often appears near "gradient", "loss"
    co_occurs_with: Tuple[str, ...] = ()
    # If term is present, certain patterns should appear somewhere nearby
    must_have_phrases: Tuple[str, ...] = ()
    # If term is present, certain phrases should not appear (to avoid misuse)
    forbidden_phrases: Tuple[str, ...] = ()
    # Optional part-of-speech-ish expectation via regex patterns
    # e.g., term used like "X is a Y" or "use X to Y"
    usage_patterns: Tuple[str, ...] = ()

    def regex(self) -> re.Pattern:
        # Word boundary matching; allow hyphen variants lightly
        escaped = re.escape(self.term)
        return re.compile(rf"\b{escaped}\b", flags=re.IGNORECASE)


@dataclass
class DomainSpec:
    """A domain specification controlling vocabulary and correctness scoring."""
    name: str
    terms: Dict[str, DomainTerm] = field(default_factory=dict)
    # Domain "register" hints
    style_biased_phrases: Tuple[str, ...] = (
        "Therefore,",
        "In practice,",
        "Formally,",
        "Operationally,",
        "Consequently,",
    )

    def add_term(self, term: DomainTerm) -> None:
        self.terms[term.term.lower()] = term

    def detect_terms(self, text: str) -> List[DomainTerm]:
        found: List[DomainTerm] = []
        for t in self.terms.values():
            if t.regex().search(text):
                found.append(t)
        return found


# -----------------------------
# Quantum-ish scoring (game mechanics)
# -----------------------------

def softmax(xs: Sequence[float], temperature: float = 1.0) -> List[float]:
    t = max(temperature, 1e-9)
    m = max(xs) if xs else 0.0
    exps = [math.exp((x - m) / t) for x in xs]
    s = sum(exps) if exps else 1.0
    return [e / s for e in exps]


def tokenize(text: str) -> List[str]:
    # Very simple tokenizer: keep words and domain symbols
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+(?:\.\d+)?|[\-\+\*/=(),.%]", text)


def window_text(tokens: List[str], center: int, radius: int = 10) -> str:
    lo = max(0, center - radius)
    hi = min(len(tokens), center + radius + 1)
    return " ".join(tokens[lo:hi])


@dataclass
class DSSConfig:
    domain_name: str
    temperature: float = 0.8
    # Weight factors for scoring correctness
    w_term_coverage: float = 1.2
    w_cooccurrence: float = 1.0
    w_pattern_fit: float = 1.3
    w_forbidden_penalty: float = 2.5
    w_style_bonus: float = 0.5
    # If true: require minimal number of domain terms
    min_terms: int = 2


# -----------------------------
# Candidate generation (simulated)
# -----------------------------

def generate_candidate(domain: DomainSpec, seed_terms: List[DomainTerm], prompt: str) -> str:
    """
    Simulate candidates with domain vocabulary.
    Replace this with a real LLM later if desired.
    """
    # Pick 2-5 terms, biasing toward seed terms
    all_terms = list(domain.terms.values())
    picks = []
    if seed_terms:
        picks.extend(random.sample(seed_terms, k=min(len(seed_terms), random.randint(2, 4))))
    while len(picks) < random.randint(2, 5):
        picks.append(random.choice(all_terms))
    # Deduplicate by term
    unique = []
    seen = set()
    for t in picks:
        k = t.term.lower()
        if k not in seen:
            seen.add(k)
            unique.append(t)

    # Build a faux technical response
    # Use style-biased leading phrases sometimes
    lead = random.choice(domain.style_biased_phrases)
    anchors = ["we", "the", "this", "I"]
    anchor = random.choice(anchors)

    # Add co-occurrence hints if present
    used_terms = [t.term for t in unique]
    co_hints = []
    for t in unique:
        for c in t.co_occurs_with:
            if c.lower() not in [x.lower() for x in used_terms]:
                # only add hint if exists in domain terms
                if c.lower() in domain.terms:
                    co_hints.append(c)

    # Construct "domain-correct" structure heuristically
    body = (
        f"{lead} {anchor} analyze the problem using {used_terms[0]} "
        f"and {used_terms[1] if len(used_terms) > 1 else used_terms[0]}. "
    )
    if co_hints:
        body += f"Operationally, we couple {', '.join(list(dict.fromkeys(co_hints))[:2])} with the selected terms. "
    # Add a concluding formal sentence
    body += "Formally, this yields consistent interpretation under the chosen domain constraints."
    # Mild prompt echo
    if prompt.strip():
        body += f" (Context: {prompt.strip()[:80]})"
    return body


# -----------------------------
# Correctness scoring
# -----------------------------

def score_text(domain: DomainSpec, text: str, cfg: DSSConfig) -> float:
    terms_found = domain.detect_terms(text)
    term_set = {t.term.lower() for t in terms_found}

    # Coverage
    coverage = len(terms_found)

    # Co-occurrence scoring:
    # for each found term, check whether its expected co-terms appear
    co_score = 0.0
    for t in terms_found:
        if not t.co_occurs_with:
            continue
        expected = [c.lower() for c in t.co_occurs_with if c.lower() in domain.terms]
        if not expected:
            continue
        hit = sum((c in term_set) for c in expected)
        co_score += hit / len(expected)

    # Pattern fit + forbidden penalty
    pattern_score = 0.0
    forbidden_penalty = 0.0

    tokens = tokenize(text)

    # Local heuristic checks: if term appears, ensure at least one usage pattern matches
    # or at least one must-have phrase exists.
    for t in terms_found:
        # forbidden
        for fp in t.forbidden_phrases:
            if fp.lower() in text.lower():
                forbidden_penalty += 1.0

        # usage patterns
        ok_any = False
        for ptn in t.usage_patterns:
            if re.search(ptn, text, flags=re.IGNORECASE):
                ok_any = True
                break

        if ok_any:
            pattern_score += 1.0
        else:
            # fall back to must_have_phrases
            must = 0
            for mp in t.must_have_phrases:
                if mp.lower() in text.lower():
                    must += 1
            if must > 0:
                pattern_score += must / max(1, len(t.must_have_phrases))

    # Style bonus
    style_bonus = 0.0
    for sp in domain.style_biased_phrases:
        if sp.lower() in text.lower():
            style_bonus += 1.0
    style_bonus = min(style_bonus, 1.0)

    # Minimum terms gate
    if coverage < cfg.min_terms:
        return -10.0  # hard fail

    total = (
        cfg.w_term_coverage * coverage +
        cfg.w_cooccurrence * co_score +
        cfg.w_pattern_fit * pattern_score +
        cfg.w_style_bonus * style_bonus -
        cfg.w_forbidden_penalty * forbidden_penalty
    )
    return total


# -----------------------------
# Domain-aware speaker
# -----------------------------

class DomainSpecificSpeaker:
    def __init__(self, domain: DomainSpec, cfg: DSSConfig):
        self.domain = domain
        self.cfg = cfg

    def speak(self, prompt: str, seed_terms: Optional[List[str]] = None, n_candidates: int = 12) -> str:
        seed_terms_objs: List[DomainTerm] = []
        if seed_terms:
            for s in seed_terms:
                k = s.lower()
                if k in self.domain.terms:
                    seed_terms_objs.append(self.domain.terms[k])

        # Generate candidates then select by score
        candidates: List[str] = []
        scores: List[float] = []
        for _ in range(n_candidates):
            cand = generate_candidate(self.domain, seed_terms_objs, prompt)
            sc = score_text(self.domain, cand, self.cfg)
            candidates.append(cand)
            scores.append(sc)

        # Softmax over scores to allow exploration
        probs = softmax(scores, temperature=self.cfg.temperature)
        idx = random.choices(range(len(candidates)), weights=probs, k=1)[0]
        return candidates[idx]


# -----------------------------
# Example: Build a concrete domain
# -----------------------------

def build_ai_domain() -> DomainSpec:
    """
    Example domain: ML / deep learning terms.
    Extend by adding more DomainTerm entries and constraints.
    """
    d = DomainSpec(name="ML_DeepLearning")

    # A few terms with rough expectations/patterns
    d.add_term(DomainTerm(
        term="backpropagation",
        co_occurs_with=("gradient", "loss"),
        must_have_phrases=("gradient", "loss"),
        usage_patterns=(r"\bbackpropagation\b.*\bgradient\b", r"\bgradient\b.*\bloss\b"),
    ))
    d.add_term(DomainTerm(
        term="gradient",
        co_occurs_with=("loss",),
        must_have_phrases=("loss",),
        usage_patterns=(r"\bgradient\b.*\bloss\b",),
    ))
    d.add_term(DomainTerm(
        term="loss",
        co_occurs_with=("gradient",),
        must_have_phrases=("gradient",),
        usage_patterns=(r"\bloss\b.*\bgradient\b",),
        forbidden_phrases=("tokenizer",)  # silly example misuse guard
    ))
    d.add_term(DomainTerm(
        term="overfitting",
        co_occurs_with=("regularization", "validation"),
        usage_patterns=(r"\boverfitting\b.*\bregularization\b", r"\boverfitting\b.*\bvalidation\b"),
    ))
    d.add_term(DomainTerm(
        term="regularization",
        co_occurs_with=("overfitting", "validation"),
        usage_patterns=(r"\bregularization\b.*\boverfitting\b",),
    ))
    d.add_term(DomainTerm(
        term="validation",
        co_occurs_with=("overfitting",),
        usage_patterns=(r"\bvalidation\b.*\boverfitting\b",),
    ))
    return d


# -----------------------------
# CLI usage
# -----------------------------

def main():
    random.seed(42)

    domain = build_ai_domain()
    cfg = DSSConfig(domain_name=domain.name, temperature=0.7, min_terms=2)

    speaker = DomainSpecificSpeaker(domain, cfg)

    prompt = "Explain how to reduce generalization error in a neural network."
    print("Prompt:", prompt)
    print("\nDomain-Specific Response:\n")
    print(speaker.speak(prompt, seed_terms=["overfitting", "regularization", "validation"]))


if __name__ == "__main__":
    main()
