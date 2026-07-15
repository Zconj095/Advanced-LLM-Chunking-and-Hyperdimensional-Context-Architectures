"""
llm_multidomain_reasoning.py

A Python module that models “LLM reasoning across multiple speaking domains” as
a stateful, hyperdimensional, multi-view reasoning graph.

Core idea:
- Each “domain” (e.g., math, code, dialogue, planning) has its own embedding space.
- Reasoning proceeds by iterating through domain views, maintaining a shared latent
  “hyperstate” that is updated via cross-domain consistency operators.
- Outputs are assembled by a decoder that conditions on both the domain and the shared
  hyperstate.

This is game-design / research-prototyping oriented code (not a real LLM).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple


# -----------------------------
# Utilities
# -----------------------------

def stable_hash(s: str) -> int:
    """Deterministic hash for repeatable pseudo-embeddings."""
    h = 2166136261
    for ch in s:
        h ^= ord(ch)
        h *= 16777619
        h &= 0xFFFFFFFF
    return h


def randn(seed: int, n: int) -> List[float]:
    rng = random.Random(seed)
    # Box-Muller
    out = []
    for _ in range(n // 2 + 1):
        u1 = max(rng.random(), 1e-12)
        u2 = rng.random()
        r = math.sqrt(-2.0 * math.log(u1))
        theta = 2 * math.pi * u2
        z0 = r * math.cos(theta)
        z1 = r * math.sin(theta)
        out.extend([z0, z1])
        if len(out) >= n:
            break
    return out[:n]


def l2_norm(v: List[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def add(a: List[float], b: List[float]) -> List[float]:
    return [x + y for x, y in zip(a, b)]


def sub(a: List[float], b: List[float]) -> List[float]:
    return [x - y for x, y in zip(a, b)]


def mul_scalar(a: List[float], s: float) -> List[float]:
    return [x * s for x in a]


def normalize(v: List[float], eps: float = 1e-12) -> List[float]:
    n = l2_norm(v)
    if n < eps:
        return [0.0 for _ in v]
    return [x / n for x in v]


def softmax(xs: List[float], tau: float = 1.0) -> List[float]:
    # numerically stable softmax with temperature tau
    scaled = [x / max(tau, 1e-12) for x in xs]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    s = sum(exps)
    if s <= 0:
        return [1.0 / len(xs) for _ in xs]
    return [e / s for e in exps]


# -----------------------------
# Core Concepts
# -----------------------------

@dataclass
class DomainSpec:
    name: str
    # "speaking manifold": a learned-ish projection basis (here pseudo-random)
    basis_seed: int
    dim: int
    # style/constraints knobs
    verbosity: float = 1.0
    rigor: float = 1.0
    creativity: float = 1.0


class DomainEmbedding:
    """
    Domain-specific embedding model stub.
    Maps text to a vector in that domain's space.
    """
    def __init__(self, dim: int):
        self.dim = dim

    def encode(self, domain: DomainSpec, text: str) -> List[float]:
        seed = stable_hash(f"{domain.name}|{text}") ^ domain.basis_seed
        v = randn(seed, self.dim)
        # Nonlinear squashing to emulate “semantic content”
        v = [math.tanh(x) for x in v]
        return normalize(v)


class Hyperstate:
    """
    Shared hyperdimensional latent that couples all domains.
    Think of it as a "cross-domain reasoning field".
    """
    def __init__(self, dim: int, seed: int):
        self.dim = dim
        self.seed = seed
        self.h = normalize(randn(seed, dim))  # shared latent

    def update(self, contributions: List[Tuple[List[float], float]], damp: float = 0.15) -> None:
        """
        contributions: list of (vector, weight)
        Weighted superposition + damped update.
        """
        # Weighted sum in hyperspace
        acc = [0.0 for _ in range(self.dim)]
        total_w = 0.0
        for v, w in contributions:
            total_w += w
            acc = add(acc, mul_scalar(v, w))
        if total_w <= 0:
            return
        target = normalize(acc)
        # Damped "consistency relaxation"
        self.h = normalize(add(mul_scalar(self.h, (1.0 - damp)), mul_scalar(target, damp)))

    def vector(self) -> List[float]:
        return self.h


class CrossDomainOperator:
    """
    Cross-domain consistency operator:
    transforms a domain-view vector into hyperstate-compatible vector.
    """
    def __init__(self, dim: int):
        self.dim = dim

    def transform(self, domain: DomainSpec, view_vec: List[float], hyper_vec: List[float], gamma: float = 0.6) -> List[float]:
        # "Quantum-like" phase gating:
        # gate = soft alignment between view and hyperstate.
        # Since we don't have complex numbers, we emulate phase with a sin/cos modulation.
        align = dot(normalize(view_vec), normalize(hyper_vec))  # [-1,1]
        phase = math.sin(2.0 * math.pi * (0.5 + 0.5 * align))    # [ -1, 1 ]
        gate = 0.5 + 0.5 * math.tanh(gamma * phase)

        # affine mixing operator
        # T(v) = normalize( gate * v + (1-gate) * hyper_vec )
        mixed = add(mul_scalar(view_vec, gate), mul_scalar(hyper_vec, 1.0 - gate))
        return normalize(mixed)


class MultiDomainReasoner:
    """
    Produces an "assembled reasoning" by:
    - encoding the prompt into domain views
    - updating a shared hyperstate through cross-domain operators
    - decoding outputs per domain then assembling
    """
    def __init__(
        self,
        domains: List[DomainSpec],
        dim: int = 128,
        seed: int = 1337,
        steps: int = 3,
    ):
        self.domains = domains
        self.dim = dim
        self.steps = steps
        self.embedder = DomainEmbedding(dim)
        self.hyper = Hyperstate(dim=dim, seed=seed)
        self.xop = CrossDomainOperator(dim)

        # Trainable-ish readout weights (fixed here)
        self.assem_seed = stable_hash("|".join(d.name for d in domains)) ^ seed

    def _domain_weights(self, prompt: str, hyper_vec: List[float]) -> Dict[str, float]:
        """
        Compute how strongly each domain should participate, using alignment scores.
        """
        scores = []
        for i, d in enumerate(self.domains):
            pv = self.embedder.encode(d, prompt)
            align = dot(normalize(pv), normalize(hyper_vec))  # [-1,1]
            # domain-specific bias + alignment
            bias = (0.25 + 0.75 * d.rigor) * (0.7 + 0.3 * math.sin(0.1 * i + align))
            scores.append(bias * (0.5 + 0.5 * align))

        probs = softmax(scores, tau=0.6)
        return {d.name: p for d, p in zip(self.domains, probs)}

    def _decode_domain(self, domain: DomainSpec, hyper_vec: List[float], prompt: str) -> str:
        """
        Construct a domain-appropriate response stub conditioned on the hyperstate.
        """
        # Use hyper alignment as a "content strength" control
        strength = dot(normalize(hyper_vec), normalize(self.embedder.encode(domain, prompt)))
        strength = 0.5 + 0.5 * strength  # [0,1]

        if domain.name.lower() in ("math", "science", "engineering"):
            # "rigorous" formatting
            approx = 1e-3 + (1 - strength) * 1e-1
            return (
                f"[{domain.name}] Derive structure: define variables; enforce constraints; "
                f"propagate uncertainty (≈{approx:.4f}); verify invariants; conclude."
            )
        if domain.name.lower() in ("code", "programming", "systems"):
            return (
                f"[{domain.name}] Plan algorithm: represent state; apply transforms; iterate {self.steps} steps; "
                f"assemble output with cross-domain consistency gating (strength={strength:.2f})."
            )
        if domain.name.lower() in ("dialogue", "persona", "communication"):
            return (
                f"[{domain.name}] Communicate meaning: acknowledge intent; summarize core relations; "
                f"ask 1 targeted question; keep tone coherent (verbosity={domain.verbosity:.1f})."
            )
        if domain.name.lower() in ("planning", "strategy"):
            return (
                f"[{domain.name}] Strategy layer: identify objectives; split into subtasks; "
                f"assign domain views; reconcile conflicts via hyperstate consistency (s={strength:.2f})."
            )
        # fallback: general
        return (
            f"[{domain.name}] Reason with perspective shift; map concepts into shared hyperstate; "
            f"resolve tensions; output final form (s={strength:.2f})."
        )

    def reason(self, prompt: str) -> Dict[str, object]:
        """
        Returns:
          {
            "hyperstate": vector,
            "domain_participation": {domain: weight},
            "domain_outputs": {domain: text},
            "assembled": final string
          }
        """
        hyper_vec = self.hyper.vector()
        domain_parts = self._domain_weights(prompt, hyper_vec)

        # Iterative hyperstate relaxation across speaking domains
        for t in range(self.steps):
            contributions = []
            for d in self.domains:
                view = self.embedder.encode(d, prompt)

                # Cross-domain coupling uses hyperstate
                transformed = self.xop.transform(d, view_vec=view, hyper_vec=self.hyper.vector())

                # Weights depend on initial participation and a step-dependent anneal
                w = domain_parts[d.name] * (1.0 - 0.15 * t)
                contributions.append((transformed, w))

            self.hyper.update(contributions, damp=0.18)

        # Decode per domain
        final_h = self.hyper.vector()
        domain_outputs: Dict[str, str] = {}
        for d in self.domains:
            domain_outputs[d.name] = self._decode_domain(d, final_h, prompt)

        # Assemble
        # Use hyper alignment to order domains (higher weight earlier).
        ranked = sorted(domain_parts.items(), key=lambda kv: kv[1], reverse=True)
        assembled = "\n".join(domain_outputs[name] for name, _ in ranked)

        return {
            "hyperstate": final_h,
            "domain_participation": domain_parts,
            "domain_outputs": domain_outputs,
            "assembled": assembled,
        }


# -----------------------------
# Example usage (safe stub)
# -----------------------------

def default_domains(dim: int = 128) -> List[DomainSpec]:
    return [
        DomainSpec(name="Planning", basis_seed=11, dim=dim, verbosity=1.0, rigor=0.9, creativity=0.6),
        DomainSpec(name="Math", basis_seed=23, dim=dim, verbosity=0.8, rigor=1.1, creativity=0.4),
        DomainSpec(name="Code", basis_seed=37, dim=dim, verbosity=0.9, rigor=1.0, creativity=0.7),
        DomainSpec(name="Dialogue", basis_seed=41, dim=dim, verbosity=1.2, rigor=0.7, creativity=0.9),
    ]


if __name__ == "__main__":
    prompt = "Design an algorithm that reconciles conflicting explanations across math, code, and conversation."

    domains = default_domains(dim=128)
    reasoner = MultiDomainReasoner(domains=domains, dim=128, seed=2026, steps=4)
    out = reasoner.reason(prompt)

    print("=== Domain Participation ===")
    for k, v in out["domain_participation"].items():
        print(f"{k}: {v:.3f}")

    print("\n=== Assembled Reasoning ===")
    print(out["assembled"])
