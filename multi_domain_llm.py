# multi_domain_llm.py
"""
Concept: An LLM that can speak across multiple "domains" (voices/skills/perspectives)
by routing input through domain-specific modules and then merging their representations.

This is a game-design / quantum-cognition flavored architecture:
- "Domain codes" are learned embeddings.
- Each domain module produces a domain-conditioned latent.
- A router computes mixture weights over domains (soft routing).
- A merger composes the final response using a weighted hyper-latent.
- "Transpilation" into a unified token space is modeled via projections.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import math
import numpy as np


# ----------------------------
# Utilities
# ----------------------------

def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    x = x / max(temperature, 1e-9)
    x = x - np.max(x)
    ex = np.exp(x)
    return ex / (np.sum(ex) + 1e-12)

def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# ----------------------------
# Core "quantum-ish" operators (numerical toy)
# ----------------------------

def quantum_mix(domain_logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """
    Interprets router scores as amplitudes (not true quantum states),
    then normalizes via softmax. This is a toy but captures "superposition routing".
    """
    return softmax(domain_logits, temperature=temperature)

def hyperproject(x: np.ndarray, W: np.ndarray) -> np.ndarray:
    """Projection into a shared "hyper" representation space."""
    return x @ W

def normalize(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    n = np.linalg.norm(v) + eps
    return v / n


# ----------------------------
# Data structures
# ----------------------------

@dataclass
class DomainSpec:
    name: str
    description: str
    # dimensionality of each domain latent
    latent_dim: int


@dataclass
class Turn:
    user_text: str
    desired_domains: Optional[List[str]] = None  # optional constraint
    style_hint: Optional[str] = None              # optional "voice" hint


# ----------------------------
# Domain modules (toy encoders/decoders)
# ----------------------------

class DomainModule:
    """
    Each domain module represents a speaking domain:
    - e.g., "technical", "storyteller", "empathetic counselor", "poet", "game designer"
    In a real implementation, you would have a domain-specific adapter/LoRA/prompting stack.
    Here, we do a minimal numerical simulation.
    """

    def __init__(self, domain: DomainSpec, rng: np.random.Generator):
        self.domain = domain
        # Domain code embedding (like a "basis vector" in hyper space)
        self.domain_code = normalize(rng.normal(size=(domain.latent_dim,)))

        # Domain internal transform
        self.W_in = rng.normal(scale=0.5, size=(domain.latent_dim, domain.latent_dim))
        self.W_out = rng.normal(scale=0.5, size=(domain.latent_dim, domain.latent_dim))

    def encode(self, text_vector: np.ndarray, domain_context: np.ndarray) -> np.ndarray:
        """
        Produce a domain-conditioned latent representation.
        """
        # "Alignment" between text and domain_context
        align = float(text_vector @ domain_context)
        # gated latent
        gate = sigmoid(align)
        # transform text into latent space
        z = hyperproject(text_vector, self.W_in)  # -> domain latent dim (toy)
        z = normalize(z) * (0.25 + 0.75 * gate)
        return z

    def decode(self, latent: np.ndarray) -> str:
        """
        Create a textual response template for that domain.
        In real systems you would use a decoder model.
        """
        # Minimal "voice" rendering
        name = self.domain.name.lower()
        if "technical" in name:
            return f"[Technical] {latent[:3]} | Answer framed with steps and assumptions."
        if "story" in name:
            return f"[Story] {latent[:3]} | A scene unfolds with metaphor and consequence."
        if "empathetic" in name or "counsel" in name:
            return f"[Empathy] {latent[:3]} | Gentle clarity, validation, and next steps."
        if "poet" in name:
            return f"[Poetry] {latent[:3]} | Rhythm, imagery, and precise feeling."
        if "game" in name:
            return f"[Game] {latent[:3]} | Mechanics, numbers, and player-facing intent."
        return f"[{self.domain.name}] {latent[:3]} | Composed response in domain voice."


# ----------------------------
# Router and Merger
# ----------------------------

class DomainRouter:
    """
    Routes input to multiple domains using a learned gating mechanism.
    """

    def __init__(self, domains: List[DomainSpec], shared_dim: int, rng: np.random.Generator):
        self.domains = domains
        self.shared_dim = shared_dim

        # Map from input embedding to router logits for each domain
        self.W_router = rng.normal(scale=0.35, size=(shared_dim, len(domains)))
        self.b = rng.normal(scale=0.05, size=(len(domains),))

        # Optional "style" control
        self.W_style = rng.normal(scale=0.2, size=(shared_dim, shared_dim))

    def route(self, text_vec_shared: np.ndarray, style_vec_shared: Optional[np.ndarray], temperature: float = 1.0) -> np.ndarray:
        x = text_vec_shared.copy()
        if style_vec_shared is not None:
            # soft modulation
            x = normalize(x + 0.35 * (x @ self.W_style))
        logits = x @ self.W_router + self.b
        return quantum_mix(logits, temperature=temperature)

    def constrain(self, weights: np.ndarray, domain_names: List[str], name_to_idx: Dict[str, int]) -> np.ndarray:
        mask = np.zeros_like(weights)
        for dn in domain_names:
            if dn in name_to_idx:
                mask[name_to_idx[dn]] = 1.0
        if mask.sum() < 0.5:
            return weights
        w = weights * mask
        return w / (w.sum() + 1e-12)


class HyperMerger:
    """
    Combines domain latents into a shared "hyper-latent" and then renders a final combined response.
    """

    def __init__(self, domains: List[DomainSpec], shared_dim: int, rng: np.random.Generator):
        self.domains = domains
        self.shared_dim = shared_dim

        # Projections from each domain latent into shared hyper space
        self.W_proj: List[np.ndarray] = [
            rng.normal(scale=0.45, size=(domain.latent_dim, shared_dim))
            for domain in domains
        ]

        # "Fusion" transform in shared hyper space
        self.W_fuse = rng.normal(scale=0.35, size=(shared_dim, shared_dim))

    def merge(self, domain_latents: List[np.ndarray], weights: np.ndarray) -> np.ndarray:
        shared = np.zeros((self.shared_dim,), dtype=float)
        for i, z in enumerate(domain_latents):
            p = hyperproject(z, self.W_proj[i])          # -> shared_dim
            shared += weights[i] * p
        # fuse
        shared = normalize(shared @ self.W_fuse)
        return shared

    def render(self, shared_latent: np.ndarray, domain_texts: List[str], weights: np.ndarray) -> str:
        """
        Creates a combined response by mixing domain texts.
        For toy behavior: select top-k domain voices and stitch with a unified cadence.
        """
        k = min(3, len(domain_texts))
        top_idx = np.argsort(-weights)[:k]
        ordered = top_idx.tolist()

        # cadence line: "unified hyper voice"
        cadence = f"(Unified hyper-latent: {shared_latent[:5]})"
        body = "\n".join(domain_texts[i] for i in ordered)
        return cadence + "\n" + body + "\n[Final synthesis] Coherent answer composed from multiple speaking domains."


# ----------------------------
# Embeddings (toy text to vectors)
# ----------------------------

class ToyTextEmbedder:
    """
    A deterministic-ish text embedding so this file runs standalone.
    Replace with real embeddings (e.g., sentence-transformers) in practice.
    """

    def __init__(self, shared_dim: int, rng_seed: int = 42):
        self.shared_dim = shared_dim
        self.rng = np.random.default_rng(rng_seed)

        # Create a tiny "character hashing" basis
        self.char_basis = self.rng.normal(scale=0.2, size=(256, shared_dim))

    def embed(self, text: str) -> np.ndarray:
        v = np.zeros((self.shared_dim,), dtype=float)
        for i, ch in enumerate(text.encode("utf-8", errors="ignore")):
            v += self.char_basis[ch] * (0.85 ** (i % 7))
        return normalize(v)


# ----------------------------
# The MultiDomainLLM concept model
# ----------------------------

class MultiDomainLLM:
    def __init__(self, domains: List[DomainSpec], shared_dim: int = 32, seed: int = 7):
        self.domains = domains
        self.shared_dim = shared_dim
        self.rng = np.random.default_rng(seed)

        # Modules
        self.modules: List[DomainModule] = [DomainModule(d, self.rng) for d in domains]
        self.router = DomainRouter(domains, shared_dim=shared_dim, rng=self.rng)
        self.merger = HyperMerger(domains, shared_dim=shared_dim, rng=self.rng)

        self.embedder = ToyTextEmbedder(shared_dim=shared_dim, rng_seed=seed + 123)

        self.name_to_idx = {d.name: i for i, d in enumerate(domains)}

    def _style_vector(self, style_hint: Optional[str]) -> Optional[np.ndarray]:
        if not style_hint:
            return None
        # Simple mapping: reuse embedder on style hint
        return self.embedder.embed(style_hint)

    def respond(self, turn: Turn, temperature: float = 0.8) -> Tuple[str, Dict[str, float]]:
        # Embed user text into shared latent
        text_shared = self.embedder.embed(turn.user_text)
        style_shared = self._style_vector(turn.style_hint)

        # Route to domain mixture weights
        weights = self.router.route(text_shared, style_shared, temperature=temperature)
        if turn.desired_domains:
            weights = self.router.constrain(weights, turn.desired_domains, self.name_to_idx)

        # Produce per-domain latents + "domain texts"
        domain_latents: List[np.ndarray] = []
        domain_texts: List[str] = []

        for i, module in enumerate(self.modules):
            # In a real system: domain_context would come from domain embeddings/adapters
            # Here: use domain_code and align with text embedding (projected to latent_dim)
            # First map shared->domain latent dim
            # (toy: just slice/pad)
            if text_shared.shape[0] >= module.domain.latent_dim:
                text_vec_latent = text_shared[:module.domain.latent_dim]
            else:
                pad = np.zeros((module.domain.latent_dim - text_shared.shape[0],), dtype=float)
                text_vec_latent = np.concatenate([text_shared, pad])

            z = module.encode(text_vector=text_vec_latent, domain_context=module.domain_code)
            domain_latents.append(z)
            domain_texts.append(module.decode(z))

        # Merge to final hyper latent
        shared_latent = self.merger.merge(domain_latents, weights)

        # Render final combined response
        final = self.merger.render(shared_latent, domain_texts, weights)

        # Return with routing diagnostics
        routing = {d.name: float(weights[i]) for i, d in enumerate(self.domains)}
        return final, routing


# ----------------------------
# Demo (run this file)
# ----------------------------

def default_domains() -> List[DomainSpec]:
    return [
        DomainSpec(name="Technical", description="Steps, assumptions, constraints, equations.", latent_dim=16),
        DomainSpec(name="Storyteller", description="Narrative framing, metaphor, progression.", latent_dim=16),
        DomainSpec(name="EmpatheticCounsel", description="Validation, calm clarity, actionable empathy.", latent_dim=16),
        DomainSpec(name="Poet", description="Imagery, cadence, precise feeling.", latent_dim=16),
        DomainSpec(name="GameDesigner", description="Mechanics, balance, UX, iteration loops.", latent_dim=16),
    ]


if __name__ == "__main__":
    model = MultiDomainLLM(default_domains(), shared_dim=32, seed=7)

    t = Turn(
        user_text="Design a quest system that feels magical but runs like logic.",
        desired_domains=["Technical", "GameDesigner", "Storyteller"],
        style_hint="clear, elegant, slightly romantic",
    )

    out, diag = model.respond(t, temperature=0.7)
    print(out)
    print("\n[Routing Weights]")
    for k, v in diag.items():
        print(f"  - {k}: {v:.3f}")
