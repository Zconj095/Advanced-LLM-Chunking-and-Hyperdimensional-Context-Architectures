# llm_time_diffusion_accumulation.py
"""
Concept: "Time-Pass Accumulation" for an LLM that "accumulates understanding"
from stored knowledge without using/retrieving it explicitly.

Idea:
- We assume the model has an "embedding state" that already contains encoded
  knowledge (persistent memory).
- Instead of retrieving tokens and cross-attending to them, we let the
  model's *own latent state* evolve over simulated time steps.
- The embedding acts like a coupled reservoir; the latent state drifts toward
  attractors corresponding to the stored knowledge—without explicit access.
- This is NOT real-world magic; it's a game/ML-inspired toy model: we mimic
  latent dynamics with differentiable operators.

Output:
- A Python file implementing a runnable toy simulation:
  (1) Store knowledge as vectors in an "embedding memory".
  (2) Initialize an "LLM latent" with noise.
  (3) Evolve latent for T steps using a coupled dynamical system that is
      influenced by the stored embedding (but not by explicit retrieval).
  (4) Measure "understanding" via similarity to a hidden target concept.

You can adapt this to your environment (real LLM embeddings, diffusion-like
dynamics, neural ODEs, etc.).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Tuple

import numpy as np


# -----------------------------
# Utilities
# -----------------------------
def l2_normalize(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / (n + eps)


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-9) -> float:
    a = a.reshape(-1)
    b = b.reshape(-1)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + eps))


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(x)
    return ex / (np.sum(ex, axis=axis, keepdims=True) + 1e-12)


# -----------------------------
# Core Concept: Time-Pass Drift
# -----------------------------
@dataclass
class EmbeddingMemory:
    """
    Persistent embedding "holder" containing knowledge.

    In this toy design, the LLM does not retrieve knowledge.
    Instead, the latent state is coupled to this memory embedding
    via a dynamical term that depends on similarity to memory.
    """
    memory_vectors: np.ndarray  # shape: [K, D]
    readout_scale: float = 0.35  # coupling strength (how much latent drifts)

    @property
    def K(self) -> int:
        return int(self.memory_vectors.shape[0])

    @property
    def D(self) -> int:
        return int(self.memory_vectors.shape[1])

    def coupled_force(self, latent: np.ndarray, temperature: float = 0.5) -> np.ndarray:
        """
        Compute a "force" on latent based on its relationship to memory vectors.

        We do not explicitly "use knowledge" as tokens.
        We only read out alignment signals from the embedding reservoir.
        """
        # latent: [D]
        mem = self.memory_vectors  # [K, D]
        latent_n = l2_normalize(latent)
        mem_n = l2_normalize(mem)

        # Similarity scores: [K]
        sims = mem_n @ latent_n
        weights = softmax(sims / max(temperature, 1e-6), axis=0)  # [K]
        # Weighted memory attractor direction: [D]
        attractor = weights @ mem  # [D]
        # Force pushing latent toward attractor (but in a "coupled reservoir" manner)
        return self.readout_scale * (attractor - latent)


@dataclass
class TimeDiffusionUnderstander:
    """
    Simulates an "LLM latent" evolving over time steps while
    being coupled to a knowledge embedding reservoir.

    This approximates the metaphor:
    "Let time pass; the model holds the embedding and slowly
     its latent state becomes aligned/understanding emerges."
    """
    dim: int
    noise_scale: float = 0.03
    drift_scale: float = 0.12
    nonlinearity_strength: float = 0.6
    dt: float = 1.0

    def latent_dynamics(
        self,
        latent: np.ndarray,
        memory: EmbeddingMemory,
        t: int,
        temperature: float = 0.6,
        seed: int | None = None,
    ) -> np.ndarray:
        """
        One time step update:
        latent_{t+1} = latent_t + dt * (drift + memory_force + nonlinear + noise)

        drift: gentle self-organizing dynamics toward stable manifold (toy)
        memory_force: "coupled" influence from stored embedding
        nonlinear: saturating nonlinearity like tanh
        """
        if seed is not None:
            rng = np.random.default_rng(seed + t)
        else:
            rng = np.random.default_rng()

        # Normalize latent to keep it bounded
        latent_n = l2_normalize(latent)

        # Self drift: pull toward a smooth attractor (toy: using tanh)
        drift = -self.drift_scale * latent_n
        nonlinear = self.nonlinearity_strength * np.tanh(latent)

        # Memory coupled term (no explicit retrieval, only coupling)
        mem_force = memory.coupled_force(latent_n, temperature=temperature)

        # Noise term: time passing adds exploration (not retrieval)
        noise = self.noise_scale * rng.normal(size=(self.dim,))

        # Update in original space
        update = self.dt * (drift + nonlinear + mem_force) + math.sqrt(self.dt) * noise
        new_latent = latent + update
        return new_latent

    def run(
        self,
        memory: EmbeddingMemory,
        initial_latent: np.ndarray,
        T: int = 100,
        temperature_schedule: Tuple[float, float] = (0.9, 0.2),
        track_every: int = 5,
        seed: int = 0,
    ) -> Tuple[np.ndarray, List[Tuple[int, np.ndarray]]]:
        """
        Evolve latent for T time steps.
        Returns:
          final_latent
          history: list of (t, latent_copy) snapshots
        """
        latent = initial_latent.astype(np.float64).copy()
        history: List[Tuple[int, np.ndarray]] = []

        t0, t1 = temperature_schedule
        for t in range(T):
            # Anneal temperature: initially broader coupling, later more "settled"
            alpha = t / max(T - 1, 1)
            temperature = (1 - alpha) * t0 + alpha * t1

            latent = self.latent_dynamics(
                latent=latent,
                memory=memory,
                t=t,
                temperature=temperature,
                seed=seed,
            )

            if t % track_every == 0 or t == T - 1:
                history.append((t, latent.copy()))
        return latent, history


# -----------------------------
# "Understanding" metric (toy)
# -----------------------------
def understanding_score(latent: np.ndarray, target_concept: np.ndarray) -> float:
    """
    In a real system, you'd measure loss/perplexity or task metrics.
    Here we approximate "understanding" as latent alignment to a target concept vector.
    """
    return cosine_similarity(l2_normalize(latent), l2_normalize(target_concept))


# -----------------------------
# Demo / runnable script
# -----------------------------
def demo(
    seed: int = 7,
    K: int = 32,          # number of stored knowledge embeddings
    D: int = 128,         # embedding dimension
    T: int = 120,         # time steps for accumulation
) -> None:
    rng = np.random.default_rng(seed)

    # Create a synthetic "stored knowledge reservoir"
    memory_vectors = l2_normalize(rng.normal(size=(K, D)))  # [K, D]
    memory = EmbeddingMemory(memory_vectors=memory_vectors, readout_scale=0.55)

    # Hidden target concept vector (what we want the latent to align with)
    target = l2_normalize(rng.normal(size=(D,)))

    # Initialize latent with noise (LLM latent that "holds" embedding)
    initial_latent = rng.normal(size=(D,))
    initial_latent = l2_normalize(initial_latent)

    # Run time accumulation
    model = TimeDiffusionUnderstander(dim=D, noise_scale=0.04, drift_scale=0.09, nonlinearity_strength=0.5, dt=1.0)
    final_latent, history = model.run(
        memory=memory,
        initial_latent=initial_latent,
        T=T,
        temperature_schedule=(1.0, 0.18),
        track_every=10,
        seed=seed,
    )

    # Report understanding progression
    print("=== Time-Pass Accumulation Demo (toy) ===")
    print(f"K memory vectors: {K}, dim: {D}, time steps: {T}")
    print(f"Initial understanding: {understanding_score(history[0][1], target):.4f}")
    for (t, lat) in history:
        sc = understanding_score(lat, target)
        print(f"t={t:3d}  understanding={sc:.4f}")
    print(f"Final understanding: {understanding_score(final_latent, target):.4f}")


if __name__ == "__main__":
    demo()
