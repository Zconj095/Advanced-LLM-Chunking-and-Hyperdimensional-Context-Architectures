# quantum_timeline_llm.py
"""
Concept: An LLM that "learns, understands, and reasons" across multiple timelines
— both individually (per-timeline cognition) and when entangled together
(across-timeline joint reasoning).

This file is a *simulation framework*:
- It represents each timeline as its own cognitive state (beliefs/latent features).
- It applies "learning" updates within a timeline.
- It performs "understanding" via compressive latent alignment.
- It performs "reasoning" via a lightweight differentiable planner/graph.
- It can also run an "entanglement step" where cross-timeline attention
  couples representations and produces joint outputs.

No magical behavior: everything is implemented as math/optimization dynamics.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional

import numpy as np


# ----------------------------- Utilities -----------------------------

def softmax(x: np.ndarray, axis: int = -1, temperature: float = 1.0) -> np.ndarray:
    x = x / max(1e-9, temperature)
    x = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(x)
    return ex / (np.sum(ex, axis=axis, keepdims=True) + 1e-12)


def layer_norm(x: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    mu = np.mean(x, axis=-1, keepdims=True)
    var = np.var(x, axis=-1, keepdims=True)
    return (x - mu) / np.sqrt(var + eps)


def cosine_similarity(a: np.ndarray, b: np.ndarray, eps: float = 1e-9) -> float:
    na = np.linalg.norm(a) + eps
    nb = np.linalg.norm(b) + eps
    return float(np.dot(a, b) / (na * nb))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# ----------------------------- Core Types -----------------------------

@dataclass
class TimelineCognition:
    """
    Each timeline has:
    - latent state z: internal "understanding representation"
    - belief vector b: current epistemic belief distribution
    - memory: a list of prior exemplars (for learning/reasoning)
    """
    name: str
    dim_z: int
    dim_b: int
    dim_v: int  # value/feature embedding size

    z: np.ndarray = field(default_factory=lambda: np.random.randn(16) * 0.01)  # will be resized
    b: np.ndarray = field(default_factory=lambda: np.random.randn(8) * 0.01)    # will be resized

    memory: List[Dict[str, np.ndarray]] = field(default_factory=list)

    def __post_init__(self):
        self.z = np.random.randn(self.dim_z) * 0.01
        self.b = np.random.randn(self.dim_b) * 0.01

    def learn_update(self, x: np.ndarray, lr: float = 0.05, decay: float = 0.001):
        """
        Learning across that timeline:
        - x is a feature embedding for a "prompt/observation"
        - Update z and b with a stable, regularized rule.
        """
        # Hebbian-ish compressed update
        # z <- z + lr * (U x) * (confidence) - decay*z
        # b <- b + lr * (W z) - decay*b
        U = np.random.randn(self.dim_z, len(x)) * 0.02
        W = np.random.randn(self.dim_b, self.dim_z) * 0.02

        h = U @ x
        confidence = sigmoid(np.mean(h))  # scalar confidence proxy

        self.z = self.z + lr * (h * confidence) - decay * self.z
        self.b = self.b + lr * (W @ self.z) - decay * self.b
        self.z = layer_norm(self.z)
        self.b = layer_norm(self.b)

    def understand(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Understanding step:
        Align input x to latent space z and form:
        - a latent concept vector c
        - an "attention-like" alignment distribution over memory slots
        """
        # compress x into latent concept direction
        A = np.random.randn(self.dim_z, len(x)) * 0.02
        c = layer_norm(A @ x)

        # memory alignment: compute scores with stored exemplars
        if len(self.memory) == 0:
            return c, np.array([1.0])

        keys = np.stack([m["k"] for m in self.memory], axis=0)  # [M, dim_z]
        scores = np.array([cosine_similarity(c, keys[i]) for i in range(len(self.memory))])
        attn = softmax(scores, temperature=0.7)
        return c, attn

    def reason(self, c: np.ndarray, attn: np.ndarray, steps: int = 3) -> np.ndarray:
        """
        Reasoning step:
        Create a tiny differentiable "planner" operating in latent space.
        - Start from z
        - Iteratively update state using memory-weighted "edges"
        """
        state = self.z.copy()

        if len(self.memory) == 0:
            # fallback: simple self-consistent reasoning
            for _ in range(steps):
                gate = sigmoid(np.dot(state, c))
                state = layer_norm(state + gate * c - 0.01 * state)
            return state

        # memory values are "v": semantic consequences / action effects
        V = np.stack([m["v"] for m in self.memory], axis=0)  # [M, dim_v]
        K = np.stack([m["k"] for m in self.memory], axis=0)  # [M, dim_z]

        # project c and state into dim_v
        P = np.random.randn(self.dim_v, self.dim_z) * 0.02
        state_v = P @ state

        # iterative refinement
        for _ in range(steps):
            # cross-attend to memory using attn but with a self-consistency score
            # s_i = cos(state_v, V_i) then mix with attn
            s = np.array([cosine_similarity(state_v, V[i]) for i in range(len(self.memory))])
            mixed = softmax(np.log(attn + 1e-9) + s, temperature=0.8)

            # "graph transition": weighted sum of V effects, mapped back to z-space
            effect_v = mixed @ V  # [dim_v]
            Q = np.random.randn(self.dim_z, self.dim_v) * 0.02
            effect_z = Q @ effect_v

            # gated update
            gate = sigmoid(np.dot(state, c))
            state = layer_norm(state + gate * effect_z + (1.0 - gate) * c - 0.01 * state)

            state_v = P @ state

        return state

    def store(self, x: np.ndarray):
        """
        Store exemplar to enable understanding/reasoning via memory attention.
        """
        # key/value projections (fixed random for simulation)
        k_proj = np.random.randn(self.dim_z, len(x)) * 0.02
        v_proj = np.random.randn(self.dim_v, len(x)) * 0.02

        k = layer_norm(k_proj @ x)
        v = v_proj @ x
        self.memory.append({"k": k, "v": v})

        # cap memory
        if len(self.memory) > 64:
            self.memory = self.memory[-64:]


# ----------------------------- Timeline System -----------------------------

@dataclass
class TimelineSystem:
    """
    Multiple timelines:
    - each has its own cognition module
    - may be coupled via "entanglement" attention coupling
    """
    n_timelines: int
    dim_z: int = 32
    dim_b: int = 16
    dim_v: int = 24
    entanglement_strength: float = 0.35
    temperature: float = 0.8

    timelines: List[TimelineCognition] = field(init=False)

    # coupling parameters (fixed random for simulation)
    def __post_init__(self):
        self.timelines = [
            TimelineCognition(
                name=f"T{i}",
                dim_z=self.dim_z,
                dim_b=self.dim_b,
                dim_v=self.dim_v,
            )
            for i in range(self.n_timelines)
        ]

    def encode_prompt(self, prompt: str, dim: int) -> np.ndarray:
        """
        Simple deterministic text->vector encoder (toy).
        """
        rng = random.Random(hash(prompt) & 0xffffffff)
        v = np.array([rng.uniform(-1, 1) for _ in range(dim)], dtype=np.float64)
        return v / (np.linalg.norm(v) + 1e-12)

    def individual_forward(self, timeline_idx: int, x: np.ndarray) -> Dict[str, np.ndarray]:
        t = self.timelines[timeline_idx]
        c, attn = t.understand(x)
        r = t.reason(c, attn)
        return {"c": c, "attn": attn, "r": r}

    def entangle_step(self, reps: List[np.ndarray]) -> List[np.ndarray]:
        """
        Cross-timeline coupling.
        - reps: list of latent reasoning representations r_i (dim_z)
        - produce coupled reps r'_i using attention over other timelines
        """
        # attention weights via pairwise cosine similarities
        R = np.stack(reps, axis=0)  # [N, dim_z]
        N = R.shape[0]
        sim = np.zeros((N, N), dtype=np.float64)
        for i in range(N):
            for j in range(N):
                sim[i, j] = cosine_similarity(R[i], R[j])

        # entanglement attention: w_ij based on similarity
        # mix with a temperature-controlled softmax
        w = softmax(sim, axis=1, temperature=self.temperature)  # [N, N]

        # update rule: r'_i = (1-λ) r_i + λ * Σ_j w_ij r_j
        lam = self.entanglement_strength
        R_prime = (1.0 - lam) * R + lam * (w @ R)

        # normalize
        R_prime = np.stack([layer_norm(R_prime[i]) for i in range(N)], axis=0)
        return [R_prime[i] for i in range(N)]

    def joint_forward(self, x: np.ndarray) -> Dict[str, np.ndarray]:
        """
        Run understanding+reasoning in each timeline, then entangle them once.
        Returns:
        - per-timeline coupled representations
        - a joint "merged" representation
        """
        per = []
        for i in range(self.n_timelines):
            out = self.individual_forward(i, x)
            per.append(out["r"])

        coupled = self.entangle_step(per)

        # joint merge: weighted by "self-belief" proxy (normed similarity to average)
        avg = np.mean(np.stack(coupled, axis=0), axis=0)
        weights = np.array([max(1e-9, 1.0 + cosine_similarity(c, avg)) for c in coupled])
        weights = weights / (np.sum(weights) + 1e-12)

        joint = layer_norm(np.sum([weights[i] * coupled[i] for i in range(self.n_timelines)], axis=0))

        return {"coupled": np.stack(coupled, axis=0), "joint": joint}

    def train_step(self, prompt: str, learn: bool = True, joint: bool = True):
        """
        One training iteration:
        - encode x
        - store exemplar into each timeline
        - optionally learn in each timeline
        - forward (individual or joint) to produce a latent target-ish signal
        """
        x = self.encode_prompt(prompt, dim=24)

        # store
        for t in self.timelines:
            t.store(x)

        # local learning update
        if learn:
            for t in self.timelines:
                t.learn_update(x, lr=0.06, decay=0.002)

        # forward
        if joint:
            return self.joint_forward(x)
        else:
            return self.individual_forward(0, x)  # just for illustration


# ----------------------------- Example Usage -----------------------------

def demo():
    sys = TimelineSystem(n_timelines=4, entanglement_strength=0.45)

    prompts = [
        "a decision tree that must converge under uncertainty",
        "a map of constraints and a hidden invariant",
        "a paradox resolved by consistent rewrites",
    ]

    for p in prompts:
        out = sys.train_step(p, learn=True, joint=True)
        print(f"\nPROMPT: {p}")
        print("Joint latent (first 8 dims):", out["joint"][:8])
        print("Coupled shapes:", out["coupled"].shape)

    # Compare individual vs joint effect magnitude
    x = sys.encode_prompt("temporal coherence of beliefs", dim=24)
    ind0 = sys.individual_forward(0, x)["r"]
    joint = sys.joint_forward(x)["joint"]
    print("\nCosine(individual T0, joint):", cosine_similarity(ind0, joint))


if __name__ == "__main__":
    demo()
