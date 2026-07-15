#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Interconnected-Registry LLM Concept
====================================

This file defines a pythonic concept for an LLM where *every word* in the
vocabulary participates in an interlocking registry graph. The “registry”
is a differentiable/programmable structure that can be used to route,
compose, and update token knowledge—so the model behaves as if each word is
a connected node in a distributed memory substrate.

Design goals (game-quantum flavored, but implemented plainly):
  - Every word has a registry entry (node).
  - Nodes connect to other nodes via learnable/programmable rules.
  - Generation uses registry-aware routing + composition.
  - Registries update through attention-like mechanisms.

NOTE:
This is a concept prototype. It is not a full training pipeline for real LLMs.
It is an architectural scaffold that you can extend.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Iterable, Optional
import math
import random

# -----------------------------
# Token / Registry Definitions
# -----------------------------

@dataclass(frozen=True)
class Token:
    text: str
    tid: int


class InterconnectedRegistry:
    """
    Word-level interconnected registry graph.

    Each token id maps to:
      - an embedding vector (learnable in a real system)
      - a set of directed edges to other tokens
      - edge weights representing "interconnected meanings"
    """

    def __init__(
        self,
        vocab: Iterable[str],
        dim: int = 64,
        seed: int = 7,
        init_edge_sparsity: float = 0.07,
    ):
        random.seed(seed)
        self.dim = dim

        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}

        for i, w in enumerate(vocab):
            self.token_to_id[w] = i
            self.id_to_token[i] = w

        self.vocab_size = len(self.token_to_id)
        if self.vocab_size == 0:
            raise ValueError("Vocabulary must contain at least one word.")

        # Registry node vectors (conceptual "word states")
        self.node_vec = [
            self._rand_unit_vec(dim) for _ in range(self.vocab_size)
        ]

        # Adjacency weights: list of dicts (sparse outgoing edges)
        self.adj: List[Dict[int, float]] = [dict() for _ in range(self.vocab_size)]

        # Initialize sparse edges
        for src in range(self.vocab_size):
            for dst in range(self.vocab_size):
                if src == dst:
                    continue
                if random.random() < init_edge_sparsity:
                    # Weight: small positive/negative to allow constructive/destructive routing
                    w = (random.random() * 2 - 1) * 0.25
                    self.adj[src][dst] = w

            # Always ensure at least self loop strength for stability
            # (we treat self-loop separately in routing)
            if not self.adj[src]:
                # guarantee a few edges
                for _ in range(3):
                    dst = random.randrange(self.vocab_size)
                    if dst != src:
                        self.adj[src][dst] = (random.random() * 2 - 1) * 0.25

        # A learnable-ish global temperature for routing sharpness
        self.temperature = 1.2

    def _rand_unit_vec(self, dim: int) -> List[float]:
        v = [random.gauss(0, 1) for _ in range(dim)]
        norm = math.sqrt(sum(x * x for x in v)) + 1e-12
        return [x / norm for x in v]

    def encode_text(self, text: str, unknown_token: str = "<unk>") -> List[int]:
        """
        Tokenizes by whitespace for this concept prototype.
        Unknown words map to <unk> if present; otherwise raise.
        """
        toks = [t.strip() for t in text.split() if t.strip()]
        ids: List[int] = []
        unk_id = self.token_to_id.get(unknown_token)
        for t in toks:
            if t in self.token_to_id:
                ids.append(self.token_to_id[t])
            else:
                if unk_id is None:
                    raise KeyError(f"Word '{t}' not in vocabulary and no <unk> token provided.")
                ids.append(unk_id)
        return ids

    def adjacency_score(self, src: int, dst: int) -> float:
        """Return edge weight from src to dst, with fallback 0."""
        if dst == src:
            # self-echo acts like a stabilizing attractor
            return 0.35
        return self.adj[src].get(dst, 0.0)

    def registry_route(self, active_ids: List[int]) -> List[float]:
        """
        Create a "belief over words" based on registry connectivity.

        For each candidate dst, compute:
          s(dst) = Σ_{src in active} softmax_over_neighbors(src)( score(src,dst) * similarity(src,dst) )

        similarity is a dot product of node vectors.
        """
        # Precompute similarity between active nodes and all nodes (conceptual)
        # For efficiency in real systems, you'd batch/accelerate.
        active_vecs = [(tid, self.node_vec[tid]) for tid in active_ids]

        # Candidate scores
        scores = [0.0 for _ in range(self.vocab_size)]

        for src, src_vec in active_vecs:
            # Build neighbor set union: outgoing edges + self
            neighbors = set(self.adj[src].keys())
            neighbors.add(src)
            if not neighbors:
                continue

            # Compute raw logits for each neighbor candidate
            logits = []
            nbr_list = list(neighbors)
            for dst in nbr_list:
                edge = self.adjacency_score(src, dst)
                # Similarity term binds meaning to registry connectivity
                sim = sum(src_vec[i] * self.node_vec[dst][i] for i in range(self.dim))
                # Combine
                logits.append(self.temperature * (edge + 0.6 * sim))

            # Softmax over neighbors for routing probability
            max_logit = max(logits)
            exps = [math.exp(l - max_logit) for l in logits]
            denom = sum(exps) + 1e-12
            probs = [e / denom for e in exps]

            # Apply routing mass to scores
            for dst, p in zip(nbr_list, probs):
                # Edge-bound contribution
                edge = self.adjacency_score(src, dst)
                scores[dst] += p * (edge + 1.0)  # small lift to encourage connected continuation

        # Squash with logit-like nonlinearity (conceptual)
        # Softmax final belief distribution
        m = max(scores)
        exps = [math.exp((s - m) * 1.1) for s in scores]
        denom = sum(exps) + 1e-12
        belief = [e / denom for e in exps]
        return belief

    def compose_state(self, active_ids: List[int]) -> List[float]:
        """
        Compose an active "context state" from node vectors via registry-route mixing.

        state = normalized Σ_{dst} belief(dst) * node_vec(dst)
        """
        belief = self.registry_route(active_ids)
        state = [0.0 for _ in range(self.dim)]
        for dst in range(self.vocab_size):
            b = belief[dst]
            vec = self.node_vec[dst]
            for i in range(self.dim):
                state[i] += b * vec[i]

        # normalize
        norm = math.sqrt(sum(x * x for x in state)) + 1e-12
        return [x / norm for x in state]

    def registry_update(self, active_ids: List[int], lr: float = 0.05, steps: int = 1):
        """
        Conceptual registry learning:
          - pull vectors of active tokens toward composed state
          - strengthen edges among co-active tokens

        This is a toy update rule to demonstrate interconnection.
        """
        for _ in range(steps):
            state = self.compose_state(active_ids)

            # Update node vectors
            for tid in set(active_ids):
                v = self.node_vec[tid]
                # gradient-like pull toward composed state
                new_v = [v[i] * (1 - lr) + state[i] * lr for i in range(self.dim)]
                norm = math.sqrt(sum(x * x for x in new_v)) + 1e-12
                self.node_vec[tid] = [x / norm for x in new_v]

            # Strengthen edges from active tokens to other active tokens
            # (keeps sparsity by adding only small number of links)
            active_set = list(set(active_ids))
            for src in active_set:
                if src not in range(self.vocab_size):
                    continue
                for dst in active_set:
                    if dst == src:
                        continue
                    if random.random() < 0.7:
                        # add or reinforce
                        cur = self.adj[src].get(dst, 0.0)
                        self.adj[src][dst] = cur + lr * 0.4

            # Optional: decay weak edges to preserve sparse structure
            for src in range(self.vocab_size):
                to_delete = []
                for dst, w in self.adj[src].items():
                    # soft decay
                    nw = w * (1 - lr * 0.2)
                    if abs(nw) < 1e-4:
                        to_delete.append(dst)
                    else:
                        self.adj[src][dst] = nw
                for dst in to_delete:
                    del self.adj[src][dst]


# -----------------------------
# LLM-like Generator (Concept)
# -----------------------------

class RegistryLLM:
    """
    A minimal “LLM utilizing every word as interconnected registries” generator.

    - Keeps a registry graph of word states.
    - For each generation step, routes using the current active context tokens.
    - Samples next token from registry belief distribution.
    - Optionally performs registry update to entangle context with word nodes.
    """

    def __init__(
        self,
        vocab: Iterable[str],
        dim: int = 64,
        seed: int = 7,
        unknown_token: str = "<unk>",
        update_on_generate: bool = True,
    ):
        self.unknown_token = unknown_token
        vocab = list(vocab)

        if unknown_token not in vocab:
            vocab = [unknown_token] + vocab

        self.registry = InterconnectedRegistry(vocab=vocab, dim=dim, seed=seed)
        self.update_on_generate = update_on_generate

    def generate(
        self,
        prompt: str,
        max_new_tokens: int = 32,
        top_k: int = 8,
        temperature: float = 1.0,
        rng_seed: Optional[int] = None,
    ) -> str:
        rng = random.Random(rng_seed)
        ids = self.registry.encode_text(prompt, unknown_token=self.unknown_token)

        # Optionally update registry with the prompt to "bind" meanings
        if self.update_on_generate and ids:
            self.registry.registry_update(ids, lr=0.02, steps=1)

        out_ids = list(ids)

        for _ in range(max_new_tokens):
            belief = self.registry.registry_route(out_ids[-10:])  # active window
            # Temperature scaling
            belief = [b ** (1.0 / max(1e-6, temperature)) for b in belief]
            s = sum(belief) + 1e-12
            belief = [b / s for b in belief]

            # Top-k sampling
            ranked = sorted(range(len(belief)), key=lambda i: belief[i], reverse=True)
            k = min(top_k, len(ranked))
            cand = ranked[:k]
            weights = [belief[i] for i in cand]

            # Normalize cand weights
            ws = sum(weights) + 1e-12
            weights = [w / ws for w in weights]

            r = rng.random()
            cum = 0.0
            pick = cand[-1]
            for i, w in zip(cand, weights):
                cum += w
                if r <= cum:
                    pick = i
                    break

            out_ids.append(pick)

            if self.update_on_generate:
                # tiny online entanglement: active window updates registry
                window = out_ids[-8:]
                self.registry.registry_update(window, lr=0.01, steps=1)

        # Decode
        return " ".join(self.registry.id_to_token[i] for i in out_ids)

    def introspect(self, word: str, k: int = 10) -> List[Tuple[str, float]]:
        """Show strongest registry neighbors for a given word."""
        tid = self.registry.token_to_id.get(word)
        if tid is None:
            raise KeyError(f"Word '{word}' not in vocabulary.")
        items = list(self.registry.adj[tid].items())
        items.sort(key=lambda x: abs(x[1]), reverse=True)
        items = items[:k]
        return [(self.registry.id_to_token[dst], w) for dst, w in items]


# -----------------------------
# Example usage / quick smoke test
# -----------------------------

if __name__ == "__main__":
    # Minimal vocabulary. In a real system, you'd have a huge vocab.
    # Here we include every word as nodes in the registry graph.
    vocab = [
        "i", "want", "to", "learn", "quantum", "hyperdimensional",
        "words", "registry", "interconnected", "meaning", "route", "compose",
        "context", "state", "memory", "graph", "next", "token", "<unk>"
    ]

    model = RegistryLLM(vocab=vocab, dim=48, seed=3, update_on_generate=True)

    prompt = "i want to learn quantum words"
    print("PROMPT:", prompt)
    print("OUTPUT:", model.generate(prompt, max_new_tokens=24, top_k=8, temperature=0.95, rng_seed=1))

    # Introspect a token's registry adjacency
    print("\nNeighbors for 'quantum':")
    for w, score in model.introspect("quantum", k=8):
        print(f"  {w:>22}  {score:+.4f}")
