"""
quant_embed_llm.py

A game-design / research-flavored Python prototype that models an “LLM with
multiple embeddings” that can:

- Read context in chunks ("per-embedding windows") with an initial size of 1,000,000.
- Increase the per-embedding window bound starting from the first embedding.
- Allow embeddings to be added (and/or increased infinitesimally in a limit)
  while respecting a physical storage constraint.
- Ensure that adding embeddings increases the total available context window
  (in a “more embeddings => more combined readable context” sense).

This is a conceptual simulation (not a real transformer attention system).
It uses a hyper-parameterized, storage-bounded budgeting model.
"""

from __future__ import annotations
from dataclasses import dataclass
import math
from typing import Callable, List, Tuple


# -----------------------------
# Core modeling primitives
# -----------------------------

@dataclass
class PhysicalStorageBudget:
    """
    Storage model:
      - Total bytes available for storing embeddings.
      - Each embedding consumes `bytes_per_embedding` scaled by its size.
    """
    total_bytes: float  # e.g., 1e12
    bytes_per_token_embedding: float  # e.g., proportional cost for storing one "token embedding cell"
    overhead_bytes_per_embedding: float = 0.0

    def can_allocate(self, required_bytes: float) -> bool:
        return required_bytes <= self.total_bytes

    def clamp_bytes(self, used_bytes: float) -> float:
        return min(max(used_bytes, 0.0), self.total_bytes)


@dataclass
class EmbeddingSpec:
    """
    An embedding instance that covers a context window.

    We treat "embedding size" as proportional to how many token positions it stores.
    - window_tokens: how many token positions this embedding can index.
    """
    embedding_id: int
    window_tokens: float  # may be fractional to support infinitesimal growth modeling


@dataclass
class MultiEmbeddingLLMModel:
    """
    Model of:
      - N embeddings
      - Each has a context window
      - Total context window = sum(window_tokens)
      - Window growth is bound-incremental starting from embedding 0
      - Number of embeddings can be increased until storage is exhausted

    The user request:
      "read a context window of 1 million per embedding while being able to increase it
       1 million per embedding bound to the first embedding and can increase embeddings infinitesimally
       while limited to physical storage size and all embeddings added increases the total context window
       per million per embedding bound and added"

    We implement:
      - base_window = 1_000_000 tokens per embedding at creation
      - growth "per embedding bound" tied to embedding 0:
          window_i = base_window + growth_total * g(i)
        where growth_total grows with how many bytes we allocate, but is anchored at i=0.
      - infinitesimal increase: we allow fractional window_tokens for each embedding.
      - Adding embeddings increases total context window until storage limit.
    """

    storage: PhysicalStorageBudget
    base_window_tokens: float = 1_000_000.0
    # How aggressively embedding 0 receives extra window from global growth.
    # g(0)=1, g(i>0) decays; can be adjusted to mimic "bound to first embedding".
    bound_decay: float = 0.35

    # Optional: total "growth budget" factor: global scale for how extra window is distributed.
    # This is a conceptual knob.
    global_growth_scale: float = 1.0

    def per_embedding_bytes(self, window_tokens: float) -> float:
        """
        Bytes needed to store an embedding of window_tokens.
        """
        return self.storage.overhead_bytes_per_embedding + (window_tokens * self.storage.bytes_per_token_embedding)

    def distribution_factor(self, i: int) -> float:
        """
        Anchor extra capacity to embedding 0:
          extra_share(i) = exp(-bound_decay * i)
        """
        return math.exp(-self.bound_decay * i)

    def allocate(self, n_embeddings: int, extra_growth_tokens: float) -> Tuple[List[EmbeddingSpec], float, float]:
        """
        Allocate N embeddings with:
          - base_window_tokens each
          - plus extra_growth_tokens distributed according to bound-to-first rule.

        total_context_window = N*base + sum_i(extra_i)
        where extra_i = extra_growth_tokens * distribution_factor(i)/Z
        and Z normalizes the distribution.

        Returns:
          embeddings, used_bytes, total_context_window
        """
        if n_embeddings <= 0:
            return [], 0.0, 0.0

        # Normalize distribution so all extra_growth_tokens are used.
        weights = [self.distribution_factor(i) for i in range(n_embeddings)]
        Z = sum(weights) if sum(weights) > 0 else 1.0
        extras = [extra_growth_tokens * (w / Z) for w in weights]

        embeddings: List[EmbeddingSpec] = []
        total_context = 0.0
        used_bytes = 0.0

        for i in range(n_embeddings):
            window = self.base_window_tokens + extras[i]
            # Allow infinitesimal fractional windows by keeping float windows.
            window = max(window, 0.0)

            req = self.per_embedding_bytes(window)
            used_bytes += req
            total_context += window

            embeddings.append(EmbeddingSpec(embedding_id=i, window_tokens=window))

        return embeddings, used_bytes, total_context

    def max_embeddings_under_storage(self, extra_growth_tokens: float = 0.0) -> Tuple[int, float, float]:
        """
        Find maximal integer N such that allocation fits storage.
        Uses incremental search (simple, but good for conceptual prototype).
        """
        n = 0
        best_context = 0.0
        used_bytes = 0.0

        while True:
            trial_n = n + 1
            _, trial_bytes, trial_context = self.allocate(trial_n, extra_growth_tokens=extra_growth_tokens)

            if trial_bytes <= self.storage.total_bytes:
                n = trial_n
                used_bytes = trial_bytes
                best_context = trial_context
            else:
                break

        return n, used_bytes, best_context

    def search_optimal(self,
                        max_extra_growth_tokens: float,
                        steps: int = 64) -> Tuple[List[EmbeddingSpec], float, float, float]:
        """
        Sweep extra_growth_tokens (conceptually "increase 1M per embedding bound to the first")
        and select the best total context under storage.

        extra_growth_tokens here is a global "extra" pool distributed anchored to embedding 0.
        """
        best = ([], 0.0, 0.0, -1.0)  # embeddings, used_bytes, total_context, extra_growth_tokens
        if max_extra_growth_tokens < 0:
            raise ValueError("max_extra_growth_tokens must be >= 0")

        for s in range(steps + 1):
            eg = max_extra_growth_tokens * (s / steps)
            # Determine max N for this eg:
            n, used, context = self.max_embeddings_under_storage(extra_growth_tokens=eg)
            # allocate again to return embeddings
            embeddings, used2, context2 = self.allocate(n, extra_growth_tokens=eg)

            # Choose max context
            if context2 > best[2]:
                best = (embeddings, used2, context2, eg)

        return best

    def infinitesimal_increase(self,
                               target_total_bytes_utilization: float = 0.999,
                               min_n: int = 1,
                               max_n: int = 1000) -> Tuple[List[EmbeddingSpec], float, float]:
        """
        Treat embeddings/and their window tokens as continuously scalable (infinitesimal growth)
        by solving for N that fits, then allocating fractional extra_growth.

        This is still a conceptual model:
          - we pick an integer N close to the best fit
          - then compute how much extra_growth_tokens can be added continuously
            without exceeding storage.

        Returns: embeddings, used_bytes, total_context_window
        """
        if not (0 < target_total_bytes_utilization <= 1.0):
            raise ValueError("target_total_bytes_utilization must be in (0,1].")

        # Pick N maximizing context; then fill remaining bytes by adjusting extra_growth continuously.
        best = ([], 0.0, 0.0, -1.0, 0)  # embeddings, used, context, n, extra_growth
        for n in range(min_n, min(max_n, 10_000) + 1):
            # Check base only feasibility
            embeddings0, bytes0, context0 = self.allocate(n, extra_growth_tokens=0.0)
            if bytes0 > self.storage.total_bytes:
                break

            # Remaining bytes we can spend as "extra_growth_tokens"
            remaining = self.storage.total_bytes * target_total_bytes_utilization - bytes0
            if remaining <= 0:
                if context0 > best[2]:
                    best = (embeddings0, bytes0, context0, n, 0.0)
                continue

            # We need a mapping: adding extra_growth_tokens increases each embedding window,
            # which increases bytes linearly with window_tokens.
            # Since bytes per embedding is linear in window_tokens, total bytes linear in extra_growth.
            # For a fixed n, each embedding window = base + extras_i,
            # extras_i sums to extra_growth_tokens exactly, so total_context increases by extra_growth_tokens.
            #
            # Therefore total bytes increases by:
            #   extra_growth_tokens * bytes_per_token_embedding
            # plus *no* additional overhead beyond the initial embedding count.
            #
            # (Overhead is per embedding and already included in bytes0.)
            #
            # So:
            #   max_extra_growth = remaining / bytes_per_token_embedding
            bpt = self.storage.bytes_per_token_embedding
            if bpt <= 0:
                raise ValueError("bytes_per_token_embedding must be > 0 for meaningful scaling.")

            max_eg = remaining / bpt
            embeddings, used_bytes, context = self.allocate(n, extra_growth_tokens=max_eg)

            if context > best[2]:
                best = (embeddings, used_bytes, context, n, max_eg)

        return best[0], best[1], best[2]


# -----------------------------
# Example usage / "script mode"
# -----------------------------

def run_demo():
    # Example physical constraints (tweak freely for game design).
    # Suppose we can store 2e12 bytes total (2 TB).
    storage = PhysicalStorageBudget(
        total_bytes=2e12,
        bytes_per_token_embedding=0.5,  # e.g., 0.5 bytes per stored token-position cell (toy)
        overhead_bytes_per_embedding=1e6  # 1 MB overhead per embedding instance (toy)
    )

    model = MultiEmbeddingLLMModel(
        storage=storage,
        base_window_tokens=1_000_000.0,
        bound_decay=0.35,
        global_growth_scale=1.0,
    )

    # 1) Find a rough optimal by sweeping extra_growth_tokens.
    # Upper bound for sweep: assume we can spend most storage on extra growth.
    # Total extra growth tokens max ~ (storage - base_bytes_for_some_n)/bpt.
    # For sweep we just use a conservative cap.
    max_extra_growth_tokens = 5_000_000.0  # conceptual

    embeddings, used_bytes, total_context, used_extra = model.search_optimal(
        max_extra_growth_tokens=max_extra_growth_tokens,
        steps=48
    )

    print("=== Best (sweep) allocation ===")
    print(f"Used bytes: {used_bytes:.3e} / {storage.total_bytes:.3e}")
    print(f"Extra-growth pool (anchored): {used_extra:.3e} tokens")
    print(f"N embeddings: {len(embeddings)}")
    print(f"Total context window (sum over embeddings): {total_context:.3e} tokens")
    print(f"Embedding[0] window: {embeddings[0].window_tokens:.3e} tokens")
    if len(embeddings) > 1:
        print(f"Embedding[1] window: {embeddings[1].window_tokens:.3e} tokens")

    # 2) "Infinitesimal increase": fill remaining capacity continuously (conceptual).
    emb2, used2, ctx2 = model.infinitesimal_increase(
        target_total_bytes_utilization=0.999,
        min_n=1,
        max_n=500
    )

    print("\n=== Infinitesimal fill allocation ===")
    print(f"Used bytes: {used2:.3e} / {storage.total_bytes:.3e}")
    print(f"N embeddings: {len(emb2)}")
    print(f"Total context window: {ctx2:.3e} tokens")
    print(f"Embedding[0] window: {emb2[0].window_tokens:.3e} tokens")


if __name__ == "__main__":
    run_demo()
