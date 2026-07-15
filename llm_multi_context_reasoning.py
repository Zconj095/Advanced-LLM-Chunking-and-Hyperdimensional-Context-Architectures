# llm_multi_context_reasoning.py
# Conceptual simulation: single-file "self" multi-context reasoning vs
# cross-file / cross-codebase orchestration.
#
# This is NOT a real LLM; it is a quantum-ish, hypercontext scheduler model
# showing how different context streams can be composed:
#   (A) within one "script" (self-consistent reasoning)
#   (B) across multiple "scripts/codebases" (federated reasoning)
#
# Run: python llm_multi_context_reasoning.py

from __future__ import annotations

import math
import random
import hashlib
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any


# ---------------------------
# Utilities
# ---------------------------

def stable_hash(s: str) -> int:
    h = hashlib.sha256(s.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big", signed=False)

def softmax(xs: List[float], temp: float = 1.0) -> List[float]:
    m = max(xs)
    exps = [math.exp((x - m) / max(temp, 1e-9)) for x in xs]
    s = sum(exps) + 1e-12
    return [e / s for e in exps]

def cosine_similarity(a: List[float], b: List[float]) -> float:
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a)) + 1e-12
    nb = math.sqrt(sum(x*x for x in b)) + 1e-12
    return dot / (na * nb)


# ---------------------------
# Lightweight "quantum/hypercontext" primitives (toy)
# ---------------------------

@dataclass
class ContextStream:
    name: str
    tokens: List[str]
    # Optional metadata to influence routing
    domain: str
    quality: float  # higher => more trustworthy source
    authority: float  # higher => stronger evidence


def embed_tokens(tokens: List[str], dim: int = 32) -> List[float]:
    """
    Toy embedding: hashed bag-of-words into a vector. Deterministic and cheap.
    """
    v = [0.0] * dim
    for t in tokens:
        idx = stable_hash(t) % dim
        # Signed contribution for richer geometry
        sign = -1.0 if (stable_hash(t + "_neg") % 2 == 0) else 1.0
        v[idx] += sign * (1.0 + (stable_hash(t) % 1000) / 1000.0)
    # Normalize
    norm = math.sqrt(sum(x*x for x in v)) + 1e-12
    return [x / norm for x in v]


@dataclass
class HyperContextState:
    """
    Represents a superposition over "reasoning modes" and "context streams".
    This is a game-design abstraction:
      - you can think of it as an attention distribution over sources
      - with interference terms that reward consistency and penalize contradictions
    """
    mode_names: List[str]
    # Amplitudes for reasoning modes (toy)
    mode_amp: Dict[str, float]


# ---------------------------
# The "LLM" simulator
# ---------------------------

class MultiContextReasoner:
    """
    A conceptual reasoner that composes multiple context streams.
    It computes routing weights over sources using:
      - relevance to the question (simulated cosine similarity)
      - trust/authority
      - interference based on pairwise disagreements (toy contradiction proxy)
    """

    def __init__(self, rng: random.Random | None = None):
        self.rng = rng or random.Random(0)

    def _contradiction_proxy(self, tokens_a: List[str], tokens_b: List[str]) -> float:
        """
        Toy contradiction score:
          - overlap of negation-ish tokens and subject tokens reduces agreement
          - otherwise contradiction is small
        """
        A = set(tokens_a)
        B = set(tokens_b)

        neg = {"not", "no", "never", "false", "incorrect", "cannot", "won't"}
        neg_a = len(A.intersection(neg)) > 0
        neg_b = len(B.intersection(neg)) > 0

        overlap = len(A.intersection(B))
        # If both have negation tokens, treat as possibly "contradictory"
        if neg_a and not neg_b:
            return 0.35
        if neg_b and not neg_a:
            return 0.35
        if neg_a and neg_b:
            return 0.15  # both negating may still be consistent-ish

        # If they share many tokens, they likely agree
        if overlap >= max(2, int(0.2 * (len(A) + len(B)))):
            return 0.05
        # Otherwise, uncertainty
        return 0.20

    def _reasoning_modes(self) -> HyperContextState:
        modes = [
            "summarize",          # compress
            "retrieve_plan",      # outline steps
            "cross_check",       # verify with other sources
            "synthesize",        # produce final
            "counterfactual",    # consider alternative interpretations
        ]
        amp = {m: self.rng.random() for m in modes}
        # Normalize to sum to 1 (toy)
        s = sum(amp.values()) + 1e-12
        amp = {k: v / s for k, v in amp.items()}
        return HyperContextState(mode_names=modes, mode_amp=amp)

    def answer(
        self,
        question: str,
        contexts: List[ContextStream],
        mode_strategy: str = "self_consistent",
        return_debug: bool = False
    ) -> Dict[str, Any]:
        """
        mode_strategy:
          - "self_consistent": contexts are fused inside one "script"
          - "federated": contexts are fused with stronger cross-checking penalties/benefits
        """
        modes = self._reasoning_modes()

        # Simulated question embedding (tokenized by whitespace)
        q_tokens = question.lower().split()
        q_emb = embed_tokens(q_tokens)

        # Compute base relevance + trust weights
        base_scores = []
        stream_embeddings = []
        for c in contexts:
            emb = embed_tokens([t.lower() for t in c.tokens])
            stream_embeddings.append(emb)
            relevance = cosine_similarity(q_emb, emb)  # [-1,1] approx
            # Shift into positive range
            relevance = (relevance + 1.0) / 2.0
            base = (0.55 * relevance) + (0.25 * c.quality) + (0.20 * c.authority)
            base_scores.append(base)

        # Interference / consistency term
        # We compute disagreement penalties and apply a "mode-dependent" mixer.
        # (Toy hyperdimensional interference: high consistency increases weight stability.)
        weights_temp = 0.75 if mode_strategy == "self_consistent" else 0.55
        pair_penalties = [0.0 for _ in contexts]

        # Compute pairwise contradictions proxy
        for i in range(len(contexts)):
            for j in range(len(contexts)):
                if i == j:
                    continue
                contr = self._contradiction_proxy(contexts[i].tokens, contexts[j].tokens)
                # In federated mode, contradictions hurt more because cross-codebases
                # can bring sharper conflicts.
                scale = 1.15 if mode_strategy == "federated" else 0.85
                pair_penalties[i] += scale * contr * (0.25 + 0.75 * (base_scores[j] / (sum(base_scores)+1e-12)))

        # Build final router logits
        router_logits = []
        for i in range(len(contexts)):
            # Higher penalty => lower logit
            # Add a tiny randomness to mimic stochastic sampling in decoding
            noise = self.rng.uniform(-0.05, 0.05)
            router_logits.append((base_scores[i] - 0.35 * pair_penalties[i]) + noise)

        router = softmax(router_logits, temp=weights_temp)
        selected_contexts = [contexts[i] for i in range(len(contexts))]  # keep all
        routing_info = {
            "base_scores": base_scores,
            "pair_penalties": pair_penalties,
            "router_probs": router,
            "mode_amp": modes.mode_amp,
            "mode_strategy": mode_strategy,
        }

        # "Compose answer" by template synthesis:
        # We use mode mix to decide how much to cross-check vs synthesize.
        cross_check_strength = modes.mode_amp["cross_check"]
        synth_strength = modes.mode_amp["synthesize"]
        plan_strength = modes.mode_amp["retrieve_plan"]
        counterfactual_strength = modes.mode_amp["counterfactual"]

        # Weighted evidence snippets (toy)
        weighted_evidence = []
        for i, c in enumerate(selected_contexts):
            p = router[i]
            # pick a few "tokens" as evidence
            take = max(2, min(6, int(2 + 4 * p)))
            snippet = " ".join(c.tokens[:take])
            weighted_evidence.append((p, c.name, snippet))

        weighted_evidence.sort(reverse=True, key=lambda x: x[0])
        top = weighted_evidence[:3]

        # Output
        # In federated mode, emphasize cross-check narrative.
        cross_narr = (
            f"Cross-check emphasized across sources (inter-source consistency "
            f"penalty applied)."
            if mode_strategy == "federated"
            else f"Self-consistency emphasized within a single fused context."
        )

        answer_text = (
            f"Question: {question}\n"
            f"Mode mix: plan={plan_strength:.2f}, cross_check={cross_check_strength:.2f}, "
            f"synthesize={synth_strength:.2f}, counterfactual={counterfactual_strength:.2f}\n"
            f"{cross_narr}\n"
            f"Top evidence:\n"
        )
        for p, name, snippet in top:
            answer_text += f"  - [{p:.2f}] from {name}: {snippet}\n"

        # Toy "final synthesis"
        if mode_strategy == "self_consistent":
            answer_text += (
                "Synthesis: integrate the strongest internal signals; resolve minor ambiguities "
                "by majority-like consensus across the fused context streams."
            )
        else:
            answer_text += (
                "Synthesis: federate claims, then re-rank using cross-source contradiction signals; "
                "prefer constructions supported by multiple codebase-like context shards."
            )

        result = {
            "answer": answer_text,
            "routing": routing_info,
        }
        if return_debug:
            result["debug"] = {
                "context_streams": [
                    {"name": c.name, "domain": c.domain, "quality": c.quality, "authority": c.authority, "tokens": c.tokens}
                    for c in contexts
                ]
            }
        return result


# ---------------------------
# "Single script" vs "multi script/codebase" orchestration
# ---------------------------

def build_context_for_self(question: str) -> List[ContextStream]:
    """
    Same logical world, but represented as multiple context windows inside one script.
    """
    return [
        ContextStream(
            name="Self/WindowA",
            domain="theory",
            quality=0.72,
            authority=0.60,
            tokens=("multi context reasoning internal fused attention windows").split()
        ),
        ContextStream(
            name="Self/WindowB",
            domain="mechanism",
            quality=0.66,
            authority=0.70,
            tokens=("router weights reconcile contradictions synthesis final answer").split()
        ),
        ContextStream(
            name="Self/WindowC",
            domain="implementation",
            quality=0.62,
            authority=0.55,
            tokens=("single codebase memory summarize cross check consistency").split()
        ),
    ]


def build_context_for_federated(question: str) -> List[ContextStream]:
    """
    Different "scripts/codebases" contribute separate evidence shards.
    """
    return [
        ContextStream(
            name="CodebaseA/README",
            domain="spec",
            quality=0.70,
            authority=0.78,
            tokens=("LLM reasoning across modules context windows attention routing").split()
        ),
        ContextStream(
            name="CodebaseB/Policies",
            domain="constraints",
            quality=0.64,
            authority=0.74,
            tokens=("must cross check not assume correctness counterfactuals").split()
        ),
        ContextStream(
            name="CodebaseC/Experiments",
            domain="results",
            quality=0.61,
            authority=0.58,
            tokens=("contradiction penalty improves factuality in federated settings").split()
        ),
        ContextStream(
            name="CodebaseD/MemoryIndex",
            domain="retrieval",
            quality=0.68,
            authority=0.66,
            tokens=("retrieve relevant snippets embed similarity consensus").split()
        ),
    ]


def compare(question: str, seed: int = 7) -> None:
    rng = random.Random(seed)
    reasoner = MultiContextReasoner(rng=rng)

    self_contexts = build_context_for_self(question)
    fed_contexts = build_context_for_federated(question)

    self_result = reasoner.answer(
        question=question,
        contexts=self_contexts,
        mode_strategy="self_consistent",
        return_debug=False
    )

    fed_result = reasoner.answer(
        question=question,
        contexts=fed_contexts,
        mode_strategy="federated",
        return_debug=False
    )

    print("=== SINGLE SCRIPT: multiple context reasoning by itself ===")
    print(self_result["answer"])
    print("\nRouter probs:", [round(p, 3) for p in self_result["routing"]["router_probs"]])

    print("\n\n=== MULTI SCRIPT / MULTI CODEBASE: federated reasoning ===")
    print(fed_result["answer"])
    print("\nRouter probs:", [round(p, 3) for p in fed_result["routing"]["router_probs"]])


# ---------------------------
# Main
# ---------------------------

if __name__ == "__main__":
    q = "How does multi-context reasoning differ when the model fuses contexts inside one script vs across multiple scripts/codebases?"
    compare(q, seed=3)
