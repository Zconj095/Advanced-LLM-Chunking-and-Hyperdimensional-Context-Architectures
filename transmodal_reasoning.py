"""
transmodal_reasoning.py

Concept: Transmodal Reasoning
--------------------------------
A compact, game-design-friendly framework for "transmodal reasoning":
reasoning across representations (text, image, audio, symbolic graphs, embeddings)
by translating them into a shared latent "semantic manifold" where constraints
and evidence can be fused.

Design goals (PhD-ish but implementation-light):
- Represent each modality as a differentiable "tokenization" into latent vectors.
- Use a shared hyper-latent space plus a cross-modal constraint layer.
- Provide case-based pipelines:
    (1) Text -> Action
    (2) Image -> Caption/Intent
    (3) Audio -> Phoneme/Intent
    (4) Symbolic graph -> Path/Query
    (5) Multi-modal Fusion -> Answer with uncertainty

This file is an executable *concept prototype*, not a production model.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Any
import math
import random


# ----------------------------
# Core math utilities
# ----------------------------

def l2_normalize(x: List[float], eps: float = 1e-12) -> List[float]:
    s = sum(v*v for v in x) + eps
    inv = 1.0 / math.sqrt(s)
    return [v * inv for v in x]


def dot(a: List[float], b: List[float]) -> float:
    return sum(x*y for x, y in zip(a, b))


def softmax(logits: List[float], temperature: float = 1.0) -> List[float]:
    t = max(temperature, 1e-9)
    scaled = [z / t for z in logits]
    m = max(scaled)
    exps = [math.exp(z - m) for z in scaled]
    s = sum(exps) + 1e-12
    return [e / s for e in exps]


# ----------------------------
# Transmodal components
# ----------------------------

@dataclass
class ModalitySpec:
    name: str
    dim: int
    # tokenization could be replaced with real encoders; here it's a toy mapping.


class Tokenizer:
    """
    Conceptual tokenizer:
    - maps modality-specific input into a sequence of latent token vectors
    - we implement toy mappings via hashing + simple feature transforms
    """
    def __init__(self, embed_dim: int, seed: int = 1234):
        self.embed_dim = embed_dim
        self.rng = random.Random(seed)

    def _hash_to_unit_vec(self, s: str) -> List[float]:
        self.rng.seed(hash(s) & 0xFFFFFFFF)
        v = [self.rng.uniform(-1, 1) for _ in range(self.embed_dim)]
        return l2_normalize(v)

    def tokenize_text(self, text: str) -> List[List[float]]:
        # Simple "tokens": split by whitespace; each token -> unit vector.
        tokens = [t.strip().lower() for t in text.split() if t.strip()]
        if not tokens:
            tokens = ["<empty>"]
        return [self._hash_to_unit_vec(tok) for tok in tokens[:12]]

    def tokenize_image(self, image_id: str) -> List[List[float]]:
        # Toy: image_id -> "region tokens"
        regions = [f"{image_id}:r{i}" for i in range(1, 6)]
        return [self._hash_to_unit_vec(r) for r in regions]

    def tokenize_audio(self, audio_id: str) -> List[List[float]]:
        # Toy: audio_id -> "frame tokens"
        frames = [f"{audio_id}:f{i}" for i in range(1, 7)]
        return [self._hash_to_unit_vec(fr) for fr in frames]

    def tokenize_graph(self, graph_id: str) -> List[List[float]]:
        # Toy: graph_id -> "node tokens"
        nodes = [f"{graph_id}:n{i}" for i in range(1, 6)]
        return [self._hash_to_unit_vec(n) for n in nodes]


class SharedManifold:
    """
    Shared latent manifold (hyperdimensional semantic space):
    - maps modality tokens to a shared space
    - uses a "projection" and "constraint fusion" mechanism
    """

    def __init__(self, embed_dim: int, hyper_dim: int = 24, seed: int = 7):
        self.embed_dim = embed_dim
        self.hyper_dim = hyper_dim
        self.rng = random.Random(seed)

        # Toy learnable-ish projections (fixed random for concept)
        # W: embed_dim -> hyper_dim (represented implicitly by hashing)
        # We'll just compute projections deterministically via hash-based mixing.

    def _proj(self, vec: List[float], tag: str) -> List[float]:
        # Deterministic pseudo-projection
        self.rng.seed((hash(tag) ^ 0x9E3779B9) & 0xFFFFFFFF)
        mix = [self.rng.uniform(-1, 1) for _ in range(self.hyper_dim)]
        # Combine vec into hyper space via repeated dot products
        # (Toy: outer-like compression)
        out = [0.0] * self.hyper_dim
        for i in range(self.hyper_dim):
            # Use a stable "feature index" mixing
            j = i % len(vec)
            out[i] = mix[i] * vec[j]
        return l2_normalize(out)

    def fuse_tokens(self, token_vecs: List[List[float]], modality_tag: str) -> List[float]:
        if not token_vecs:
            token_vecs = [l2_normalize([0.0] * self.embed_dim)]

        fused = [0.0] * self.hyper_dim

        # "Quantum-ish" fusion: soft attention by similarity-to-prototype
        # (toy: prototypes are hash(tag))
        prototype = self._proj(l2_normalize([self.rng.uniform(-1, 1) for _ in range(self.embed_dim)]), modality_tag)

        logits = []
        projected = []
        for t in token_vecs:
            pt = self._proj(t, modality_tag)
            projected.append(pt)
            logits.append(dot(pt, prototype))

        attn = softmax(logits, temperature=0.7)
        for w, pt in zip(attn, projected):
            for i in range(self.hyper_dim):
                fused[i] += w * pt[i]

        return l2_normalize(fused)

    def constraints_cross_modal(
        self,
        fused_by_modality: Dict[str, List[float]],
        constraint_tags: List[str],
    ) -> List[float]:
        """
        Constraint fusion:
        - Each constraint tag induces a "consistency preference" direction.
        - We mix fused modalities in proportion to agreement with each constraint.
        """
        if not fused_by_modality:
            return l2_normalize([0.0] * self.hyper_dim)

        # start with uniform
        combined = [0.0] * self.hyper_dim

        # For each constraint, reweight modalities by alignment
        for ctag in constraint_tags:
            modal_scores = []
            modal_names = []
            modal_vecs = []
            for mname, fvec in fused_by_modality.items():
                cdir = self._proj(l2_normalize([0.0 if i % 3 else 1.0 for i in range(self.embed_dim)]), ctag + ":" + mname)
                modal_scores.append(dot(fvec, cdir))
                modal_names.append(mname)
                modal_vecs.append(fvec)

            weights = softmax(modal_scores, temperature=0.6)

            for w, fvec in zip(weights, modal_vecs):
                for i in range(self.hyper_dim):
                    combined[i] += w * fvec[i]

        return l2_normalize(combined)


class TransmodalReasoner:
    """
    Case-based transmodal reasoning engine.
    - Each case defines: inputs, constraints, and output decoding.
    """

    def __init__(self, embed_dim: int = 32, hyper_dim: int = 48):
        self.tokenizer = Tokenizer(embed_dim=embed_dim, seed=1337)
        self.manifold = SharedManifold(embed_dim=embed_dim, hyper_dim=hyper_dim, seed=42)
        self.embed_dim = embed_dim
        self.hyper_dim = hyper_dim

    def _decode_action(self, state_vec: List[float], action_space: List[str]) -> Tuple[str, float]:
        # Choose action by max similarity in toy manner
        # Action directions induced by action labels
        scores = []
        for a in action_space:
            adir = self.manifold._proj(l2_normalize([math.sin(i + hash(a) % 997) for i in range(self.embed_dim)]), "act:" + a)
            scores.append(dot(state_vec, adir))
        probs = softmax(scores, temperature=0.8)
        best_idx = max(range(len(action_space)), key=lambda i: probs[i])
        return action_space[best_idx], probs[best_idx]

    def _decode_caption(self, state_vec: List[float], caption_space: List[str]) -> Tuple[str, float]:
        scores = []
        for c in caption_space:
            cdir = self.manifold._proj(l2_normalize([math.cos(i + hash(c) % 991) for i in range(self.embed_dim)]), "cap:" + c)
            scores.append(dot(state_vec, cdir))
        probs = softmax(scores, temperature=0.9)
        best_idx = max(range(len(caption_space)), key=lambda i: probs[i])
        return caption_space[best_idx], probs[best_idx]

    def _decode_intent(self, state_vec: List[float], intents: List[str]) -> Tuple[str, float]:
        scores = []
        for intent in intents:
            idir = self.manifold._proj(l2_normalize([math.tan((i+1) * 0.001 + (hash(intent) % 1000)) for i in range(self.embed_dim)]), "intent:" + intent)
            # tan can be large; normalize above is crude; still ok for a concept.
            idir = l2_normalize(idir)
            scores.append(dot(state_vec, idir))
        probs = softmax(scores, temperature=1.0)
        best_idx = max(range(len(intents)), key=lambda i: probs[i])
        return intents[best_idx], probs[best_idx]

    # ----------------------------
    # Cases
    # ----------------------------

    def case_text_to_action(self, text: str, constraints: List[str], action_space: List[str]) -> Dict[str, Any]:
        t_tokens = self.tokenizer.tokenize_text(text)
        fused_text = self.manifold.fuse_tokens(t_tokens, modality_tag="text")

        state = self.manifold.constraints_cross_modal(
            {"text": fused_text},
            constraint_tags=constraints
        )

        action, conf = self._decode_action(state, action_space)
        return {"case": "text→action", "text": text, "constraints": constraints, "action": action, "confidence": conf}

    def case_image_to_intent(self, image_id: str, constraints: List[str], intents: List[str]) -> Dict[str, Any]:
        i_tokens = self.tokenizer.tokenize_image(image_id)
        fused_image = self.manifold.fuse_tokens(i_tokens, modality_tag="image")

        state = self.manifold.constraints_cross_modal({"image": fused_image}, constraint_tags=constraints)
        intent, conf = self._decode_intent(state, intents)
        return {"case": "image→intent", "image_id": image_id, "constraints": constraints, "intent": intent, "confidence": conf}

    def case_audio_to_intent(self, audio_id: str, constraints: List[str], intents: List[str]) -> Dict[str, Any]:
        a_tokens = self.tokenizer.tokenize_audio(audio_id)
        fused_audio = self.manifold.fuse_tokens(a_tokens, modality_tag="audio")

        state = self.manifold.constraints_cross_modal({"audio": fused_audio}, constraint_tags=constraints)
        intent, conf = self._decode_intent(state, intents)
        return {"case": "audio→intent", "audio_id": audio_id, "constraints": constraints, "intent": intent, "confidence": conf}

    def case_graph_to_query(self, graph_id: str, constraints: List[str], queries: List[str]) -> Dict[str, Any]:
        g_tokens = self.tokenizer.tokenize_graph(graph_id)
        fused_graph = self.manifold.fuse_tokens(g_tokens, modality_tag="graph")

        state = self.manifold.constraints_cross_modal({"graph": fused_graph}, constraint_tags=constraints)

        # decode query as "caption-like" selection
        ans, conf = self._decode_caption(state, queries)
        return {"case": "graph→query", "graph_id": graph_id, "constraints": constraints, "query": ans, "confidence": conf}

    def case_multimodal_fusion_to_answer(
        self,
        text: Optional[str] = None,
        image_id: Optional[str] = None,
        audio_id: Optional[str] = None,
        graph_id: Optional[str] = None,
        constraints: Optional[List[str]] = None,
        answers: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        constraints = constraints or []
        answers = answers or ["I don't know", "Yes", "No", "Maybe"]

        fused: Dict[str, List[float]] = {}

        if text is not None:
            fused["text"] = self.manifold.fuse_tokens(self.tokenizer.tokenize_text(text), "text")
        if image_id is not None:
            fused["image"] = self.manifold.fuse_tokens(self.tokenizer.tokenize_image(image_id), "image")
        if audio_id is not None:
            fused["audio"] = self.manifold.fuse_tokens(self.tokenizer.tokenize_audio(audio_id), "audio")
        if graph_id is not None:
            fused["graph"] = self.manifold.fuse_tokens(self.tokenizer.tokenize_graph(graph_id), "graph")

        state = self.manifold.constraints_cross_modal(fused, constraint_tags=constraints)

        best, conf = self._decode_caption(state, answers)
        return {
            "case": "multimodal→answer",
            "modalities": list(fused.keys()),
            "constraints": constraints,
            "answer": best,
            "confidence": conf
        }


# ----------------------------
# Example usage
# ----------------------------

def demo() -> None:
    reasoner = TransmodalReasoner(embed_dim=32, hyper_dim=48)

    action_space = ["attack", "defend", "heal", "investigate", "retreat"]
    intents = ["search", "warn", "trade", "flee", "celebrate"]
    queries = ["shortest_path(A,B)", "find_key(node_type=gold)", "detect_cycle()", "topo_sort()"]
    answers = ["YES", "NO", "AMBIGUOUS", "INSUFFICIENT_DATA"]

    print(reasoner.case_text_to_action(
        text="Take the north corridor and investigate the humming",
        constraints=["goal:investigate", "safety:avoid_traps"],
        action_space=action_space
    ))

    print(reasoner.case_image_to_intent(
        image_id="img_omega_12",
        constraints=["intent:detect_threat", "context:dark_room"],
        intents=intents
    ))

    print(reasoner.case_audio_to_intent(
        audio_id="aud_step_7",
        constraints=["intent:warn", "rhythm:uneven"],
        intents=intents
    ))

    print(reasoner.case_graph_to_query(
        graph_id="graph_castle_alpha",
        constraints=["query:reachability", "avoid_deadends"],
        queries=queries
    ))

    print(reasoner.case_multimodal_fusion_to_answer(
        text="The lever clicks twice then goes silent",
        image_id="img_mechanism_3",
        audio_id="aud_click_2",
        graph_id=None,
        constraints=["consistency:mechanism_state", "goal:predict_next_event"],
        answers=answers
    ))


if __name__ == "__main__":
    demo()
