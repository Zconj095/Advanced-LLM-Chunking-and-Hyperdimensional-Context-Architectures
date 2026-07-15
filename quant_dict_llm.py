"""
quant_dict_llm.py

Concept: an LLM "internalizes" multiple custom dictionaries over time at once.
We model each dictionary as a learnable memory of term→meaning/embeddings, and we
learn how strongly the model should use each dictionary for a given query.

No magic. Just differentiable routing + retrieval + continuous consolidation.

Core ideas implemented:
1) Multi-dictionary memory: separate dictionaries (IT, Hardware, Botanics, Gemstones, ...)
2) Internalization over time:
   - Each dictionary updates its internal term vectors (lightly) from usage signals.
   - A lightweight consolidation step reduces catastrophic forgetting.
3) Simultaneous use:
   - A learned router computes mixture weights over dictionaries for each query.
   - Retrieval happens per dictionary, then is fused.
4) "Understanding" approximation:
   - We produce a structured "interpretation plan" with citations to dictionary entries.
   - This is the kind of scaffold you’d feed an actual LLM.

This is an educational simulation. To connect to a real LLM, replace Embedder()
and ResponseGenerator() with real components.
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


# -----------------------------
# Utilities
# -----------------------------

def _sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))

def _softmax(xs: List[float], temp: float = 1.0) -> List[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp((x - m) / max(1e-9, temp)) for x in xs]
    s = sum(exps) + 1e-12
    return [e / s for e in exps]

def _cos(a: List[float], b: List[float]) -> float:
    # Cosine similarity with tiny epsilon for stability
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a)) + 1e-12
    nb = math.sqrt(sum(x*x for x in b)) + 1e-12
    return dot / (na * nb)

def _l2norm(v: List[float]) -> List[float]:
    n = math.sqrt(sum(x*x for x in v)) + 1e-12
    return [x / n for x in v]


# -----------------------------
# Embeddings (placeholder)
# -----------------------------

class Embedder:
    """
    A deterministic "toy embedder" to simulate vector semantics.
    Replace with real embeddings (e.g., OpenAI / sentence-transformers) in production.
    """

    def __init__(self, dim: int = 96, seed: int = 1337):
        self.dim = dim
        self.rng = random.Random(seed)
        self.word_vecs: Dict[str, List[float]] = {}

    def _word_to_vec(self, w: str) -> List[float]:
        w = w.strip().lower()
        if not w:
            return [0.0] * self.dim
        if w in self.word_vecs:
            return self.word_vecs[w]
        # deterministic random based on word
        local = random.Random(hash(w) & 0xffffffff)
        v = [local.uniform(-1, 1) for _ in range(self.dim)]
        v = _l2norm(v)
        self.word_vecs[w] = v
        return v

    def embed_text(self, text: str) -> List[float]:
        tokens = [t for t in text.replace("\n", " ").split(" ") if t.strip()]
        if not tokens:
            return [0.0] * self.dim
        vec = [0.0] * self.dim
        for t in tokens:
            tv = self._word_to_vec(t)
            for i in range(self.dim):
                vec[i] += tv[i]
        return _l2norm(vec)


# -----------------------------
# Dictionary memory model
# -----------------------------

@dataclass
class DictEntry:
    term: str
    meaning: str
    # Learnable-ish embedding representing "internalized meaning"
    vec: List[float]
    # How often it was used / reinforced
    strength: float = 1.0

@dataclass
class RetrievalHit:
    dictionary_name: str
    term: str
    meaning: str
    score: float
    entry_strength: float

@dataclass
class InterpretationPlan:
    query: str
    router_weights: Dict[str, float]
    fused_context: str
    used_hits: List[RetrievalHit]


class LearnableDictionary:
    """
    Each custom dictionary is a memory bank:
    - Contains entries (term, meaning, vector).
    - Can retrieve top-k hits for a query embedding.
    - Can update internal vectors and strengths based on reinforcement signal.
    """

    def __init__(
        self,
        name: str,
        embedder: Embedder,
        entries: Optional[List[Tuple[str, str]]] = None,
        consolidation_rate: float = 0.05,
        lr: float = 0.08,
        min_strength: float = 0.2,
        seed: int = 2024,
    ):
        self.name = name
        self.embedder = embedder
        self.consolidation_rate = consolidation_rate
        self.lr = lr
        self.min_strength = min_strength
        self.rng = random.Random(seed)

        self.entries: Dict[str, DictEntry] = {}
        self.term_order: List[str] = []
        self.anchors: Dict[str, List[float]] = {}

        if entries:
            for term, meaning in entries:
                self.add_entry(term, meaning)

        # Consolidation anchors: slow-moving "stable" representations
        for t, e in self.entries.items():
            self.anchors[t] = e.vec[:]  # snapshot

    def add_entry(self, term: str, meaning: str) -> None:
        term = term.strip()
        if not term:
            return
        vec = self.embedder.embed_text(f"{term} : {meaning}")
        e = DictEntry(term=term, meaning=meaning, vec=vec, strength=1.0)
        self.entries[term] = e
        self.term_order.append(term)
        self.anchors[term] = vec[:]

    def _retrieve_hits(self, query_vec: List[float], top_k: int = 5) -> List[RetrievalHit]:
        hits: List[RetrievalHit] = []
        for term, entry in self.entries.items():
            sim = _cos(query_vec, entry.vec)
            # Strength acts as a bias: internalized familiarity matters
            score = sim * (0.6 + 0.4 * _sigmoid(entry.strength - 1.0))
            hits.append(
                RetrievalHit(
                    dictionary_name=self.name,
                    term=term,
                    meaning=entry.meaning,
                    score=score,
                    entry_strength=entry.strength
                )
            )
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    def reinforce_from_query(
        self,
        query_text: str,
        used_terms: List[str],
        reward: float,
        update_anchor: bool = True
    ) -> None:
        """
        Reinforcement:
        - Move vectors of used terms slightly toward the query embedding.
        - Increase strength for used terms; decay others slightly.
        - Consolidate: blend toward anchor to avoid catastrophic drift.
        """
        qv = self.embedder.embed_text(query_text)
        if not used_terms:
            # mild global decay
            for entry in self.entries.values():
                entry.strength = max(self.min_strength, entry.strength * 0.995)
            return

        # Update used entries
        for term in used_terms:
            if term not in self.entries:
                continue
            entry = self.entries[term]

            # Vector update: Hebbian-ish
            # new_vec = normalize( (1-lr)*old + lr*reward*qv )
            alpha = self.lr * max(-2.0, min(2.0, reward))
            updated = [(1.0 - alpha) * x + alpha * y for x, y in zip(entry.vec, qv)]
            updated = _l2norm(updated)

            # Consolidation toward anchor
            anchor = self.anchors.get(term, entry.vec[:])
            c = self.consolidation_rate
            consolidated = [(1.0 - c) * x + c * a for x, a in zip(updated, anchor)]
            entry.vec = _l2norm(consolidated)

            # Strength update
            entry.strength = max(self.min_strength, entry.strength + 0.15 * reward)

            # Update anchor slowly (optional)
            if update_anchor:
                # anchor moves toward consolidated representation, but slower
                anchor_lr = 0.01
                new_anchor = [(1.0 - anchor_lr) * a + anchor_lr * v for a, v in zip(anchor, entry.vec)]
                self.anchors[term] = _l2norm(new_anchor)

        # Mild decay for non-used entries
        used_set = set(used_terms)
        for term, entry in self.entries.items():
            if term in used_set:
                continue
            entry.strength = max(self.min_strength, entry.strength * 0.998)

    def to_dict(self) -> Dict:
        return {
            "name": self.name,
            "entries": {
                term: {
                    "meaning": e.meaning,
                    "vec": e.vec,
                    "strength": e.strength,
                    "anchor": self.anchors.get(term, e.vec[:]),
                }
                for term, e in self.entries.items()
            },
            "params": {
                "consolidation_rate": self.consolidation_rate,
                "lr": self.lr,
                "min_strength": self.min_strength,
            }
        }

    @classmethod
    def from_dict(cls, data: Dict, embedder: Embedder) -> "LearnableDictionary":
        name = data["name"]
        params = data.get("params", {})
        obj = cls(
            name=name,
            embedder=embedder,
            entries=None,
            consolidation_rate=params.get("consolidation_rate", 0.05),
            lr=params.get("lr", 0.08),
            min_strength=params.get("min_strength", 0.2),
        )
        obj.entries = {}
        obj.term_order = []
        obj.anchors = {}
        for term, ed in data["entries"].items():
            vec = ed["vec"]
            e = DictEntry(
                term=term,
                meaning=ed["meaning"],
                vec=vec,
                strength=ed.get("strength", 1.0),
            )
            obj.entries[term] = e
            obj.term_order.append(term)
            obj.anchors[term] = ed.get("anchor", vec[:])
        return obj


# -----------------------------
# Router across dictionaries
# -----------------------------

class MultiDictionaryRouter:
    """
    Router learns mixture weights over dictionaries based on:
    - Query embedding similarity to each dictionary's "centroid" memory.
    - Dictionary "usage temperature" (how stable/familiar it is).
    """

    def __init__(self, dictionaries: List[LearnableDictionary], embedder: Embedder):
        self.dicts = dictionaries
        self.embedder = embedder

        # Router trainable-ish scalar per dictionary (kept simple)
        self.bias: Dict[str, float] = {d.name: 0.0 for d in dictionaries}

    def dictionary_centroid(self, d: LearnableDictionary) -> List[float]:
        # average of entry vectors weighted by strength
        terms = list(d.entries.keys())
        if not terms:
            return [0.0] * self.embedder.dim
        vec = [0.0] * self.embedder.dim
        tot = 0.0
        for t in terms:
            e = d.entries[t]
            w = 0.2 + 0.8 * _sigmoid(e.strength - 1.0)
            for i in range(self.embedder.dim):
                vec[i] += w * e.vec[i]
            tot += w
        vec = [x / (tot + 1e-12) for x in vec]
        return _l2norm(vec)

    def route(self, query_text: str, temp: float = 0.7) -> Dict[str, float]:
        qv = self.embedder.embed_text(query_text)
        logits: List[float] = []
        names: List[str] = []
        for d in self.dicts:
            cent = self.dictionary_centroid(d)
            sim = _cos(qv, cent)
            # logits combine similarity + bias
            logit = 2.0 * sim + self.bias.get(d.name, 0.0)
            logits.append(logit)
            names.append(d.name)
        weights = _softmax(logits, temp=temp)
        return {n: w for n, w in zip(names, weights)}

    def reinforce(self, chosen_dict_name: str, reward: float, lr: float = 0.08) -> None:
        # Simple bias update toward dict that "helped"
        for name in self.bias.keys():
            if name == chosen_dict_name:
                self.bias[name] += lr * reward
            else:
                self.bias[name] -= lr * reward * 0.2


# -----------------------------
# System: internalize + retrieve + fuse
# -----------------------------

class InternalizingDictionaryLLM:
    def __init__(
        self,
        dictionaries: List[LearnableDictionary],
        router: MultiDictionaryRouter,
        embedder: Embedder,
        top_k_per_dict: int = 4,
        fusion_top_k: int = 5,
    ):
        self.dictionaries = {d.name: d for d in dictionaries}
        self.router = router
        self.embedder = embedder
        self.top_k_per_dict = top_k_per_dict
        self.fusion_top_k = fusion_top_k

        # Learning signal memory
        self.step = 0
        self.history: List[Dict] = []

    def query(self, query_text: str) -> InterpretationPlan:
        self.step += 1
        weights = self.router.route(query_text)

        qv = self.embedder.embed_text(query_text)
        all_hits: List[RetrievalHit] = []

        # Retrieve per dictionary (simultaneous use)
        for dname, w in weights.items():
            d = self.dictionaries[dname]
            hits = d._retrieve_hits(qv, top_k=self.top_k_per_dict)
            # scale hit scores by router weight to reflect mixture usage
            for h in hits:
                h.score = h.score * (0.3 + 0.7 * w)
            all_hits.extend(hits)

        # Fuse: select best overall hits
        all_hits.sort(key=lambda h: h.score, reverse=True)
        used = all_hits[: self.fusion_top_k]

        # Build fused context string (what we'd pass to a real LLM)
        context_lines = []
        for h in used:
            context_lines.append(f"[{h.dictionary_name}] {h.term}: {h.meaning}")
        fused_context = "\n".join(context_lines)

        return InterpretationPlan(
            query=query_text,
            router_weights=weights,
            fused_context=fused_context,
            used_hits=used
        )

    def learn_from_interpretation(self, plan: InterpretationPlan, reward: float) -> None:
        """
        "Internalize over time":
        - reinforce dictionaries that contributed the strongest hits
        - router bias updated toward the best dictionary for the query
        """
        # Group used terms by dictionary
        dict_to_terms: Dict[str, List[str]] = defaultdict(list)
        dict_to_best_score: Dict[str, float] = defaultdict(lambda: -1e9)

        for h in plan.used_hits:
            dict_to_terms[h.dictionary_name].append(h.term)
            dict_to_best_score[h.dictionary_name] = max(dict_to_best_score[h.dictionary_name], h.score)

        # Choose dict with best contribution (for router reinforcement)
        best_dict = max(dict_to_best_score.items(), key=lambda kv: kv[1])[0] if dict_to_best_score else None

        for dname, terms in dict_to_terms.items():
            # reward scaled by concentration of terms + normalized contribution
            contrib_strength = dict_to_best_score.get(dname, 0.0)
            scaled = reward * (0.5 + 0.5 * _sigmoid(contrib_strength))
            self.dictionaries[dname].reinforce_from_query(
                query_text=plan.query,
                used_terms=terms,
                reward=scaled
            )

        if best_dict:
            self.router.reinforce(best_dict, reward=reward)

        self.history.append({
            "step": self.step,
            "query": plan.query,
            "router_weights": plan.router_weights,
            "used": [(h.dictionary_name, h.term, h.score) for h in plan.used_hits],
            "reward": reward
        })

    def save(self, path: str) -> None:
        data = {
            "step": self.step,
            "history": self.history[-500:],  # keep bounded
            "router_bias": self.router.bias,
            "dictionaries": {name: d.to_dict() for name, d in self.dictionaries.items()},
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path: str, embedder: Embedder) -> "InternalizingDictionaryLLM":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        dicts = []
        for name, ddata in data["dictionaries"].items():
            dicts.append(LearnableDictionary.from_dict(ddata, embedder=embedder))

        router = MultiDictionaryRouter(dictionaries=dicts, embedder=embedder)
        router.bias = data.get("router_bias", router.bias)

        sys = cls(dictionaries=dicts, router=router, embedder=embedder)
        sys.step = data.get("step", 0)
        sys.history = data.get("history", [])
        return sys


# -----------------------------
# Example usage
# -----------------------------

def build_demo_system() -> InternalizingDictionaryLLM:
    embedder = Embedder(dim=96, seed=42)

    it_dict = LearnableDictionary(
        name="IT",
        embedder=embedder,
        entries=[
            ("latency", "Time delay between request and response."),
            ("throughput", "Amount of work done per unit time."),
            ("PCIe", "High-speed expansion bus used for GPUs and storage."),
            ("cache", "Fast memory that stores frequently used data."),
            ("RAID", "Redundant array of independent disks for reliability/performance."),
        ]
    )

    hw_dict = LearnableDictionary(
        name="Hardware",
        embedder=embedder,
        entries=[
            ("thermal throttling", "Reduced performance when temperature exceeds limits."),
            ("TDP", "Thermal Design Power rating for cooling requirements."),
            ("VRM", "Voltage Regulator Module that powers CPU/GPU."),
            ("bandwidth", "Max data transfer capacity per time."),
            ("ECC", "Error-Correcting Code memory for reliability."),
        ]
    )

    plant_dict = LearnableDictionary(
        name="Botanics",
        embedder=embedder,
        entries=[
            ("xylem", "Tissue that transports water and minerals."),
            ("chlorophyll", "Pigment that absorbs light for photosynthesis."),
            ("stomata", "Pores regulating gas exchange and transpiration."),
            ("petal", "Modified leaf often attracting pollinators."),
            ("sap", "Plant fluid carrying nutrients/water."),
        ]
    )

    gem_dict = LearnableDictionary(
        name="Gemstones",
        embedder=embedder,
        entries=[
            ("hardness (Mohs)", "Scratch resistance scale; higher means harder."),
            ("luster", "How light interacts with the surface."),
            ("cleavage", "How a mineral breaks along weaker planes."),
            ("refractive index", "How much light bends entering the material."),
            ("streak", "Color of powdered mineral."),
        ]
    )

    router = MultiDictionaryRouter([it_dict, hw_dict, plant_dict, gem_dict], embedder=embedder)
    system = InternalizingDictionaryLLM(
        dictionaries=[it_dict, hw_dict, plant_dict, gem_dict],
        router=router,
        embedder=embedder,
        top_k_per_dict=4,
        fusion_top_k=5
    )
    return system


if __name__ == "__main__":
    sys = build_demo_system()

    queries = [
        "Why does GPU thermal throttling reduce performance?",
        "Explain latency and throughput difference in networking.",
        "What are stomata and their role in transpiration?",
        "How does Mohs hardness relate to scratching?",
        "In PCIe systems, what affects bandwidth and cache behavior?",
    ]

    # Simulate learning: reward is higher when dictionary matches are obvious.
    for i, q in enumerate(queries):
        plan = sys.query(q)
        # Toy reward schedule: encourage the best contributing dict
        # In a real system, reward might come from a grader/critic/user feedback.
        reward = 1.0 if i % 2 == 0 else 0.6
        sys.learn_from_interpretation(plan, reward=reward)

        print("\n---")
        print("Query:", q)
        print("Router weights:", {k: round(v, 3) for k, v in plan.router_weights.items()})
        print("Fused context:\n", plan.fused_context)

    sys.save("internalizing_dictionaries_state.json")
    print("\nSaved state to internalizing_dictionaries_state.json")
