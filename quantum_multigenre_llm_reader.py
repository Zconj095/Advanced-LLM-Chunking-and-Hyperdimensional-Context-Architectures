"""
quantum_multigenre_llm_reader.py

Concept: An LLM-style system that reads, processes, and "understands" information
across multiple book/document genres and classifications simultaneously—while
retrieving from vector databases that contain such mixed contents.

This is a *game-design / research-design* flavored simulation:
- Multi-genre joint inference (mixture-of-experts with soft genre gates)
- Hyperdimensional fusion (binding + superposition + unbinding-like retrieval)
- Vector DB retrieval per-genre + aggregated re-ranking
- "Quantum-ish" probabilistic state updates (density-matrix inspired scoring)
- Clear extension points for a real embedding model + real vector DB

No external deps required beyond Python stdlib.
Replace stub components with real ones (e.g., FAISS/Qdrant + embeddings + LLM).
"""

from __future__ import annotations

import math
import random
import re
import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple, Iterable, Optional


# -----------------------------
# Utilities
# -----------------------------

def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def stable_hash_to_unit_float(s: str, salt: str = "") -> float:
    """
    Deterministic pseudo-random float in [0,1) from text.
    """
    h = hashlib.sha256((salt + "::" + s).encode("utf-8")).hexdigest()
    x = int(h[:16], 16)
    return (x % 10_000_000) / 10_000_000.0


def softmax(xs: List[float], temp: float = 1.0) -> List[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp((x - m) / max(temp, 1e-9)) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


# -----------------------------
# Hyperdimensional Concepts (Toy)
# -----------------------------

@dataclass
class HDState:
    """
    Hyperdimensional "state" representing fused knowledge.
    We use a compact toy representation: a vector of floats.
    In a real system you'd use high-dimensional binary hypervectors.
    """
    dim: int
    vec: List[float] = field(default_factory=list)

    @staticmethod
    def random(dim: int, seed: int = 0) -> "HDState":
        rng = random.Random(seed)
        vec = [rng.uniform(-1, 1) for _ in range(dim)]
        return HDState(dim=dim, vec=vec)

    def copy(self) -> "HDState":
        return HDState(dim=self.dim, vec=self.vec[:])

    def normalize(self) -> "HDState":
        norm = math.sqrt(sum(x * x for x in self.vec)) + 1e-9
        self.vec = [x / norm for x in self.vec]
        return self

    def bind(self, other: "HDState") -> "HDState":
        """
        Binding operator (toy): elementwise multiply then renormalize.
        """
        assert self.dim == other.dim
        self.vec = [a * b for a, b in zip(self.vec, other.vec)]
        return self.normalize()

    def superpose(self, other: "HDState", w: float = 1.0) -> "HDState":
        """
        Superposition operator (toy): weighted sum.
        """
        assert self.dim == other.dim
        self.vec = [a + w * b for a, b in zip(self.vec, other.vec)]
        return self.normalize()

    def unbind_score(self, key: "HDState") -> float:
        """
        Unbinding-like similarity: cosine similarity with key.
        """
        assert self.dim == key.dim
        dot = sum(a * b for a, b in zip(self.vec, key.vec))
        na = math.sqrt(sum(a * a for a in self.vec)) + 1e-9
        nb = math.sqrt(sum(b * b for b in key.vec)) + 1e-9
        return dot / (na * nb)


# -----------------------------
# Vector Database Simulation (Toy)
# -----------------------------

@dataclass
class DocumentChunk:
    doc_id: str
    title: str
    text: str
    genre: str
    classification: str
    # embedding is a toy vector; in a real system use model embeddings
    embedding: List[float]
    tags: Dict[str, Any] = field(default_factory=dict)


class ToyVectorDB:
    """
    A minimal "vector DB" that supports similarity search.
    """
    def __init__(self, chunks: List[DocumentChunk]):
        self.chunks = chunks

    @staticmethod
    def embed_text(text: str, dim: int = 64) -> List[float]:
        """
        Toy embedding: deterministic hashed bag-of-n-grams into a dense vector.
        Replace with real embeddings (e.g., OpenAI, HuggingFace, etc.).
        """
        text = normalize_text(text)
        vec = [0.0] * dim
        # naive character 3-grams
        grams = [text[i:i+3] for i in range(max(0, len(text) - 2))]
        if not grams:
            grams = [text]

        for g in grams[:2000]:
            idx = int(stable_hash_to_unit_float(g, salt="idx") * dim) % dim
            sign = 1.0 if stable_hash_to_unit_float(g, salt="sgn") > 0.5 else -1.0
            vec[idx] += sign * stable_hash_to_unit_float(g, salt="val")
        # normalize
        norm = math.sqrt(sum(x*x for x in vec)) + 1e-9
        return [x / norm for x in vec]

    @staticmethod
    def cosine(a: List[float], b: List[float]) -> float:
        dot = sum(x*y for x, y in zip(a, b))
        na = math.sqrt(sum(x*x for x in a)) + 1e-9
        nb = math.sqrt(sum(y*y for y in b)) + 1e-9
        return dot / (na * nb)

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 8,
        filter_genres: Optional[List[str]] = None,
        filter_classifications: Optional[List[str]] = None,
    ) -> List[Tuple[DocumentChunk, float]]:
        """
        Returns list of (chunk, similarity).
        """
        filter_genres = set(filter_genres or [])
        filter_classifications = set(filter_classifications or [])

        candidates: Iterable[DocumentChunk]
        candidates = self.chunks

        if filter_genres:
            candidates = [c for c in candidates if c.genre in filter_genres]
        if filter_classifications:
            candidates = [c for c in candidates if c.classification in filter_classifications]

        scored = []
        for c in candidates:
            sim = self.cosine(query_embedding, c.embedding)
            scored.append((c, sim))

        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


# -----------------------------
# Multi-Genre Joint Inference (Toy)
# -----------------------------

@dataclass
class GenreExpert:
    """
    A toy "expert" that produces an interpretation score + extracted claims.
    """
    name: str

    def interpret(self, query: str, chunk: DocumentChunk) -> Dict[str, Any]:
        """
        Toy interpretation:
        - claim extraction: pick sentences with certain keyword overlaps
        - confidence: based on genre alignment + similarity proxy from tags
        """
        q = normalize_text(query)
        text = normalize_text(chunk.text)

        # naive keyword overlap
        q_words = set(q.split())
        t_words = set(text.split())
        overlap = len(q_words.intersection(t_words))

        # genre alignment proxy
        genre_bonus = 1.0 if chunk.genre == self.name else 0.6

        # classification alignment proxy
        class_bonus = 1.0 if chunk.classification in ("primary", "high-reliability") else 0.7

        confidence = 0.15 + 0.85 * (genre_bonus * class_bonus) * (overlap / (len(q_words) + 1e-6))
        confidence = max(0.0, min(1.0, confidence))

        # claim-like extraction (toy): take first 1-2 "sentences"
        sentences = re.split(r"(?<=[.!?])\s+", chunk.text.strip())
        claims = sentences[:2] if sentences else [chunk.text[:180]]

        return {
            "expert": self.name,
            "chunk_id": chunk.doc_id,
            "claims": claims,
            "confidence": confidence,
        }


@dataclass
class DensityState:
    """
    Density-matrix-inspired state over genres:
    we keep probabilities for each expert and update them from retrieval evidence.
    """
    genre_names: List[str]
    probs: List[float]

    @staticmethod
    def uniform(genre_names: List[str]) -> "DensityState":
        p = 1.0 / len(genre_names)
        return DensityState(genre_names=genre_names, probs=[p] * len(genre_names))

    def update_from_evidence(self, evidence_scores: Dict[str, float], temp: float = 0.7) -> "DensityState":
        """
        Bayesian-ish / softmax update:
        p' ∝ p * exp(score/temp)
        """
        new = []
        for i, g in enumerate(self.genre_names):
            prior = self.probs[i]
            score = evidence_scores.get(g, 0.0)
            new.append(prior * math.exp(score / max(temp, 1e-6)))
        # normalize
        s = sum(new) + 1e-12
        self.probs = [x / s for x in new]
        return self


# -----------------------------
# The System
# -----------------------------

@dataclass
class QuantumMultiGenreReaderConfig:
    embedding_dim: int = 64
    hd_dim: int = 512
    top_k_per_genre: int = 5
    top_k_final: int = 10
    fusion_temp: float = 0.65
    hd_bind_weight: float = 1.0
    hd_superpose_weight: float = 0.9


class QuantumMultiGenreReader:
    """
    Conceptual pipeline:
    1) Query -> embedding
    2) Retrieve top_k chunks *per genre/classification bucket*
    3) Create a "density" distribution over genres using evidence
    4) Multi-expert interpretation of retrieved chunks
    5) Hyperdimensional fusion of claims into a latent state
    6) Aggregate final understanding (claims + structured summary)
    """
    def __init__(
        self,
        vector_db: ToyVectorDB,
        genres: List[str],
        experts: Optional[List[GenreExpert]] = None,
        config: Optional[QuantumMultiGenreReaderConfig] = None,
    ):
        self.db = vector_db
        self.genres = genres
        self.config = config or QuantumMultiGenreReaderConfig()

        self.experts = experts or [GenreExpert(name=g) for g in genres]

        # HD keys for each genre + overall query key
        self.genre_keys = {
            g: HDState.random(self.config.hd_dim, seed=i + 17).normalize()
            for i, g in enumerate(self.genres)
        }
        self.query_key_cache: Dict[str, HDState] = {}

    def query_key(self, query: str) -> HDState:
        key = normalize_text(query)
        if key not in self.query_key_cache:
            # deterministic HD vector from query text
            # (toy: seed based on stable hash)
            seed = int(stable_hash_to_unit_float(key, salt="qkey") * 1_000_000)
            self.query_key_cache[key] = HDState.random(self.config.hd_dim, seed=seed).normalize()
        return self.query_key_cache[key].copy()

    def genre_evidence_from_retrieval(
        self,
        retrieval_by_genre: Dict[str, List[Tuple[DocumentChunk, float]]]
    ) -> Dict[str, float]:
        """
        Evidence score per genre: sum similarities weighted by chunk classification strength.
        """
        evidence = {}
        for g, items in retrieval_by_genre.items():
            if not items:
                evidence[g] = -5.0
                continue
            # classification weight
            def class_w(c: DocumentChunk) -> float:
                if c.classification == "primary":
                    return 1.25
                if c.classification == "high-reliability":
                    return 1.15
                if c.classification == "secondary":
                    return 0.9
                return 0.75

            score = 0.0
            for chunk, sim in items:
                score += sim * class_w(chunk)
            evidence[g] = score / (len(items) + 1e-6)
        return evidence

    def interpret(
        self,
        query: str,
        retrieval_items: List[Tuple[DocumentChunk, float]],
        density: DensityState,
    ) -> List[Dict[str, Any]]:
        """
        Run all genre experts (conceptually) and weight confidence by genre probability.
        """
        expert_map = {e.name: e for e in self.experts}

        interpretations = []
        for chunk, sim in retrieval_items:
            # combine evidence similarity with expert interpretation
            for g, p_g in zip(density.genre_names, density.probs):
                expert = expert_map[g]
                out = expert.interpret(query, chunk)
                # "quantum" weighting: probability amplitude-like scaling
                # (toy): final_conf = sigmoid(sim) * p_g * expert_conf
                # Here we use a squashed sim term:
                sim_term = 1.0 / (1.0 + math.exp(-3.0 * sim))
                final_conf = sim_term * p_g * out["confidence"]
                interpretations.append({
                    "genre": g,
                    "chunk_id": chunk.doc_id,
                    "title": chunk.title,
                    "claims": out["claims"],
                    "sim": sim,
                    "confidence": final_conf,
                    "raw_confidence": out["confidence"],
                    "chunk_genre": chunk.genre,
                    "chunk_classification": chunk.classification,
                })
        return interpretations

    def hyperdimensional_fusion(
        self,
        query: str,
        interpretations: List[Dict[str, Any]],
        density: DensityState,
    ) -> Dict[str, Any]:
        """
        Fuse claim vectors into a latent "understanding" state:
        - superpose genre-bound latent states
        - then derive a final "latent score" and extract top claims
        """
        qkey = self.query_key(query)

        # initial state: query key
        fused = qkey.copy()

        # accumulate genre-bound contributions
        for i, (g, p_g) in enumerate(zip(density.genre_names, density.probs)):
            # build a genre-specific bound state from top interpretations
            top = [x for x in interpretations if x["genre"] == g]
            top.sort(key=lambda x: x["confidence"], reverse=True)
            top = top[:6]

            if not top:
                continue

            genre_state = HDState.random(self.config.hd_dim, seed=100 + i).normalize()
            for item in top:
                # bind genre key to chunk "evidence"
                chunk_seed = int(stable_hash_to_unit_float(item["chunk_id"], salt="chunkseed") * 1_000_000)
                chunk_state = HDState.random(self.config.hd_dim, seed=chunk_seed).normalize()

                bound = chunk_state.bind(self.genre_keys[g].copy())
                # scale by confidence
                w = (item["confidence"] + 1e-6) / max(1e-6, sum(z["confidence"] for z in top))
                genre_state.superpose(bound, w=self.config.hd_superpose_weight * w)

            # bind with query key (toy)
            genre_state.bind(qkey.copy())
            fused.superpose(genre_state, w=self.config.hd_bind_weight * p_g)

        fused.normalize()

        # final "understanding strength": similarity to genre-weighted key mixture
        # (toy metric)
        mixture = HDState.random(self.config.hd_dim, seed=999).normalize()
        for g, p_g in zip(density.genre_names, density.probs):
            mixture.superpose(self.genre_keys[g], w=p_g)

        latent_strength = fused.unbind_score(mixture)

        # pick top claims overall
        interpretations_sorted = sorted(interpretations, key=lambda x: x["confidence"], reverse=True)
        best = interpretations_sorted[:8]
        claims_out = []
        seen = set()
        for b in best:
            for c in b["claims"]:
                c_norm = normalize_text(c)[:200]
                if c_norm in seen:
                    continue
                seen.add(c_norm)
                claims_out.append({
                    "claim": c.strip(),
                    "source_genre": b["genre"],
                    "source_chunk_genre": b["chunk_genre"],
                    "source_chunk_classification": b["chunk_classification"],
                    "confidence": b["confidence"],
                    "sim": b["sim"],
                    "title": b["title"],
                    "chunk_id": b["chunk_id"],
                })

        return {
            "latent_strength": latent_strength,
            "genre_distribution": dict(zip(density.genre_names, density.probs)),
            "top_claims": claims_out,
        }

    def read_understand(
        self,
        query: str,
        classifications: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """
        Main interface: returns a structured "understanding" across genres at once.
        """
        classifications = classifications or ["primary", "high-reliability", "secondary", "tertiary"]

        query_emb = self.db.embed_text(query, dim=self.config.embedding_dim)

        # 1) Retrieve per-genre from vector DB (with mixed genres present)
        retrieval_by_genre: Dict[str, List[Tuple[DocumentChunk, float]]] = {}
        for g in self.genres:
            items = self.db.search(
                query_embedding=query_emb,
                top_k=self.config.top_k_per_genre,
                filter_genres=[g],
                filter_classifications=classifications,
            )
            retrieval_by_genre[g] = items

        # 2) Update density state over genres based on retrieval evidence
        evidence = self.genre_evidence_from_retrieval(retrieval_by_genre)
        density = DensityState.uniform(self.genres).update_from_evidence(evidence, temp=self.config.fusion_temp)

        # 3) Merge retrieval items (still weighted later by expert + density)
        merged: List[Tuple[DocumentChunk, float]] = []
        for g, items in retrieval_by_genre.items():
            merged.extend(items)

        # de-duplicate by chunk_id keeping best sim
        best_sim: Dict[str, float] = {}
        best_chunk: Dict[str, DocumentChunk] = {}
        for chunk, sim in merged:
            if chunk.doc_id not in best_sim or sim > best_sim[chunk.doc_id]:
                best_sim[chunk.doc_id] = sim
                best_chunk[chunk.doc_id] = chunk

        merged_dedup = [(best_chunk[k], best_sim[k]) for k in best_sim]
        merged_dedup.sort(key=lambda x: x[1], reverse=True)
        merged_dedup = merged_dedup[: self.config.top_k_final]

        # 4) Interpret across experts simultaneously
        interpretations = self.interpret(query, merged_dedup, density)

        # 5) Hyperdimensional fusion into a joint latent understanding
        fused = self.hyperdimensional_fusion(query, interpretations, density)

        return {
            "query": query,
            "retrieval_evidence": evidence,
            "genre_distribution": fused["genre_distribution"],
            "latent_strength": fused["latent_strength"],
            "understanding": fused["top_claims"],
        }


# -----------------------------
# Demo / Example Data
# -----------------------------

def build_demo_db(config: QuantumMultiGenreReaderConfig) -> ToyVectorDB:
    chunks = [
        DocumentChunk(
            doc_id="doc_hist_01",
            title="Treatise on Trade Routes",
            text="The caravan routes expanded after the treaty stabilized borders. Merchants used reliable calendars to time arrivals and reduce losses.",
            genre="history",
            classification="primary",
            embedding=ToyVectorDB.embed_text("Treatise on Trade Routes The caravan routes expanded after the treaty stabilized borders."),
            tags={"domain": "trade"},
        ),
        DocumentChunk(
            doc_id="doc_ml_01",
            title="Model Notes: Consistency and Calibration",
            text="We estimate uncertainty by calibration curves and adjust thresholds to reduce false positives. Consistency checks improve robustness.",
            genre="science",
            classification="high-reliability",
            embedding=ToyVectorDB.embed_text("Model Notes Consistency and Calibration estimate uncertainty by calibration curves."),
            tags={"domain": "ml"},
        ),
        DocumentChunk(
            doc_id="doc_rom_01",
            title="Epistolary Scene of Lost Memory",
            text="I remember the scent of rain when the letter arrived. The words were gentle, but they changed what I believed about us.",
            genre="literature",
            classification="secondary",
            embedding=ToyVectorDB.embed_text("Epistolary Scene of Lost Memory scent of rain letter arrived."),
            tags={"domain": "narrative"},
        ),
        DocumentChunk(
            doc_id="doc_phil_01",
            title="On Knowing: Across Domains",
            text="To know is to connect: we compare claims across disciplines and update beliefs when evidence conflicts.",
            genre="philosophy",
            classification="high-reliability",
            embedding=ToyVectorDB.embed_text("On Knowing Across Domains To know is to connect compare claims across disciplines."),
            tags={"domain": "epistemology"},
        ),
        DocumentChunk(
            doc_id="doc_poetry_01",
            title="Lyric on Patterns",
            text="A hidden pattern sings through many masks: a rhythm that repeats yet becomes new in every telling.",
            genre="poetry",
            classification="secondary",
            embedding=ToyVectorDB.embed_text("Lyric on Patterns hidden pattern sings through many masks rhythm repeats."),
            tags={"domain": "pattern"},
        ),
        DocumentChunk(
            doc_id="doc_hist_02",
            title="Chronicle of Scientific Exchange",
            text="Scholars traveled between courts, translating methods and cross-checking results with earlier reports.",
            genre="history",
            classification="secondary",
            embedding=ToyVectorDB.embed_text("Chronicle of Scientific Exchange Scholars traveled translating methods cross-checking results."),
            tags={"domain": "scholarly exchange"},
        ),
        DocumentChunk(
            doc_id="doc_ml_02",
            title="Retrieval Systems Design",
            text="Use embeddings to retrieve semantically related chunks, then fuse evidence to answer. Multi-view fusion reduces brittleness.",
            genre="science",
            classification="primary",
            embedding=ToyVectorDB.embed_text("Retrieval Systems Design Use embeddings to retrieve semantically related chunks fuse evidence answer."),
            tags={"domain": "retrieval"},
        ),
    ]
    return ToyVectorDB(chunks=chunks)


if __name__ == "__main__":
    cfg = QuantumMultiGenreReaderConfig()
    db = build_demo_db(cfg)

    genres = ["history", "science", "literature", "philosophy", "poetry"]
    reader = QuantumMultiGenreReader(db, genres=genres, config=cfg)

    query = "How do we combine evidence from different sources and keep understanding consistent?"
    result = reader.read_understand(query)

    # Pretty print (no external libs)
    import json
    print(json.dumps(result, indent=2, ensure_ascii=False))
