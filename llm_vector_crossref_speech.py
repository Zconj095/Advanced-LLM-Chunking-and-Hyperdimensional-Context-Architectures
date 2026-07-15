"""
llm_vector_crossref_speech.py

Concept:
- An LLM-like "agent" searches a vector database for relevant chunks.
- It cross-references retrieved chunks for consistency & corroboration.
- It then generates an answer.
- It vocalizes the answer using text-to-speech.

This is a runnable concept scaffold (with an in-memory vector DB fallback)
so you can plug in a real embedding model + vector DB (FAISS / Pinecone /
Milvus / Qdrant) later.

Run:
  pip install numpy scikit-learn pyttsx3

Optional:
  pip install openai  (if you want to swap in a real LLM)

Author: quantum-ish agent scaffold (no magic, just algorithms)
"""

from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple, Any, Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

# -----------------------------
# Text-to-speech (TTS)
# -----------------------------
try:
    import pyttsx3
    _TTS_OK = True
except Exception:
    _TTS_OK = False


def speak(text: str, rate: int = 190, volume: float = 1.0):
    """Vocalize using pyttsx3 if available; otherwise print only."""
    text = text.strip()
    if not text:
        return

    if not _TTS_OK:
        print("[TTS unavailable] ", text)
        return

    engine = pyttsx3.init()
    engine.setProperty("rate", rate)
    engine.setProperty("volume", volume)
    engine.say(text)
    engine.runAndWait()


# -----------------------------
# Embeddings + Vector DB (Fallback)
# -----------------------------
class InMemoryVectorDB:
    """
    Tiny in-memory vector DB using TF-IDF.
    Replace this with a real vector database for production.
    """

    def __init__(self, docs: List[Dict[str, Any]]):
        """
        docs: list of {"id": str, "text": str, "meta": dict}
        """
        self.docs = docs
        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=50_000)
        self.doc_texts = [d["text"] for d in docs]
        self.X = self.vectorizer.fit_transform(self.doc_texts).astype(np.float32)
        self.X_dense = self.X.toarray().astype(np.float32)  # for simple cosine

        # Pre-normalize for cosine similarity
        self.norms = np.linalg.norm(self.X_dense, axis=1) + 1e-9

    def embed(self, text: str) -> np.ndarray:
        v = self.vectorizer.transform([text]).toarray().astype(np.float32)[0]
        return v

    def search(
        self,
        query: str,
        top_k: int = 6,
        min_score: float = 0.08
    ) -> List[Tuple[float, Dict[str, Any]]]:
        q = self.embed(query)
        q_norm = np.linalg.norm(q) + 1e-9
        sims = (self.X_dense @ q) / (self.norms * q_norm)

        idx = np.argsort(-sims)[: top_k * 3]  # oversample then filter
        results = []
        for i in idx:
            score = float(sims[i])
            if score >= min_score:
                results.append((score, self.docs[i]))
            if len(results) >= top_k:
                break
        return results


# -----------------------------
# Cross-reference scoring
# -----------------------------
def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


def extract_claimish_phrases(text: str, max_phrases: int = 10) -> List[str]:
    """
    Light heuristic: grab sentences-like segments and keyword-y fragments.
    In production: use an information extraction model.
    """
    text = text.strip()
    sentences = re.split(r"(?<=[.!?])\s+", text)
    phrases = [normalize_text(x) for x in sentences if len(x) > 25]

    # Fallback: keyword fragments
    if len(phrases) < 3:
        words = normalize_text(text).split()
        keywords = [w for w in words if len(w) > 4]
        phrases = [" ".join(keywords[i:i+8]) for i in range(0, min(len(keywords), 40), 8)]

    # Deduplicate while preserving order
    seen = set()
    out = []
    for p in phrases:
        p = p.strip()
        if p and p not in seen:
            seen.add(p)
            out.append(p)
        if len(out) >= max_phrases:
            break
    return out[:max_phrases]


def cross_reference(
    retrieved: List[Tuple[float, Dict[str, Any]]],
    query: str
) -> Dict[str, Any]:
    """
    Compute corroboration: overlap between retrieved "claimish phrases".
    Output includes:
    - ranked chunks
    - corroboration confidence
    - contradictions (very naive placeholder)
    """

    # Create phrase set
    query_phrases = set(extract_claimish_phrases(query, max_phrases=6))

    chunk_phrases: List[Tuple[int, str]] = []
    for i, (_, doc) in enumerate(retrieved):
        phrases = extract_claimish_phrases(doc["text"])
        for p in phrases:
            chunk_phrases.append((i, p))

    # Build phrase overlap graph score
    # corroboration if multiple chunks share similar phrase stems (naive)
    # Here: use token overlap.
    def token_set(s: str) -> set:
        return set(re.findall(r"[a-zA-Z0-9]+", s.lower()))

    phrase_tokens = [(i, p, token_set(p)) for (i, p) in chunk_phrases]

    # For each pair, compute overlap
    n = len(retrieved)
    pair_overlaps = np.zeros((n, n), dtype=np.float32)

    for a in range(len(phrase_tokens)):
        i, p_i, tok_i = phrase_tokens[a]
        for b in range(a + 1, len(phrase_tokens)):
            j, p_j, tok_j = phrase_tokens[b]
            if i == j:
                continue
            inter = len(tok_i.intersection(tok_j))
            union = len(tok_i.union(tok_j)) + 1e-9
            jac = inter / union
            if jac > 0.16:  # threshold
                pair_overlaps[i, j] = max(pair_overlaps[i, j], jac)
                pair_overlaps[j, i] = max(pair_overlaps[j, i], jac)

    # corroboration confidence: average of top correlations
    triu = []
    for i in range(n):
        for j in range(i + 1, n):
            if pair_overlaps[i, j] > 0:
                triu.append(pair_overlaps[i, j])

    corroboration = float(np.mean(triu)) if triu else 0.0

    # score each chunk by:
    # - retrieval similarity
    # - plus how connected it is to others
    # - plus overlap with query-phrases
    sims = np.array([score for score, _ in retrieved], dtype=np.float32)
    connectivity = np.sum(pair_overlaps > 0, axis=1).astype(np.float32)

    # query overlap term
    chunk_to_query = np.zeros(n, dtype=np.float32)
    for idx, (_, doc) in enumerate(retrieved):
        phrases = extract_claimish_phrases(doc["text"])
        overlap = 0
        for p in phrases:
            if any(qp in p or p in qp for qp in query_phrases):
                overlap += 1
        chunk_to_query[idx] = overlap

    # Combined ranking
    # Note: weights are tunable
    combined = sims * 0.65 + connectivity * 0.08 + chunk_to_query * 0.08

    ranked_indices = list(np.argsort(-combined))
    ranked = []
    for r_i in ranked_indices:
        ranked.append({
            "rank_score": float(combined[r_i]),
            "retrieval_score": float(sims[r_i]),
            "doc": retrieved[r_i][1]
        })

    return {
        "corroboration_confidence": corroboration,
        "ranked_chunks": ranked,
        "pair_overlaps": pair_overlaps
    }


# -----------------------------
# "LLM" generation scaffold
# -----------------------------
@dataclass
class GenerationConfig:
    max_chunks: int = 4
    style: str = "concise"  # or "thorough"
    temperature: float = 0.2


class LocalPseudoLLM:
    """
    A placeholder "LLM" that synthesizes an answer from chunks.
    Swap this with a real LLM call if desired.
    """

    def generate(self, query: str, ranked_chunks: List[Dict[str, Any]], cfg: GenerationConfig) -> str:
        top = ranked_chunks[: cfg.max_chunks]

        # Heuristic summarizer: stitch key sentences from top chunks
        bullets = []
        for i, item in enumerate(top, 1):
            text = item["doc"]["text"].strip()
            sentences = re.split(r"(?<=[.!?])\s+", text)
            sentence_pick = ""
            # pick the first "meaningful" sentence
            for s in sentences:
                if len(s) >= 50:
                    sentence_pick = s.strip()
                    break
            if not sentence_pick:
                sentence_pick = sentences[0].strip() if sentences else text[:240]
            bullets.append(f"{i}. {sentence_pick}")

        conf = ranked_chunks[0].get("rank_score", 0.0) if ranked_chunks else 0.0
        tone = "Here’s the cross-referenced answer (synthesized from multiple chunks):"
        if cfg.style == "concise":
            tone = "Answer (cross-referenced):"

        answer = [tone, f"Query: {query}"]
        answer += bullets
        answer.append(f"\nConfidence heuristic: {conf:.3f}")
        return "\n".join(answer)


# -----------------------------
# Agent wrapper
# -----------------------------
class VectorSearchCrossRefSpeechAgent:
    def __init__(self, vector_db: InMemoryVectorDB, llm: Optional[Any] = None):
        self.vector_db = vector_db
        self.llm = llm or LocalPseudoLLM()

    def answer(
        self,
        query: str,
        top_k: int = 7,
        min_score: float = 0.08,
        gen_cfg: Optional[GenerationConfig] = None,
        speak_out: bool = True
    ) -> Dict[str, Any]:
        gen_cfg = gen_cfg or GenerationConfig()

        t0 = time.time()
        retrieved = self.vector_db.search(query=query, top_k=top_k, min_score=min_score)
        cross = cross_reference(retrieved=retrieved, query=query)
        ranked_chunks = cross["ranked_chunks"]

        text = self.llm.generate(query=query, ranked_chunks=ranked_chunks, cfg=gen_cfg)

        elapsed = time.time() - t0

        if speak_out:
            speak(text)

        return {
            "query": query,
            "retrieved": [
                {"score": s, "id": d.get("id"), "meta": d.get("meta"), "text": d.get("text")}
                for s, d in retrieved
            ],
            "cross_reference": {
                "corroboration_confidence": cross["corroboration_confidence"],
                "top_chunks": ranked_chunks[: gen_cfg.max_chunks]
            },
            "answer_text": text,
            "latency_sec": elapsed
        }


# -----------------------------
# Demo
# -----------------------------
def build_demo_db() -> InMemoryVectorDB:
    docs = [
        {
            "id": "d1",
            "text": (
                "Vector databases support similarity search by embedding documents into vectors. "
                "Queries are embedded into the same space, and nearest neighbors are retrieved using cosine similarity."
            ),
            "meta": {"topic": "vector-db", "source": "guide-1"}
        },
        {
            "id": "d2",
            "text": (
                "Cross-referencing retrieved passages can improve response quality: if multiple chunks agree on key claims, "
                "the system gains corroboration confidence. Contradictions may indicate retrieval errors or ambiguity."
            ),
            "meta": {"topic": "cross-reference", "source": "guide-2"}
        },
        {
            "id": "d3",
            "text": (
                "Text-to-speech (TTS) converts generated text into audible speech. A pipeline typically generates text, "
                "then passes it to a speech engine such as pyttsx3."
            ),
            "meta": {"topic": "tts", "source": "guide-3"}
        },
        {
            "id": "d4",
            "text": (
                "A retrieval-augmented generation (RAG) system first retrieves relevant context, then conditions an LLM on that context. "
                "This reduces hallucinations and grounds answers in external knowledge."
            ),
            "meta": {"topic": "RAG", "source": "guide-4"}
        },
        {
            "id": "d5",
            "text": (
                "Cosine similarity is computed as the dot product of normalized vectors. It measures angular closeness in embedding space, "
                "often correlating with semantic similarity."
            ),
            "meta": {"topic": "similarity-metrics", "source": "guide-5"}
        },
    ]
    return InMemoryVectorDB(docs=docs)


def main():
    db = build_demo_db()
    agent = VectorSearchCrossRefSpeechAgent(vector_db=db)

    query = "How does a retrieval system use a vector database to answer questions, and can it speak the result?"
    res = agent.answer(
        query=query,
        top_k=6,
        min_score=0.05,
        gen_cfg=GenerationConfig(max_chunks=4, style="concise"),
        speak_out=True
    )

    print("\n--- FINAL TEXT ---\n")
    print(res["answer_text"])


if __name__ == "__main__":
    main()
