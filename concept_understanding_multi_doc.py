# concept_understanding_multi_doc.py
# Purpose:
#   - Build an embedding-based "concept understanding" index over TEXT-ONLY documents
#   - Detect which concepts (clusters) appear across multiple documents
#   - Provide a simple vector database (in-memory) and optional persistent storage
#
# Notes:
#   - This file assumes you have ONLY text documents.
#   - Uses sentence-transformers for embeddings.
#   - Uses FAISS if available for fast similarity search; otherwise falls back to sklearn.
#   - "Concepts" are discovered via clustering over document-chunk embeddings.
#   - Cross-document usage is computed as: concept appears in >= N distinct docs.
#
# Install:
#   pip install sentence-transformers numpy scikit-learn
#   pip install faiss-cpu  # optional (for speed)
#
# Run:
#   python concept_understanding_multi_doc.py
#
# Customize:
#   - Provide documents in load_documents()
#   - Adjust chunking + clustering parameters

from __future__ import annotations

import os
import json
import math
from dataclasses import dataclass
from typing import List, Dict, Any, Tuple, Optional

import numpy as np

from sklearn.cluster import KMeans
from sklearn.preprocessing import normalize

try:
    import faiss  # type: ignore
    _FAISS_AVAILABLE = True
except Exception:
    _FAISS_AVAILABLE = False

try:
    from sentence_transformers import SentenceTransformer  # type: ignore
except Exception as e:
    raise RuntimeError(
        "sentence-transformers is required. Install with: pip install sentence-transformers"
    ) from e


# -----------------------------
# Data structures
# -----------------------------

@dataclass
class TextDocument:
    doc_id: str
    text: str
    metadata: Dict[str, Any]


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


@dataclass
class Concept:
    concept_id: int
    label: str
    centroid: np.ndarray
    doc_ids: List[str]
    support_docs: int


# -----------------------------
# Chunking (text-only)
# -----------------------------

def simple_chunk_text(text: str, chunk_size_chars: int = 1200, overlap_chars: int = 200) -> List[str]:
    """
    Chunk by character length. Fast and deterministic; good for a starting point.
    For production, you may replace with token-based chunking.
    """
    text = text.strip()
    if not text:
        return []
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(n, start + chunk_size_chars)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == n:
            break
        start = max(0, end - overlap_chars)
    return chunks


# -----------------------------
# Document loading (edit this)
# -----------------------------

def load_documents() -> List[TextDocument]:
    """
    Example documents. Replace this with loading from your corpus.
    """
    samples = [
        TextDocument(
            doc_id="doc_001",
            text=(
                "Understanding is the ability to connect ideas across different contexts. "
                "In learning systems, embeddings capture semantic meaning. "
                "When multiple documents mention the same theme, we can detect shared concepts."
            ),
            metadata={"source": "sample"}
        ),
        TextDocument(
            doc_id="doc_002",
            text=(
                "Semantic search uses vector embeddings. Clustering similar vectors reveals topics. "
                "Cross-document concept discovery identifies recurring themes across documents."
            ),
            metadata={"source": "sample"}
        ),
        TextDocument(
            doc_id="doc_003",
            text=(
                "If you want to understand documents, you can embed text chunks and index them. "
                "Vector databases support similarity queries. Concepts can be represented by centroids "
                "and we can track which documents support each concept."
            ),
            metadata={"source": "sample"}
        ),
    ]
    return samples


# -----------------------------
# Embedding + Vector DB
# -----------------------------

class EmbeddingVectorDB:
    """
    Minimal vector database for text chunks:
      - Stores embeddings for chunk objects
      - Supports similarity search
      - Can use FAISS if installed
    """
    def __init__(self, embedding_model: str = "all-MiniLM-L6-v2"):
        self.model = SentenceTransformer(embedding_model)
        self.chunk_ids: List[str] = []
        self.doc_ids: List[str] = []
        self.texts: List[str] = []
        self.embeddings: Optional[np.ndarray] = None
        self.index = None

    def build(self, chunks: List[Chunk], batch_size: int = 32) -> None:
        self.chunk_ids = [c.chunk_id for c in chunks]
        self.doc_ids = [c.doc_id for c in chunks]
        self.texts = [c.text for c in chunks]

        embs = self.model.encode(
            self.texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True
        ).astype(np.float32)

        self.embeddings = embs

        if _FAISS_AVAILABLE:
            dim = embs.shape[1]
            self.index = faiss.IndexFlatIP(dim)  # inner product because embeddings are normalized
            self.index.add(embs)
        else:
            self.index = None

    def query(self, query_text: str, top_k: int = 8) -> List[Tuple[str, float]]:
        if self.embeddings is None:
            raise ValueError("Vector DB not built yet.")

        q = self.model.encode([query_text], normalize_embeddings=True).astype(np.float32)
        q = q[0]

        if self.index is not None:
            scores, idxs = self.index.search(q.reshape(1, -1), top_k)
            scores = scores[0].tolist()
            idxs = idxs[0].tolist()
        else:
            # brute force cosine similarity (embeddings normalized => dot product)
            sims = np.dot(self.embeddings, q)
            idxs = np.argsort(-sims)[:top_k].tolist()
            scores = sims[idxs].tolist()

        results = [(self.chunk_ids[i], float(scores[j])) for j, i in enumerate(idxs)]
        return results


# -----------------------------
# Concept discovery via clustering
# -----------------------------

def discover_concepts(
    chunks: List[Chunk],
    chunk_embeddings: np.ndarray,
    n_concepts: int = 8,
    random_state: int = 42
) -> List[Concept]:
    """
    Discover "concepts" by clustering chunk embeddings.
    Each cluster => a concept.
    Cross-document usage => documents that contain chunks in that cluster.
    """
    if len(chunks) < n_concepts:
        n_concepts = max(1, len(chunks))

    # KMeans on normalized embeddings works fine; we already normalize upstream.
    km = KMeans(n_clusters=n_concepts, n_init="auto", random_state=random_state)
    labels = km.fit_predict(chunk_embeddings)

    # Normalize centroids for consistent similarity geometry
    centroids = km.cluster_centers_.astype(np.float32)
    centroids = normalize(centroids, norm="l2")

    # Map concept -> doc_ids
    concept_docs: Dict[int, set] = {i: set() for i in range(n_concepts)}
    for c, lab in zip(chunks, labels):
        concept_docs[int(lab)].add(c.doc_id)

    # Create concept labels (lightweight heuristic)
    # In a real system, you'd use a small LLM or keyword extraction.
    # Here we choose the most representative chunk text (closest to centroid).
    concept_representative_text: Dict[int, str] = {i: "" for i in range(n_concepts)}
    concept_best_score: Dict[int, float] = {i: -1e9 for i in range(n_concepts)}

    for c, lab, emb in zip(chunks, labels, chunk_embeddings):
        cent = centroids[int(lab)]
        score = float(np.dot(emb, cent))  # cosine similarity since normalized
        if score > concept_best_score[int(lab)]:
            concept_best_score[int(lab)] = score
            concept_representative_text[int(lab)] = c.text

    concepts: List[Concept] = []
    for i in range(n_concepts):
        doc_list = sorted(list(concept_docs[i]))
        label = concept_representative_text[i].strip().replace("\n", " ")
        label = (label[:80] + "...") if len(label) > 80 else label
        concepts.append(
            Concept(
                concept_id=i,
                label=label,
                centroid=centroids[i],
                doc_ids=doc_list,
                support_docs=len(doc_list)
            )
        )
    return sorted(concepts, key=lambda x: (-x.support_docs, x.concept_id))


def compute_cross_document_support(concepts: List[Concept], min_docs: int = 2) -> List[Concept]:
    """
    Keep only concepts that appear in multiple documents.
    """
    return [c for c in concepts if c.support_docs >= min_docs]


# -----------------------------
# Main pipeline
# -----------------------------

def build_concept_index(
    embedding_model: str = "all-MiniLM-L6-v2",
    chunk_size_chars: int = 1200,
    overlap_chars: int = 200,
    n_concepts: int = 8,
    min_docs_for_concept: int = 2
) -> Dict[str, Any]:
    docs = load_documents()

    # Chunk all documents
    chunks: List[Chunk] = []
    for doc in docs:
        parts = simple_chunk_text(doc.text, chunk_size_chars, overlap_chars)
        for j, p in enumerate(parts):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc.doc_id}_chunk_{j}",
                    doc_id=doc.doc_id,
                    text=p
                )
            )

    # Build embeddings
    db = EmbeddingVectorDB(embedding_model=embedding_model)
    db.build(chunks)

    # Pull embeddings for clustering
    if db.embeddings is None:
        raise RuntimeError("Embeddings missing after build().")

    # Discover concept clusters
    concepts = discover_concepts(
        chunks=chunks,
        chunk_embeddings=db.embeddings,
        n_concepts=n_concepts
    )

    # Filter by cross-document usage
    cross_doc_concepts = compute_cross_document_support(concepts, min_docs=min_docs_for_concept)

    # Output a compact report
    report = {
        "num_documents": len(docs),
        "num_chunks": len(chunks),
        "num_concepts": len(concepts),
        "min_docs_for_concept": min_docs_for_concept,
        "cross_document_concepts": [
            {
                "concept_id": c.concept_id,
                "label_preview": c.label,
                "support_docs": c.support_docs,
                "doc_ids": c.doc_ids,
            }
            for c in cross_doc_concepts
        ],
    }
    return report


if __name__ == "__main__":
    result = build_concept_index(
        embedding_model="all-MiniLM-L6-v2",
        chunk_size_chars=900,
        overlap_chars=150,
        n_concepts=6,
        min_docs_for_concept=2
    )
    print(json.dumps(result, indent=2, ensure_ascii=False))

    # Example: similarity query (optional)
    # (If you want, you can wire this into an API.)
    # docs = load_documents()
    # db = EmbeddingVectorDB()
    # ... build and db.query() ...
