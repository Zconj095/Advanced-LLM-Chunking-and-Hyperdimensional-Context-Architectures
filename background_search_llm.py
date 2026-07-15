# background_search_llm.py
"""
Concept: An LLM that performs background search across files before answering.

This file provides a practical, game-design-ready architecture:
1) Index/search over a local folder (or provided files)
2) Retrieve relevant chunks
3) Compose an answer prompt using retrieved evidence
4) (Simulated) generate response

Run:
  python background_search_llm.py "your question here"

Dependencies (optional):
  pip install sentence-transformers faiss-cpu
If not installed, it falls back to a simple keyword search.
"""

from __future__ import annotations

import os
import re
import sys
import math
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

# -----------------------------
# Config
# -----------------------------

DEFAULT_MAX_CHUNKS = 8
CHUNK_SIZE = 900       # characters
CHUNK_OVERLAP = 150    # characters


# -----------------------------
# Utilities
# -----------------------------

def read_text_file(path: str) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception:
        return ""

def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []
    chunks = []
    start = 0
    while start < len(text):
        end = min(len(text), start + chunk_size)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == len(text):
            break
        start = end - overlap
        if start < 0:
            start = 0
    return chunks

def normalize(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\s+", " ", s).strip()
    return s


# -----------------------------
# Retrieval layer
# -----------------------------

@dataclass
class RetrievedChunk:
    path: str
    chunk_id: int
    chunk: str
    score: float


class Retriever:
    """
    Two modes:
    - Semantic: sentence-transformers + faiss (if installed)
    - Fallback: keyword scoring
    """

    def __init__(self, root_dir: str, extensions: Optional[Tuple[str, ...]] = None):
        self.root_dir = root_dir
        self.extensions = extensions or (".txt", ".md", ".py", ".json", ".csv")
        self.paths: List[str] = []
        self.chunks: List[Tuple[str, int, str]] = []  # (path, chunk_id, chunk_text)

        # Semantic backend (optional)
        self.use_semantic = False
        self._embedder = None
        self._faiss = None
        self._index = None
        self._dim = None

        self._build_index()

    def _iter_files(self) -> List[str]:
        matches = []
        for dirpath, _, filenames in os.walk(self.root_dir):
            for fn in filenames:
                if self.extensions and not any(fn.lower().endswith(ext) for ext in self.extensions):
                    continue
                matches.append(os.path.join(dirpath, fn))
        return matches

    def _build_index(self):
        self.paths = self._iter_files()
        all_chunks: List[Tuple[str, int, str]] = []

        for p in self.paths:
            text = read_text_file(p)
            for i, c in enumerate(chunk_text(text)):
                all_chunks.append((p, i, c))

        self.chunks = all_chunks

        # Try semantic mode
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            import faiss  # type: ignore

            # Lightweight model choice; you can swap for better ones.
            self._embedder = SentenceTransformer("all-MiniLM-L6-v2")
            embeddings = self._embedder.encode(
                [c[2] for c in self.chunks],
                show_progress_bar=True,
                normalize_embeddings=True
            )
            embeddings = embeddings.astype("float32")

            dim = embeddings.shape[1]
            index = faiss.IndexFlatIP(dim)  # cosine similarity if normalized
            index.add(embeddings)

            self._faiss = faiss
            self._index = index
            self._dim = dim
            self.use_semantic = True
            print(f"[Retriever] Semantic indexing enabled. chunks={len(self.chunks)} dim={dim}")
        except Exception as e:
            self.use_semantic = False
            print(f"[Retriever] Semantic indexing disabled ({e}). Using keyword fallback. chunks={len(self.chunks)}")

    def search(self, query: str, top_k: int = DEFAULT_MAX_CHUNKS) -> List[RetrievedChunk]:
        if not query.strip() or not self.chunks:
            return []

        if self.use_semantic:
            q_emb = self._embedder.encode([query], normalize_embeddings=True).astype("float32")
            scores, idxs = self._index.search(q_emb, min(top_k, len(self.chunks)))
            results: List[RetrievedChunk] = []
            for score, idx in zip(scores[0], idxs[0]):
                p, chunk_id, ctext = self.chunks[idx]
                results.append(RetrievedChunk(path=p, chunk_id=int(chunk_id), chunk=ctext, score=float(score)))
            return sorted(results, key=lambda r: r.score, reverse=True)

        # Keyword fallback
        qn = normalize(query)
        q_tokens = [t for t in re.findall(r"[a-z0-9_]+", qn) if len(t) > 2]
        if not q_tokens:
            q_tokens = [qn]

        results: List[RetrievedChunk] = []
        for p, chunk_id, ctext in self.chunks:
            cn = normalize(ctext)
            # simple scoring: token matches weighted by frequency
            score = 0.0
            for tok in q_tokens:
                if tok in cn:
                    score += 1.0
                    score += cn.count(tok) * 0.2
            if score > 0:
                results.append(RetrievedChunk(path=p, chunk_id=chunk_id, chunk=ctext, score=score))

        results.sort(key=lambda r: r.score, reverse=True)
        return results[:top_k]


# -----------------------------
# “LLM” layer (simulated)
# -----------------------------

def build_answer_prompt(question: str, evidence: List[RetrievedChunk]) -> str:
    evidence_blocks = []
    for i, ev in enumerate(evidence, 1):
        evidence_blocks.append(
            f"[Evidence {i}] (source={ev.path}, chunk={ev.chunk_id}, score={ev.score:.3f})\n"
            f"{ev.chunk}\n"
        )

    evidence_text = "\n".join(evidence_blocks).strip()
    return (
        "You are an assistant. You must use the provided evidence.\n"
        "If evidence is insufficient, say so.\n\n"
        f"QUESTION:\n{question}\n\n"
        f"EVIDENCE:\n{evidence_text}\n\n"
        "ANSWER:\n"
    )

def simulated_llm_generate(prompt: str) -> str:
    """
    Replace this with a real LLM call (OpenAI, local, etc.).
    For demonstration: extract a short answer by looking for overlap.
    """
    # Minimal heuristic: list top evidence headings/snippets.
    m = re.search(r"EVIDENCE:\n(.*)\n\nANSWER:\n", prompt, re.S)
    evidence = m.group(1).strip() if m else ""
    # Return a "composed" response:
    return (
        "Based on the retrieved evidence, here’s the best-supported answer:\n\n"
        f"{evidence[:800].rstrip()}\n\n"
        "— End of supported summary. (In a real system, the LLM would synthesize precisely.)"
    )


# -----------------------------
# Orchestrator: background search -> answer
# -----------------------------

class BackgroundSearchQA:
    def __init__(self, root_dir: str):
        self.retriever = Retriever(root_dir=root_dir)

    def answer(self, question: str, top_k: int = DEFAULT_MAX_CHUNKS) -> Dict[str, object]:
        evidence = self.retriever.search(question, top_k=top_k)
        prompt = build_answer_prompt(question=question, evidence=evidence)

        # In production: call the LLM with `prompt`
        response_text = simulated_lllm_generate(prompt)

        return {
            "question": question,
            "retrieved": [
                {"path": e.path, "chunk_id": e.chunk_id, "score": e.score, "preview": e.chunk[:220]}
                for e in evidence
            ],
            "prompt_preview": prompt[:1200],
            "answer": response_text,
        }


# -----------------------------
# CLI
# -----------------------------

def main():
    if len(sys.argv) < 2:
        print("Usage: python background_search_llm.py \"your question here\"")
        sys.exit(1)

    question = sys.argv[1]
    # Default search root: current directory
    root_dir = os.getcwd()

    qa = BackgroundSearchQA(root_dir=root_dir)
    result = qa.answer(question, top_k=DEFAULT_MAX_CHUNKS)

    print("\n=== ANSWER ===\n")
    print(result["answer"])
    print("\n=== RETRIEVED EVIDENCE (preview) ===\n")
    for item in result["retrieved"]:
        print(f"- {item['path']} (chunk={item['chunk_id']}, score={item['score']:.3f}) :: {item['preview'].replace(chr(10),' ')}...")

if __name__ == "__main__":
    main()
