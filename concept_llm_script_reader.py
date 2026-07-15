"""
concept_llm_script_reader.py

A conceptual demo of an “LLM” that:
  1) reads an entire script (typically very large, e.g., >8000 lines)
  2) vocalizes speech (text-to-speech style interface)
  3) answers questions about that script

This is intentionally designed as a blueprint for game/AI prototyping:
- It includes a chunking + indexing pipeline (RAG-style).
- It includes a “speech” interface (real TTS if available; otherwise prints).
- It can be swapped with a real LLM provider.
"""

from __future__ import annotations

import os
import re
import math
import time
import queue
import hashlib
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional, Iterable


# =========================
# Speech / Vocalization
# =========================

class SpeechEngine:
    """
    Minimal speech layer.
    If you install pyttsx3 you can enable real TTS.
    Otherwise it will just print to the console.
    """
    def __init__(self, enabled: bool = True, rate: int = 180):
        self.enabled = enabled
        self.rate = rate
        self._tts = None
        if enabled:
            try:
                import pyttsx3  # type: ignore
                self._tts = pyttsx3.init()
                self._tts.setProperty("rate", rate)
            except Exception:
                self._tts = None

    def speak(self, text: str) -> None:
        if not self.enabled:
            return
        if self._tts is None:
            print(f"[SPEAK] {text}")
        else:
            self._tts.say(text)
            self._tts.runAndWait()


# =========================
# “Tokenizer” / Text Utilities
# =========================

def read_text_file(path: str, encoding: str = "utf-8") -> str:
    with open(path, "r", encoding=encoding, errors="replace") as f:
        return f.read()


def normalize_whitespace(s: str) -> str:
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


# =========================
# Chunking + “Index”
# =========================

@dataclass
class Chunk:
    id: str
    start_line: int
    end_line: int
    text: str


def compute_chunk_id(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()[:16]


def chunk_by_lines(
    script_text: str,
    chunk_line_count: int = 200,
    overlap_lines: int = 30,
) -> List[Chunk]:
    """
    Chunk a large script by lines to preserve "where the answer is".
    """
    lines = script_text.splitlines()
    n = len(lines)
    chunks: List[Chunk] = []

    if n == 0:
        return chunks

    step = max(1, chunk_line_count - overlap_lines)
    for start in range(0, n, step):
        end = min(n, start + chunk_line_count)
        chunk_lines = lines[start:end]
        chunk_text = "\n".join(chunk_lines).strip()
        if not chunk_text:
            continue

        cid = compute_chunk_id(chunk_text)
        chunks.append(
            Chunk(
                id=cid,
                start_line=start + 1,
                end_line=end,
                text=chunk_text,
            )
        )
        if end >= n:
            break
    return chunks


# =========================
# Retrieval (Simple Embedding Substitute)
# =========================

class SimpleTfidfEmbedder:
    """
    Pure-Python TF-IDF-ish retrieval without external deps.
    For real use, replace with a real embedding model.
    """
    def __init__(self):
        self.vocab: Dict[str, int] = {}
        self.idf: List[float] = []
        self._fitted = False

    def _tokenize(self, s: str) -> List[str]:
        s = s.lower()
        # code-ish tokens + words
        return re.findall(r"[a-zA-Z_]\w*|\d+|==|!=|<=|>=|->|::|[{}()\[\];.,:+\-*/=<>]", s)

    def fit(self, documents: List[str]) -> None:
        doc_tokens = []
        df: Dict[str, int] = {}

        for doc in documents:
            tokens = set(self._tokenize(doc))
            doc_tokens.append(tokens)
            for t in tokens:
                df[t] = df.get(t, 0) + 1

        self.vocab = {t: i for i, t in enumerate(sorted(df.keys()))}
        N = max(1, len(documents))
        self.idf = [0.0] * len(self.vocab)
        for t, i in self.vocab.items():
            dfi = df.get(t, 0)
            self.idf[i] = math.log((N + 1) / (dfi + 1)) + 1.0
        self._fitted = True

    def transform(self, documents: List[str]) -> List[List[float]]:
        """
        Returns sparse vectors as dense-ish lists of floats for simplicity.
        For large vocab, consider sparse dicts in production.
        """
        if not self._fitted:
            raise RuntimeError("Embedder not fitted.")

        vectors: List[List[float]] = []
        for doc in documents:
            tokens = self._tokenize(doc)
            tf: Dict[str, int] = {}
            for t in tokens:
                if t in self.vocab:
                    tf[t] = tf.get(t, 0) + 1
            vec = [0.0] * len(self.vocab)
            for t, c in tf.items():
                idx = self.vocab[t]
                vec[idx] = c * self.idf[idx]
            vectors.append(vec)
        return vectors

    @staticmethod
    def cosine_sim(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0 or nb == 0:
            return 0.0
        return dot / (na * nb)

    def search(self, query: str, chunk_texts: List[str], chunk_vectors: List[List[float]], top_k: int = 5) -> List[Tuple[int, float]]:
        qvec = self.transform([query])[0]
        scored = []
        for i, v in enumerate(chunk_vectors):
            scored.append((i, self.cosine_sim(qvec, v)))
        scored.sort(key=lambda x: x[1], reverse=True)
        return scored[:top_k]


# =========================
# LLM Interface (Replace with real model)
# =========================

class LLMClient:
    """
    Conceptual LLM. Replace with an actual API call if desired.
    """
    def __init__(self, mode: str = "stub"):
        self.mode = mode

    def answer(self, question: str, context: str) -> str:
        # Stub: in real code you'd call your LLM here.
        # This tries to be "helpful" by extracting likely lines and phrasing.
        if self.mode == "stub":
            # Very light heuristic: show where context matches query keywords.
            keywords = [k for k in re.findall(r"[a-zA-Z_]\w*", question.lower()) if len(k) >= 3]
            hit_lines = []
            for line in context.splitlines():
                l = line.lower()
                if any(k in l for k in keywords):
                    hit_lines.append(line)
                if len(hit_lines) >= 10:
                    break

            if hit_lines:
                return (
                    f"Based on the script context, I found likely relevant lines:\n"
                    + "\n".join(hit_lines)
                    + "\n\n(Concept demo: replace stub with a real LLM for higher fidelity.)"
                )

            return (
                "I searched the provided script context but couldn't find strong matches. "
                "In a real implementation, the model would reason over the entire retrieved context."
            )

        raise NotImplementedError("Only stub mode is implemented in this blueprint.")


# =========================
# “Read entire script” Orchestrator
# =========================

@dataclass
class ScriptIndex:
    chunks: List[Chunk]
    chunk_texts: List[str]
    embedder: SimpleTfidfEmbedder
    chunk_vectors: List[List[float]]


def build_index(script_text: str) -> ScriptIndex:
    script_text = normalize_whitespace(script_text)
    chunks = chunk_by_lines(script_text, chunk_line_count=200, overlap_lines=30)
    chunk_texts = [c.text for c in chunks]

    embedder = SimpleTfidfEmbedder()
    embedder.fit(chunk_texts)
    chunk_vectors = embedder.transform(chunk_texts)

    return ScriptIndex(
        chunks=chunks,
        chunk_texts=chunk_texts,
        embedder=embedder,
        chunk_vectors=chunk_vectors,
    )


def retrieve_context(index: ScriptIndex, question: str, top_k: int = 5, max_chars: int = 6000) -> Tuple[str, List[Chunk]]:
    scored = index.embedder.search(question, index.chunk_texts, index.chunk_vectors, top_k=top_k)
    best_ids = [i for i, _ in scored]
    selected = [index.chunks[i] for i in best_ids]

    # Concatenate with boundaries while respecting max_chars
    parts = []
    used_chars = 0
    for c in selected:
        header = f"\n--- CHUNK {c.id} (lines {c.start_line}-{c.end_line}) ---\n"
        body = c.text
        add = header + body
        if used_chars + len(add) > max_chars:
            break
        parts.append(add)
        used_chars += len(add)

    context = "\n".join(parts).strip()
    return context, selected


# =========================
# CLI Loop
# =========================

def run_qa(script_path: str, speech: bool = True) -> None:
    if not os.path.exists(script_path):
        raise FileNotFoundError(script_path)

    print(f"Loading script: {script_path}")
    t0 = time.time()
    text = read_text_file(script_path)
    text = normalize_whitespace(text)
    print(f"Script size: {len(text):,} chars")

    print("Building index (chunking + retrieval)...")
    index = build_index(text)
    print(f"Indexed {len(index.chunks)} chunks in {time.time() - t0:.2f}s")

    llm = LLMClient(mode="stub")
    speaker = SpeechEngine(enabled=speech)

    print("\nAsk questions about the script. Type 'exit' to quit.\n")
    while True:
        q = input("Q> ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit", "q"}:
            break

        context, used_chunks = retrieve_context(index, q, top_k=5, max_chars=6500)
        ans = llm.answer(q, context)

        # Optional: vocalize
        speaker.speak(ans)

        # Print result
        print("\nA>")
        print(ans)
        # Debug: show which chunks were used
        print("\n[debug] Retrieved chunks:")
        for c in used_chunks:
            print(f"  - {c.start_line}-{c.end_line} (id={c.id})")


# =========================
# Entry Point
# =========================

if __name__ == "__main__":
    # Usage:
    #   python concept_llm_script_reader.py /path/to/your_script.py
    import sys
    if len(sys.argv) < 2:
        print("Usage: python concept_llm_script_reader.py <script_path>")
        sys.exit(1)

    run_qa(sys.argv[1], speech=True)
