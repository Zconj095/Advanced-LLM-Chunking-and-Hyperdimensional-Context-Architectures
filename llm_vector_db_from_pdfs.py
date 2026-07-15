# llm_vector_db_from_pdfs.py
"""
Concept: LLM Vector Database that stores thousands of PDF files by:
1) Ingesting PDFs
2) Chunking text
3) Embedding chunks
4) Storing embeddings + metadata in a persistent vector index
5) Providing a query API for retrieval

This is a practical blueprint. It uses:
- PyMuPDF for PDF text extraction
- Sentence-Transformers embeddings
- FAISS for a persistent vector store (via saved index)
- SQLite for metadata mapping (chunk_id -> {doc_id, page, text, ...})

Install:
  pip install pymupdf sentence-transformers faiss-cpu numpy tqdm

Run:
  python llm_vector_db_from_pdfs.py ingest --pdf_dir ./pdfs --out ./vector_db
  python llm_vector_db_from_pdfs.py query  --db_dir ./vector_db --question "..." --k 5
"""

from __future__ import annotations

import os
import re
import json
import time
import argparse
import sqlite3
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional

import numpy as np
from tqdm import tqdm

import faiss
import fitz  # PyMuPDF

from sentence_transformers import SentenceTransformer


# -----------------------------
# Utilities
# -----------------------------

def normalize_text(s: str) -> str:
    s = s.replace("\x00", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def pdf_basename(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


# -----------------------------
# Chunking
# -----------------------------

def chunk_text(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> List[str]:
    """
    Token-aware chunking is best, but for a concept prototype we do char-based chunking.
    Replace with a tokenizer-based splitter for production.
    """
    text = normalize_text(text)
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
        if start >= len(text):
            break
    return chunks


# -----------------------------
# Data model
# -----------------------------

@dataclass
class ChunkRecord:
    chunk_id: int
    doc_id: str
    doc_name: str
    page: int
    chunk_index: int
    text: str


# -----------------------------
# Vector DB (FAISS + SQLite)
# -----------------------------

class VectorDB:
    """
    - FAISS holds the embeddings.
    - SQLite holds chunk metadata and text.

    Similar to typical LLM vector stores:
      embeddings are the retrieval surface
      metadata lets you trace back to source PDFs
    """

    def __init__(self, db_dir: str, embedding_model: str, dim: Optional[int] = None):
        self.db_dir = db_dir
        os.makedirs(db_dir, exist_ok=True)

        self.sqlite_path = os.path.join(db_dir, "metadata.sqlite3")
        self.index_path = os.path.join(db_dir, "faiss.index")

        self.embedder = SentenceTransformer(embedding_model)
        self.dim = dim if dim is not None else self.embedder.get_sentence_embedding_dimension()

        self._init_sqlite()
        self.index = self._load_or_create_index()

        # Track how many vectors exist (SQLite is the source of truth for IDs)
        self.next_chunk_id = self._get_next_chunk_id()

    def _init_sqlite(self):
        conn = sqlite3.connect(self.sqlite_path)
        cur = conn.cursor()
        cur.execute(
            """
            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id INTEGER PRIMARY KEY,
                doc_id TEXT NOT NULL,
                doc_name TEXT NOT NULL,
                page INTEGER NOT NULL,
                chunk_index INTEGER NOT NULL,
                text TEXT NOT NULL
            )
            """
        )
        cur.execute("CREATE INDEX IF NOT EXISTS idx_doc_id ON chunks(doc_id)")
        conn.commit()
        conn.close()

    def _load_or_create_index(self):
        if os.path.exists(self.index_path):
            index = faiss.read_index(self.index_path)
            return index

        # Use IndexFlatL2 for simplicity. For scale, use IVF/HNSW.
        index = faiss.IndexFlatL2(self.dim)
        return index

    def _save_index(self):
        faiss.write_index(self.index, self.index_path)

    def _get_next_chunk_id(self) -> int:
        conn = sqlite3.connect(self.sqlite_path)
        cur = conn.cursor()
        cur.execute("SELECT MAX(chunk_id) FROM chunks")
        row = cur.fetchone()
        conn.close()
        max_id = row[0]
        return 0 if max_id is None else int(max_id) + 1

    def add_documents_from_pdfs(
        self,
        pdf_dir: str,
        file_glob: str = "*.pdf",
        chunk_size: int = 1000,
        overlap: int = 150,
        batch_embed: int = 32,
        limit_files: Optional[int] = None,
    ):
        """
        Ingest all PDFs in a directory, chunk them, embed chunks, store embeddings and metadata.
        """
        # Gather PDF paths
        pdf_paths = []
        for root, _, files in os.walk(pdf_dir):
            for fn in files:
                if fn.lower().endswith(".pdf"):
                    if self._matches_glob(fn, file_glob):
                        pdf_paths.append(os.path.join(root, fn))
        pdf_paths.sort()

        if limit_files is not None:
            pdf_paths = pdf_paths[:limit_files]

        if not pdf_paths:
            print(f"[WARN] No PDFs found in {pdf_dir}")
            return

        total_new_chunks = 0
        for pdf_path in tqdm(pdf_paths, desc="Ingest PDFs"):
            doc_name = os.path.basename(pdf_path)
            doc_id = pdf_basename(pdf_path)

            # Simple de-dupe: if doc_id already ingested, skip
            if self._doc_exists(doc_id):
                continue

            chunks = self._extract_and_chunk_pdf(
                pdf_path,
                chunk_size=chunk_size,
                overlap=overlap,
            )

            if not chunks:
                print(f"[WARN] No text extracted from {doc_path_safe(doc_name)}")
                self._mark_doc_as_empty(doc_id, doc_name)
                continue

            # Embed in batches
            embeddings = []
            for i in range(0, len(chunks), batch_embed):
                batch_texts = [c.text for c in chunks[i:i + batch_embed]]
                vecs = self.embedder.encode(
                    batch_texts,
                    normalize_embeddings=True,
                    show_progress_bar=False,
                )
                embeddings.append(vecs)

            emb = np.vstack(embeddings).astype("float32")
            # Add to FAISS
            self.index.add(emb)

            # Save metadata
            self._insert_chunks(chunks)

            total_new_chunks += len(chunks)
            # Persist to disk periodically
            self._save_index()

        print(f"[DONE] Ingest complete. New chunks added: {total_new_chunks}")

    def _matches_glob(self, filename: str, glob_pattern: str) -> bool:
        # Minimal glob support for "*.pdf" concept
        if glob_pattern == "*.pdf":
            return filename.lower().endswith(".pdf")
        return filename == glob_pattern

    def _doc_exists(self, doc_id: str) -> bool:
        conn = sqlite3.connect(self.sqlite_path)
        cur = conn.cursor()
        cur.execute("SELECT 1 FROM chunks WHERE doc_id=? LIMIT 1", (doc_id,))
        exists = cur.fetchone() is not None
        conn.close()
        return exists

    def _mark_doc_as_empty(self, doc_id: str, doc_name: str):
        # Optional: store a placeholder row could be added.
        # For now, do nothing.
        pass

    def _extract_and_chunk_pdf(
        self,
        pdf_path: str,
        chunk_size: int,
        overlap: int,
    ) -> List[ChunkRecord]:
        """
        Extract PDF text page-by-page, chunk each page, store page metadata.
        """
        doc = fitz.open(pdf_path)
        doc_name = os.path.basename(pdf_path)
        doc_id = pdf_basename(pdf_path)

        chunk_records: List[ChunkRecord] = []

        for page_idx in range(len(doc)):
            page = doc[page_idx]
            raw = page.get_text("text")
            text = normalize_text(raw)
            if not text:
                continue

            page_chunks = chunk_text(text, chunk_size=chunk_size, overlap=overlap)
            for chunk_i, ch in enumerate(page_chunks):
                rec = ChunkRecord(
                    chunk_id=self.next_chunk_id,
                    doc_id=doc_id,
                    doc_name=doc_name,
                    page=page_idx,
                    chunk_index=chunk_i,
                    text=ch,
                )
                chunk_records.append(rec)
                self.next_chunk_id += 1

        doc.close()
        return chunk_records

    def _insert_chunks(self, chunks: List[ChunkRecord]):
        conn = sqlite3.connect(self.sqlite_path)
        cur = conn.cursor()
        cur.executemany(
            """
            INSERT INTO chunks(chunk_id, doc_id, doc_name, page, chunk_index, text)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (c.chunk_id, c.doc_id, c.doc_name, c.page, c.chunk_index, c.text)
                for c in chunks
            ],
        )
        conn.commit()
        conn.close()

    def query(self, question: str, k: int = 5) -> List[Dict]:
        """
        Embed the question, search nearest neighbors in FAISS, and return chunk records.
        """
        qvec = self.embedder.encode(
            [question],
            normalize_embeddings=True,
            show_progress_bar=False,
        ).astype("float32")

        # FAISS returns distances and indices into the FAISS vector array.
        # For IndexFlatL2, lower is better.
        distances, indices = self.index.search(qvec, k)

        # Convert FAISS "position indices" -> our chunk_id mapping is not direct in this blueprint.
        # However, if we always add in order and chunk_id was assigned sequentially,
        # chunk_id == insertion order. In this concept file, we use that assumption.
        # For production, store a direct mapping table: faiss_idx -> chunk_id.
        results = []
        conn = sqlite3.connect(self.sqlite_path)
        cur = conn.cursor()

        # best-effort mapping
        for dist, faiss_pos in zip(distances[0], indices[0]):
            chunk_id = int(faiss_pos)  # concept assumption

            cur.execute(
                """
                SELECT chunk_id, doc_id, doc_name, page, chunk_index, text
                FROM chunks
                WHERE chunk_id=?
                """,
                (chunk_id,),
            )
            row = cur.fetchone()
            if not row:
                continue

            results.append({
                "chunk_id": row[0],
                "doc_id": row[1],
                "doc_name": row[2],
                "page": row[3],
                "chunk_index": row[4],
                "distance": float(dist),
                "text": row[5],
            })

        conn.close()

        return results


# -----------------------------
# CLI
# -----------------------------

def doc_path_safe(s: str) -> str:
    return s.replace("\n", " ").strip()


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    ingest = sub.add_parser("ingest", help="Ingest PDFs into a vector DB")
    ingest.add_argument("--pdf_dir", required=True)
    ingest.add_argument("--out", required=True)
    ingest.add_argument("--embedding_model", default="sentence-transformers/all-MiniLM-L6-v2")
    ingest.add_argument("--chunk_size", type=int, default=1000)
    ingest.add_argument("--overlap", type=int, default=150)
    ingest.add_argument("--batch_embed", type=int, default=32)
    ingest.add_argument("--limit_files", type=int, default=None)

    query = sub.add_parser("query", help="Query the vector DB")
    query.add_argument("--db_dir", required=True)
    query.add_argument("--embedding_model", default="sentence-transformers/all-MiniLM-L6-v2")
    query.add_argument("--question", required=True)
    query.add_argument("--k", type=int, default=5)

    args = parser.parse_args()

    if args.cmd == "ingest":
        db = VectorDB(
            db_dir=args.out,
            embedding_model=args.embedding_model,
        )
        db.add_documents_from_pdfs(
            pdf_dir=args.pdf_dir,
            chunk_size=args.chunk_size,
            overlap=args.overlap,
            batch_embed=args.batch_embed,
            limit_files=args.limit_files,
        )

    elif args.cmd == "query":
        db = VectorDB(
            db_dir=args.db_dir,
            embedding_model=args.embedding_model,
        )
        results = db.query(args.question, k=args.k)

        print("\nTop matches:\n")
        for i, r in enumerate(results, 1):
            snippet = r["text"][:300].replace("\n", " ")
            print(f"[{i}] doc={r['doc_name']} page={r['page']} chunk={r['chunk_index']} dist={r['distance']:.4f}")
            print(f"    {snippet}{'...' if len(r['text']) > 300 else ''}\n")


if __name__ == "__main__":
    main()
