# single_chunk_pdf_llm.py
# Concept: an LLM "chunks" a PDF into exactly one chunk (the whole document).
# This file contains only code.

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Protocol, Optional, Dict, Any


@dataclass(frozen=True)
class Chunk:
    index: int
    text: str
    meta: Dict[str, Any]


class PdfToText(Protocol):
    def extract_text(self, pdf_path: str) -> str: ...


class SimplePdfToText:
    """
    Minimal, dependency-light approach:
    - If PyPDF2 is available, uses it to extract text.
    - Otherwise, falls back to raising a clear error.
    """
    def extract_text(self, pdf_path: str) -> str:
        try:
            from PyPDF2 import PdfReader  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "PyPDF2 is required for PDF text extraction. Install via: pip install PyPDF2"
            ) from e

        reader = PdfReader(pdf_path)
        parts: List[str] = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        return "\n".join(parts).strip()


class OneChunkChunker:
    """
    "Chunking" policy: always produce exactly one chunk containing the entire extracted PDF text.
    """
    def __init__(self, pdf_to_text: PdfToText):
        self._pdf_to_text = pdf_to_text

    def chunk_pdf(self, pdf_path: str) -> List[Chunk]:
        full_text = self._pdf_to_text.extract_text(pdf_path)
        meta = {
            "policy": "one_chunk_only",
            "chunk_count": 1,
            "pdf_path": pdf_path,
            "text_length": len(full_text),
        }
        return [Chunk(index=0, text=full_text, meta=meta)]


class FakeLLM:
    """
    Placeholder "LLM" that would consume one chunk.
    In a real system, replace with your model call.
    """
    def run(self, chunk: Chunk) -> Dict[str, Any]:
        # Example deterministic "output"
        return {
            "used_chunk_index": chunk.index,
            "input_chars": len(chunk.text),
            "summary": (chunk.text[:512] + "...") if len(chunk.text) > 512 else chunk.text,
        }


def main(pdf_path: str) -> None:
    pdf_to_text = SimplePdfToText()
    chunker = OneChunkChunker(pdf_to_text=pdf_to_text)
    chunks = chunker.chunk_pdf(pdf_path)

    llm = FakeLLM()
    results = [llm.run(ch) for ch in chunks]

    # Minimal output; replace with your app’s needs.
    print(results[0])


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 2:
        raise SystemExit(f"Usage: python {sys.argv[0]} <path_to_pdf>")
    main(sys.argv[1])
