# folder_llm_recursive.py
"""
Recursively walk a folder, find all files with a given extension,
and (at the end of each file's discovery) process every found document.

This script is intentionally LLM-shaped:
- Discovery phase: find files (no heavy work)
- Processing phase: read files and call an LLM-like processor

Replace `process_with_llm()` with your real model call.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Iterable, List, Optional


@dataclass(frozen=True)
class Document:
    path: str
    text: str


def iter_files_recursive(root_dir: str, extension: str) -> Iterable[str]:
    """
    Yield full paths of all files under root_dir whose filename endswith extension.
    extension can be '.txt' or 'txt' (both handled).
    """
    if not extension:
        raise ValueError("extension must be a non-empty string like '.txt'")

    ext = extension.lower()
    if not ext.startswith("."):
        ext = "." + ext

    for current_root, _, files in os.walk(root_dir):
        for fname in files:
            if fname.lower().endswith(ext):
                yield os.path.join(current_root, fname)


def read_text_file(path: str, encoding: str = "utf-8") -> str:
    """
    Read a file as text. Falls back gracefully if encoding differs.
    """
    try:
        with open(path, "r", encoding=encoding) as f:
            return f.read()
    except UnicodeDecodeError:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()


def default_llm_processor(document: Document) -> str:
    """
    Placeholder for LLM processing.
    Replace this with actual model calls (OpenAI, local model, etc.).
    """
    # Example: return "summary" stub.
    # You can do chunking, embeddings, extraction, etc. here.
    snippet = document.text[:500].replace("\n", " ").strip()
    return f"[Processed {os.path.basename(document.path)}]\nPreview: {snippet}..."


def process_documents(
    documents: List[Document],
    processor: Callable[[Document], str] = default_llm_processor,
) -> List[str]:
    """
    Process a list of documents with the provided processor.
    """
    outputs: List[str] = []
    for doc in documents:
        outputs.append(processor(doc))
    return outputs


def llm_walk_and_process(
    root_dir: str,
    extension: str,
    processor: Callable[[Document], str] = default_llm_processor,
    encoding: str = "utf-8",
    return_documents: bool = False,
) -> List[str] | tuple[List[str], List[Document]]:
    """
    1) Recursively discover all matching files under root_dir
    2) Read them into Document objects
    3) Process all documents after discovery completes
    """
    found_paths = list(iter_files_recursive(root_dir, extension))
    found_documents: List[Document] = [
        Document(path=p, text=read_text_file(p, encoding=encoding)) for p in found_paths
    ]

    results = process_documents(found_documents, processor=processor)

    if return_documents:
        return results, found_documents
    return results


if __name__ == "__main__":
    # ---- Change these values ----
    ROOT = "./"            # folder to search
    EXT = ".txt"           # extension to find

    # Example: run with default processor (stub)
    outputs = llm_walk_and_process(ROOT, EXT)

    for i, out in enumerate(outputs, 1):
        print(f"\n--- Result {i} ---\n{out}")
