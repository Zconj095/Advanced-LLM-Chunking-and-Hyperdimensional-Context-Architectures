"""
llm_chunking_nested.py

A practical Python module for “LLM chunking code” that supports nested
structures and keeps context integrity.

Concept:
- Traverse an arbitrarily nested payload (dict/list/str/bytes/etc.).
- Serialize each nested node into a stable representation.
- Chunk into token-like segments using an approximate tokenizer.
- Preserve nesting boundaries by attaching “paths” to each chunk.
- Optionally: emit chunk “manifests” so an LLM can reconstruct order.

No magical feel—this is purely data-structure + chunking mechanics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
import json
import math
import re


# -----------------------------
# Token-ish approximation
# -----------------------------

_WORD_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def approx_tokens(text: str) -> int:
    """
    Lightweight token approximation:
    - counts words and punctuation "tokens"
    - good enough for chunk sizing in game-design style pipelines
    """
    if not text:
        return 0
    return max(1, len(_WORD_RE.findall(text)))


# -----------------------------
# Chunk data model
# -----------------------------

@dataclass
class Chunk:
    id: str
    path: Tuple[Union[str, int], ...]  # nesting path: e.g., ("root", "messages", 0, "content")
    kind: str                          # e.g., "text", "json-object", "json-array", "leaf"
    text: str                          # chunked payload
    token_estimate: int               # approximate token size
    order_index: int                  # stable ordering for reconstruction


# -----------------------------
# Nested traversal + chunking
# -----------------------------

def stable_serialize(obj: Any, *, compact: bool = True) -> str:
    """
    Stable serialization for nested payloads.
    - dict keys are sorted for determinism
    - ensure non-serializable objects are stringified safely
    """
    def _default(x: Any) -> str:
        return f"<nonserializable:{type(x).__name__}>"

    if isinstance(obj, (bytes, bytearray)):
        # bytes -> base16-like representation without importing base64
        b = bytes(obj)
        return "0x" + b.hex()

    if isinstance(obj, str):
        return obj

    return json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":") if compact else None,
        ensure_ascii=False,
        default=_default,
    )


def walk_nested(
    payload: Any,
    *,
    root_name: str = "root",
    include_containers: bool = False,
) -> Iterable[Tuple[Tuple[Union[str, int], ...], Any, str]]:
    """
    Yields (path, node, kind) for each node in the nested structure.
    - dict/list nodes are containers
    - string/primitive nodes are leaves
    """
    def _walk(node: Any, path: Tuple[Union[str, int], ...]) -> Iterable[Tuple[Tuple[Union[str, int], ...], Any, str]]:
        # Containers
        if isinstance(node, dict):
            if include_containers:
                yield (path, node, "json-object")
            for k in sorted(node.keys(), key=lambda x: str(x)):
                yield from _walk(node[k], path + (str(k),))
            return

        if isinstance(node, list):
            if include_containers:
                yield (path, node, "json-array")
            for i, item in enumerate(node):
                yield from _walk(item, path + (i,))
            return

        if isinstance(node, tuple):
            if include_containers:
                yield (path, node, "json-tuple")
            for i, item in enumerate(node):
                yield from _walk(item, path + (i,))
            return

        # Leaves
        if node is None:
            yield (path, node, "null")
        elif isinstance(node, (str, int, float, bool, bytes, bytearray)):
            yield (path, node, "leaf")
        else:
            # fallback: stringify unknown objects
            yield (path, node, "leaf-unknown")

    yield from _walk(payload, (root_name,))


def chunk_text_by_budget(
    text: str,
    *,
    token_budget: int,
    overlap: int = 0,
) -> List[str]:
    """
    Simple token-budget chunking on text.
    Uses token approximation and a word/punctuation tokenizer.
    """
    if token_budget <= 0:
        raise ValueError("token_budget must be > 0")

    tokens = _WORD_RE.findall(text) if text else []
    if not tokens:
        return [""]  # keep an empty chunk if needed

    # chunk by approximate token budget
    chunks: List[str] = []
    start = 0
    n = len(tokens)

    while start < n:
        end = min(n, start + token_budget)
        chunk_tokens = tokens[start:end]
        chunk_str = "".join(
            # preserve spacing heuristically: words get a space between, punctuation hugs
            (t if re.match(r"[^\w\s]", t) else f"{t} ") if not chunks or True else t
            for t in chunk_tokens
        )

        # Clean up trailing space / weirdness
        chunk_str = chunk_str.replace("  ", " ").strip()

        chunks.append(chunk_str)

        if end == n:
            break
        start = max(0, end - overlap)

    return chunks


def chunk_nested_payload(
    payload: Any,
    *,
    max_tokens_per_chunk: int = 300,
    overlap_tokens: int = 30,
    include_containers: bool = False,
    id_prefix: str = "chunk",
) -> List[Chunk]:
    """
    Chunk a nested payload into LLM-friendly segments.

    Strategy:
    - Walk the nested structure.
    - For each node:
        - serialize it deterministically
        - if leaf is a big string => split by token budget
        - else => if serialized node is too big => split serialized text
    - Attach a stable path so the LLM can reconstruct logical placement.
    """
    chunks: List[Chunk] = []
    order = 0

    for path, node, kind in walk_nested(payload, include_containers=include_containers):
        serialized = stable_serialize(node)

        # If the node is a string, we chunk the actual text.
        # Otherwise chunk the serialized representation.
        if isinstance(node, str):
            text = node
        else:
            text = serialized

        est = approx_tokens(text)

        if est <= max_tokens_per_chunk:
            chunk = Chunk(
                id=f"{id_prefix}-{order}",
                path=path,
                kind=kind,
                text=text,
                token_estimate=est,
                order_index=order,
            )
            chunks.append(chunk)
            order += 1
        else:
            # Chunk large node
            subchunks = chunk_text_by_budget(text, token_budget=max_tokens_per_chunk, overlap=overlap_tokens)
            for sub in subchunks:
                sub_est = approx_tokens(sub)
                chunk = Chunk(
                    id=f"{id_prefix}-{order}",
                    path=path,
                    kind=kind,
                    text=sub,
                    token_estimate=sub_est,
                    order_index=order,
                )
                chunks.append(chunk)
                order += 1

    return chunks


# -----------------------------
# Reconstruction manifest (optional)
# -----------------------------

def chunk_manifest(chunks: List[Chunk]) -> Dict[str, Any]:
    """
    Minimal manifest describing how to reassemble in a deterministic way.
    (In a real pipeline, you may provide the manifest to the LLM.)
    """
    by_path: Dict[str, List[Dict[str, Any]]] = {}
    for c in chunks:
        p = json.dumps(c.path, ensure_ascii=False)
        by_path.setdefault(p, []).append(
            {
                "id": c.id,
                "order": c.order_index,
                "kind": c.kind,
                "token_estimate": c.token_estimate,
            }
        )
    for p in by_path:
        by_path[p] = sorted(by_path[p], key=lambda x: x["order"])
    return {
        "count": len(chunks),
        "paths": list(by_path.keys()),
        "by_path": by_path,
    }


# -----------------------------
# Demo
# -----------------------------

if __name__ == "__main__":
    # Example nested payload with mixed types
    payload = {
        "messages": [
            {"role": "system", "content": "You are helpful and precise."},
            {
                "role": "user",
                "content": (
                    "Generate chunking for nested data. "
                    "We need stable paths, token budgets, and overlap."
                ),
            },
            {
                "role": "assistant",
                "content": "Sure—here’s a robust nested chunker implementation.",
                "meta": {"temperature": 0.2, "top_p": 0.95},
            },
        ],
        "attachments": [
            {"name": "notes.txt", "data": "Line1\nLine2\nLine3" * 80},
            {"name": "binary.bin", "data": b"\x00\x01\x02\x03\x04"},
        ],
        "settings": {"max_tokens_per_chunk": 50, "overlap_tokens": 10},
    }

    chunks = chunk_nested_payload(
        payload,
        max_tokens_per_chunk=80,
        overlap_tokens=15,
        include_containers=False,
    )

    print(f"Produced {len(chunks)} chunks.\n")
    for c in chunks[:8]:
        print(f"- {c.id} | path={c.path} | kind={c.kind} | ~{c.token_estimate} tokens")
        print(f"  preview: {c.text[:120]!r}\n")

    print("Manifest preview:")
    mf = chunk_manifest(chunks)
    print(json.dumps(mf, indent=2, ensure_ascii=False)[:800], "...")
