"""
chunking_nested_multilang.py

Concept: Nested-data chunking for LLMs that spans multiple "language extensions"
(e.g., JSON, YAML, SQL, GraphQL, Markdown code-fences), while preserving
hierarchical structure and allowing transpilation/assembly.

Design goals (game/quantum-ai flavored, but practical):
- Recursively chunk nested structures with boundary-aware constraints.
- Embed "extension tags" so an LLM can reason per-language segment.
- Produce an assembly plan to reconstruct the original nested object.
- Provide a lightweight "transpile graph" model: each chunk can target
  different output language extensions and still reassemble.

Usage:
  python chunking_nested_multilang.py

This file is self-contained and uses only standard library.

Author: quantum-y yin-heart INFJ-A vibes (but code is strict).
"""

from __future__ import annotations

import json
import hashlib
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple, Union


# -----------------------------
# Utilities
# -----------------------------

def sha1_short(s: str, n: int = 10) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:n]


def stable_serialize(obj: Any) -> str:
    """
    Deterministic serialization for hashing.
    """
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def tokenize_heuristic(text: str) -> int:
    """
    Token estimate heuristic (not real tokenizer).
    """
    # Roughly: ~4 chars/token for many English texts; fallback.
    return max(1, len(text) // 4)


# -----------------------------
# Data model
# -----------------------------

@dataclass
class Chunk:
    """
    A chunk is a piece of the nested data plus metadata for reconstruction.
    """
    chunk_id: str
    path: Tuple[Union[str, int], ...]  # location in nested structure
    depth: int
    parent_id: Optional[str]
    extension: str                      # target language extension (e.g., 'json', 'sql', 'md', 'yaml')
    text: str                            # serialized chunk text
    size_tokens_est: int                # estimated token budget impact

    # Assembly metadata
    assembler_hint: str                  # tells how to reassemble (e.g., 'merge_dict', 'splice_list', 'set_value')
    original_type: str                  # type label for reassembly

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class AssemblyStep:
    """
    Describes how to reassemble the final structure from chunks.
    """
    op_id: str
    target_path: Tuple[Union[str, int], ...]
    chunk_ids: List[str]
    op: str                               # 'set', 'merge', 'splice'
    extension: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class TranspileEdge:
    """
    Represents transpiling from one extension to another.
    In real systems, you'd call tools/LLM to transform; here we just model it.
    """
    edge_id: str
    from_extension: str
    to_extension: str
    # a rule string for planners; e.g. "json->sql: SELECT ..."
    rule: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# -----------------------------
# Chunker (nested recursive)
# -----------------------------

class NestedChunker:
    """
    Chunk nested data across multiple "language extensions" by:
    - Recursing through dictionaries/lists.
    - Emitting chunk text for each node (or for leaf runs).
    - Respecting a max token budget per chunk.
    - Assigning extension tags based on node type and optional hints.
    """

    def __init__(
        self,
        max_tokens_per_chunk: int = 256,
        extension_map: Optional[Dict[str, str]] = None,
        enable_language_extensions: bool = True,
    ):
        self.max_tokens_per_chunk = max_tokens_per_chunk
        self.enable_language_extensions = enable_language_extensions

        # Extension selection heuristics for node types
        # You can override/extend this map.
        self.extension_map = extension_map or {
            "dict": "json",
            "list": "yaml",
            "str": "md",
            "int": "sql",
            "float": "sql",
            "bool": "md",
            "none": "json",
        }

    def infer_extension(self, value: Any) -> str:
        if not self.enable_language_extensions:
            return "plain"
        if value is None:
            return self.extension_map["none"]
        t = type(value)
        if isinstance(value, dict):
            return self.extension_map["dict"]
        if isinstance(value, list):
            return self.extension_map["list"]
        if isinstance(value, str):
            return self.extension_map["str"]
        if isinstance(value, bool):
            return self.extension_map["bool"]
        if isinstance(value, int):
            return self.extension_map["int"]
        if isinstance(value, float):
            return self.extension_map["float"]
        return "plain"

    def assembler_hint_for(self, value: Any) -> str:
        if isinstance(value, dict):
            return "merge_dict"
        if isinstance(value, list):
            return "splice_list"
        return "set_value"

    def original_type_label(self, value: Any) -> str:
        if value is None:
            return "null"
        if isinstance(value, dict):
            return "dict"
        if isinstance(value, list):
            return "list"
        if isinstance(value, str):
            return "string"
        if isinstance(value, bool):
            return "boolean"
        if isinstance(value, int):
            return "integer"
        if isinstance(value, float):
            return "number"
        return type(value).__name__

    def _chunk_text(self, text: str) -> List[str]:
        """
        Split long text into subchunks, respecting token budget.
        """
        # We do simple character-based slicing with heuristic token accounting.
        if tokenize_heuristic(text) <= self.max_tokens_per_chunk:
            return [text]

        # Determine slice size by heuristic: tokens ~ chars/4 => chars ~ 4*tokens
        slice_chars = max(64, self.max_tokens_per_chunk * 4)
        parts = []
        i = 0
        while i < len(text):
            parts.append(text[i : i + slice_chars])
            i += slice_chars
        return parts

    def chunk(self, data: Any) -> Tuple[List[Chunk], List[AssemblyStep], List[TranspileEdge]]:
        chunks: List[Chunk] = []
        steps: List[AssemblyStep] = []
        edges: List[TranspileEdge] = []

        # We build a tree of chunk ids by path.
        def rec(value: Any, path: Tuple[Union[str, int], ...], depth: int, parent_id: Optional[str]):
            ext = self.infer_extension(value)
            hint = self.assembler_hint_for(value)
            otype = self.original_type_label(value)

            # Serialize node
            if isinstance(value, (dict, list)):
                # Keep compact JSON/YAML-like representation as text.
                # We stay practical: JSON serialization always available.
                text = stable_serialize(value)
            else:
                text = stable_serialize(value)

            serialized_parts = self._chunk_text(text)

            # If node is composite (dict/list), we may choose:
            # - emit a "shell" chunk (metadata snapshot) small,
            # - and emit child chunks for content.
            # For simplicity: emit at least one chunk per node; children emit more.
            for idx, part in enumerate(serialized_parts):
                chunk_id = sha1_short(f"{path}|{depth}|{ext}|{idx}|{part}", n=12)
                size_toks = tokenize_heuristic(part)

                chunk = Chunk(
                    chunk_id=chunk_id,
                    path=path,
                    depth=depth,
                    parent_id=parent_id,
                    extension=ext,
                    text=part,
                    size_tokens_est=size_toks,
                    assembler_hint=hint,
                    original_type=otype,
                )
                chunks.append(chunk)

                op_id = sha1_short(f"ASM|{path}|{ext}|{chunk_id}", n=12)
                op = "set"
                if isinstance(value, dict):
                    op = "merge"
                elif isinstance(value, list):
                    op = "splice"
                steps.append(AssemblyStep(op_id=op_id, target_path=path, chunk_ids=[chunk_id], op=op, extension=ext))

            # Child recursion for dict/list
            if isinstance(value, dict):
                for k, v in value.items():
                    # Child extension could vary per value.
                    rec(v, path + (k,), depth + 1, parent_id=chunks[-1].chunk_id if chunks else parent_id)
            elif isinstance(value, list):
                for i, v in enumerate(value):
                    rec(v, path + (i,), depth + 1, parent_id=chunks[-1].chunk_id if chunks else parent_id)

        rec(data, path=(), depth=0, parent_id=None)

        # Optional: Build a small transpile graph conceptually (model only).
        # Example rules: json->yaml and yaml->md etc.
        if self.enable_language_extensions:
            ext_set = sorted({c.extension for c in chunks})
            # Construct a few plausible edges
            for a in ext_set:
                for b in ext_set:
                    if a == b:
                        continue
                    rule = f"{a}->{b}: transpile representation while preserving hierarchy at paths"
                    edges.append(TranspileEdge(
                        edge_id=sha1_short(f"EDGE|{a}|{b}", n=12),
                        from_extension=a,
                        to_extension=b,
                        rule=rule
                    ))

        return chunks, steps, edges


# -----------------------------
# Assembler (reconstruct skeleton)
# -----------------------------

def assemble_from_chunks(chunks: List[Chunk], steps: List[AssemblyStep]) -> Any:
    """
    Reconstruct nested structure from chunk text.

    This is intentionally conservative:
    - Since chunks can represent splits of large node text, we only reconstruct
      leaf nodes by JSON parsing of stable_serialize(value) content.
    - For dict/list nodes, we rely on the exact text chunk containing the full
      serialized object. If it was split, reconstruction is ambiguous.

    For game design: treat this as "planner proof-of-concept", not a perfect serializer.
    """
    # Index chunks by id -> text.
    by_id = {c.chunk_id: c.text for c in chunks}

    # We'll keep a tree as nested python objects.
    root: Any = None
    built: Dict[Tuple[Union[str, int], ...], Any] = {}

    def set_path(base: Any, path: Tuple[Union[str, int], ...], value: Any):
        if path == ():
            return value
        # Ensure containers exist
        cur = base
        for step_idx in range(len(path) - 1):
            key = path[step_idx]
            nxt_key = path[step_idx + 1]

            # Decide container type: if next key is int => list else dict
            want_list = isinstance(nxt_key, int)
            if key not in cur if isinstance(cur, dict) else (key >= len(cur) if isinstance(cur, list) else True):
                # create container
                if want_list:
                    new_list = []
                    # extend list/dict properly
                    if isinstance(cur, dict):
                        cur[key] = new_list
                    else:
                        while len(cur) <= key:
                            cur.append(None)
                        cur[key] = new_list
                else:
                    new_dict = {}
                    if isinstance(cur, dict):
                        cur[key] = new_dict
                    else:
                        while len(cur) <= key:
                            cur.append(None)
                        cur[key] = new_dict
            cur = cur[key] if isinstance(cur, dict) else cur[key]

        last = path[-1]
        if isinstance(cur, dict):
            cur[last] = value
        else:
            while len(cur) <= last:
                cur.append(None)
            cur[last] = value
        return base

    # Initialize root as dict by default if any path contains str keys at depth 1
    # else list.
    root = {}

    # Apply steps (set only; merge/splice not fully implemented)
    for st in steps:
        for cid in st.chunk_ids:
            txt = by_id[cid]
            # Try to parse with json if possible
            try:
                val = json.loads(txt)
            except Exception:
                val = txt  # fallback: raw text

            if st.op in ("set", "merge", "splice"):
                if st.target_path == ():
                    root = val
                else:
                    root = set_path(root, st.target_path, val)

            built[st.target_path] = val

    return root


# -----------------------------
# Demo
# -----------------------------

def main():
    data = {
        "user": {
            "name": "Ariadne",
            "age": 29,
            "prefs": {
                "style": "quantum-hyperdimensional",
                "extensions": ["json", "yaml", "sql", "md"],
            },
        },
        "sessions": [
            {"id": 1, "events": ["chunk", "transpile", "assemble"], "score": 0.93},
            {"id": 2, "events": ["recurse", "bound", "merge"], "score": 0.87},
        ],
        "note": "Preserve hierarchy across LLM chunk boundaries.",
    }

    chunker = NestedChunker(max_tokens_per_chunk=120, enable_language_extensions=True)
    chunks, steps, edges = chunker.chunk(data)

    print("=== CHUNKS (preview) ===")
    for c in chunks[:8]:
        d = c.to_dict()
        d["text"] = (d["text"][:80] + "...") if len(d["text"]) > 80 else d["text"]
        print(d)

    print(f"\nTotal chunks: {len(chunks)}")
    print(f"Total assembly steps: {len(steps)}")
    print(f"Total transpile edges (modeled): {len(edges)}")

    # Optional: attempt assembly (may be imperfect for split nodes)
    reconstructed = assemble_from_chunks(chunks, steps)
    print("\n=== RECONSTRUCTED (best-effort) ===")
    print(json.dumps(reconstructed, indent=2, ensure_ascii=False)[:1200] + ("..." if len(json.dumps(reconstructed)) > 1200 else ""))


if __name__ == "__main__":
    main()
