"""
quant_nested_llm_recursion.py

Concept: "An LLM understanding and reading recursions across multiple sets of
intertwined recursions woven across multiple nested loops" and that it
understands any nested data inside the loops.

This file implements a "recursive reader" that:
1) Iteratively descends into arbitrarily nested structures (dict/list/tuple/set/str/bytes).
2) Maintains a compact "state" capturing multiple intertwined recursion layers.
3) Reads both structure and content using a deterministic, inspectable "LLM-like"
   interpretation model (not a real LLM; a symbolic runtime that behaves like one).

Design goals (for game/AI cognition vibes):
- Hyper-recursive traversal over nested containers.
- Intertwined recursion sets: structural recursion + semantic recursion (token-level).
- Nested loop weaving: depth-first traversal with multiple concurrent "passes".
- "Assembly" of understanding: build an "interpretation graph" and summarization.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple, Union
import hashlib
import json


JSONLike = Union[Dict[str, Any], List[Any], str, int, float, bool, None]


# -----------------------------
# Small utilities / "transpiler"
# -----------------------------

def _stable_hash(obj: Any) -> str:
    """Create a stable-ish hash key for objects so we can label nodes."""
    try:
        payload = json.dumps(obj, sort_keys=True, ensure_ascii=False, default=str)
    except TypeError:
        payload = repr(obj)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _is_atomic(x: Any) -> bool:
    return isinstance(x, (str, int, float, bool, type(None), bytes))


def _iter_children(x: Any) -> Iterable[Tuple[str, Any]]:
    """
    Yield (key, child) pairs for nested containers.
    Dict: keys are used.
    List/Tuple/Set: indices or stable element tags are used.
    Strings: treated as atomic by default (but we can token-read it separately).
    """
    if isinstance(x, dict):
        for k, v in x.items():
            yield (f"key:{k}", v)
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x):
            yield (f"idx:{i}", v)
    elif isinstance(x, set):
        # Stable ordering for deterministic traversal
        for i, v in enumerate(sorted(list(x), key=lambda a: repr(a))):
            yield (f"setIdx:{i}", v)
    else:
        return


# -----------------------------
# LLM-like "understanding" state
# -----------------------------

@dataclass
class RecursionLayer:
    """
    One recursion layer corresponds to one 'nested loop' context.
    """
    layer_id: int
    path: Tuple[str, ...]                  # structural route: idx/key/etc.
    input_summary: str                   # compact "what is this node?"
    score: float                          # "confidence" or "importance"
    node_hash: str                        # identity label


@dataclass
class UnderstandingState:
    """
    The global state that threads through intertwined recursions.
    """
    layers: List[RecursionLayer] = field(default_factory=list)
    tokens_seen: List[str] = field(default_factory=list)
    # An interpretation graph: node_id -> linked children ids
    edges: Dict[str, List[str]] = field(default_factory=dict)
    # A compact "assembly" of results:
    compiled_notes: List[str] = field(default_factory=list)

    def add_layer(self, layer: RecursionLayer) -> None:
        self.layers.append(layer)

    def add_edge(self, parent_id: str, child_id: str) -> None:
        self.edges.setdefault(parent_id, []).append(child_id)

    def add_note(self, note: str) -> None:
        self.compiled_notes.append(note)


# -----------------------------
# Semantic recursion: token-level reading
# -----------------------------

def token_read(text: str) -> List[str]:
    """
    Minimal tokenization for demonstration.
    (In a real system you'd use a tokenizer; here we split into "quasi-tokens".)
    """
    # Keep it simple and deterministic:
    # - split on whitespace
    # - strip punctuation lightly
    import re
    parts = re.split(r"\s+", text.strip())
    cleaned = [p.strip(".,;:!?\"'()[]{}") for p in parts if p.strip()]
    return cleaned


def semantic_understand(value: Any) -> Tuple[str, float, List[str]]:
    """
    Produce (summary, score, tokens) representing "semantic recursion"
    for atomic values and strings.
    """
    if value is None:
        return ("null", 0.1, [])
    if isinstance(value, bool):
        return (f"bool:{value}", 0.2, [str(value)])
    if isinstance(value, (int, float)):
        s = f"num:{value}"
        # importance: bigger magnitude slightly higher
        score = 0.15 + min(0.75, abs(float(value)) / 100.0)
        return (s, score, [s])
    if isinstance(value, bytes):
        # interpret as hex-ish
        hexed = value.hex()[:32]
        tokens = ["bytes", hexed]
        return (f"bytes:{hexed}...", 0.4, tokens)
    if isinstance(value, str):
        toks = token_read(value)
        # score: more tokens => more "content richness"
        score = 0.15 + min(0.75, len(toks) / 20.0)
        return (f"str(len={len(value)})", score, toks[:50])
    # fallback
    s = f"atom:{type(value).__name__}"
    return (s, 0.2, [s])


# -----------------------------
# The core: intertwined recursion across nested loops
# -----------------------------

def weave_recursion(
    data: Any,
    *,
    max_depth: int = 32,
    max_nodes: int = 5000,
    layer_counter_start: int = 0,
) -> UnderstandingState:
    """
    Traverse arbitrary nested data while maintaining multiple intertwined
    recursion sets:
      - structural recursion (containers -> children)
      - semantic recursion (atomic content -> token understanding)
      - "nested loop weaving" (we run multiple passes at each node)

    Returns an Interpretation/UnderstandingState.
    """

    state = UnderstandingState()

    # Concurrent "passes" mimic multi-loop weaving:
    # pass0: structural identity
    # pass1: semantic token reading
    # pass2: shallow compilation notes
    passes = ("struct", "semantic", "compile")

    # We do depth-first traversal but keep a global cap.
    node_count = 0
    layer_counter = layer_counter_start

    def visit(node: Any, path: Tuple[str, ...], depth: int, parent_id: Optional[str]) -> None:
        nonlocal node_count, layer_counter

        if depth > max_depth or node_count >= max_nodes:
            return

        node_count += 1

        node_id = _stable_hash({"path": path, "type": type(node).__name__, "val": repr(node)[:120]})

        # Create a layer for this node (intertwined across recursion sets)
        summary, score, tokens = semantic_understand(node) if _is_atomic(node) else (f"container:{type(node).__name__}", 0.3, [])

        layer = RecursionLayer(
            layer_id=layer_counter,
            path=path,
            input_summary=summary,
            score=score,
            node_hash=node_id,
        )
        layer_counter += 1

        # Weave: every node gets compiled notes from multiple passes
        for p in passes:
            if p == "struct":
                if not _is_atomic(node):
                    # structural note: container shape
                    shape = type(node).__name__
                    note = f"[struct] depth={depth} path={'/'.join(path) or '<root>'} shape={shape}"
                    state.add_note(note)

            elif p == "semantic":
                if _is_atomic(node):
                    # semantic note: token-level recursion
                    state.tokens_seen.extend(tokens)
                    note = f"[semantic] depth={depth} path={'/'.join(path) or '<root>'} summary={summary} tokens={len(tokens)}"
                    state.add_note(note)

            elif p == "compile":
                # "assembly" note: link path semantics to a compact description
                joined = "/".join(path) if path else "<root>"
                note = f"[compile] node={node_id} at={joined} score={score:.3f}"
                state.add_note(note)

        state.add_layer(layer)

        if parent_id is not None:
            state.add_edge(parent_id, node_id)

        # Structural recursion: descend if container
        if _is_atomic(node):
            return

        # If node is iterable container
        children = list(_iter_children(node))
        # Intertwined nested loops: for each child, we re-enter recursion with augmented path.
        # This simulates "multiple nested loops" because each recursion has its own internal
        # loop over children while maintaining global memory (state).
        for (k, child) in children:
            child_path = path + (k,)
            visit(child, child_path, depth + 1, node_id)

    visit(data, tuple(), 0, None)
    return state


# -----------------------------
# Convenience API: summarize understanding
# -----------------------------

def compile_understanding(state: UnderstandingState, *, topk: int = 8) -> Dict[str, Any]:
    """
    Produce a compact explanation artifact for "LLM-like reading" output.
    """
    # Rank layers by score and recency (stable preference).
    scored = sorted(
        state.layers,
        key=lambda L: (L.score, -L.layer_id),
        reverse=True
    )[:topk]

    return {
        "layers_top": [
            {
                "layer_id": L.layer_id,
                "path": list(L.path),
                "summary": L.input_summary,
                "score": L.score,
                "node_hash": L.node_hash,
            }
            for L in scored
        ],
        "tokens_seen_unique": sorted(list(set(state.tokens_seen)))[:200],
        "edges_count": sum(len(v) for v in state.edges.values()),
        "notes_excerpt": state.compiled_notes[:40],
        "total_layers": len(state.layers),
        "total_notes": len(state.compiled_notes),
    }


# -----------------------------
# Demo / test
# -----------------------------

if __name__ == "__main__":
    example = {
        "mission": [
            {"prompt": "read nested sets and maps", "id": 7},
            {"prompt": "weave recursion across loops", "id": 13, "meta": {"x": "alpha", "y": "beta"}},
        ],
        "payload": {
            "chunks": [
                ["tokenA tokenB", "tokenC"],
                {"deep": {"deeper": ["hello world", 42, True]}},
            ],
            "flag": False
        }
    }

    st = weave_recursion(example, max_depth=20, max_nodes=2000)
    report = compile_understanding(st, topk=6)

    # Print as JSON for easy inspection
    print(json.dumps(report, indent=2, ensure_ascii=False))
