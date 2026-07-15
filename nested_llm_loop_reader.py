# nested_llm_reader.py
# Concept: An LLM-like "reader" that understands nested data across loops.
# This is a simulation for game/design/AI-logic prototyping: no actual model calls.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union
import copy
import re


JsonLike = Union[Dict[str, Any], List[Any], str, int, float, bool, None]


@dataclass
class ReadEvent:
    path: Tuple[Union[str, int], ...]
    kind: str  # e.g., "enter", "scalar", "iterate", "exit", "key"
    value_summary: str


@dataclass
class Understanding:
    """
    A compact "understanding state" the LLM-reader accumulates while walking nested structures.
    """
    events: List[ReadEvent]
    schema_hints: Dict[str, Any]
    invariants: List[str]
    extracted: Dict[str, Any]

    def add_event(self, path: Tuple[Union[str, int], ...], kind: str, value: Any):
        self.events.append(
            ReadEvent(
                path=path,
                kind=kind,
                value_summary=summarize(value)
            )
        )

    def __repr__(self) -> str:
        return (
            f"Understanding(events={len(self.events)}, "
            f"schema_hints={list(self.schema_hints.keys())}, "
            f"invariants={len(self.invariants)}, "
            f"extracted={list(self.extracted.keys())})"
        )


def summarize(x: Any, max_len: int = 80) -> str:
    s = repr(x)
    s = re.sub(r"\s+", " ", s)
    return s if len(s) <= max_len else s[: max_len - 3] + "..."


def is_scalar(x: Any) -> bool:
    return isinstance(x, (str, int, float, bool)) or x is None


def default_key_feature(key: str) -> str:
    # Lightweight "semantic" heuristics for game/design logic.
    k = key.lower()
    if any(t in k for t in ("id", "uuid", "key", "token")):
        return "identifier"
    if any(t in k for t in ("name", "label", "title")):
        return "label"
    if any(t in k for t in ("count", "len", "size", "n")):
        return "count"
    if any(t in k for t in ("flag", "enabled", "valid", "ok")):
        return "boolean"
    if any(t in k for t in ("time", "date", "ts", "timestamp")):
        return "time"
    if any(t in k for t in ("value", "amount", "price", "cost")):
        return "numeric_value"
    return "generic"


class NestedLLMReader:
    """
    Simulated LLM "reader" that:
      - traverses nested structures
      - models "understanding across loops" by aggregating per-iteration summaries
      - learns simple schema hints (types, key roles)
      - extracts fields based on path and key semantics
    """

    def __init__(
        self,
        *,
        on_event: Optional[Callable[[ReadEvent], None]] = None,
        max_depth: int = 50
    ):
        self.on_event = on_event
        self.max_depth = max_depth

    def read(self, data: JsonLike) -> Understanding:
        u = Understanding(events=[], schema_hints={}, invariants=[], extracted={})
        self._walk(
            data=data,
            path=tuple(),
            u=u,
            depth=0,
            loop_ctx=[]
        )
        # finalize invariants / schema hints
        self._finalize(u)
        return u

    def _walk(
        self,
        data: Any,
        path: Tuple[Union[str, int], ...],
        u: Understanding,
        depth: int,
        loop_ctx: List[str]
    ):
        if depth > self.max_depth:
            u.add_event(path, "exit(depth_limit)", f"max_depth={self.max_depth}")
            return

        if isinstance(data, dict):
            u.add_event(path, "enter(dict)", data)

            # "Across loops" idea: keys act like an outer iteration space.
            keys = list(data.keys())
            u.add_event(
                path,
                "iterate(dict_keys)",
                f"n_keys={len(keys)} keys={keys[:8]}{'...' if len(keys) > 8 else ''}"
            )

            # Schema hints: key->role and observed types.
            for k in keys:
                key_path = path + (k,)
                role = default_key_feature(str(k))
                t = type(data[k]).__name__
                u.schema_hints.setdefault(role, {"keys": set(), "types": set()})
                u.schema_hints[role]["keys"].add(str(k))
                u.schema_hints[role]["types"].add(t)

                u.add_event(key_path, "key", f"{k}::{role}::{t}")
                self._walk(
                    data=data[k],
                    path=key_path,
                    u=u,
                    depth=depth + 1,
                    loop_ctx=loop_ctx + [f"dict({len(keys)})"]
                )

            u.add_event(path, "exit(dict)", f"keys={len(keys)}")

        elif isinstance(data, list):
            u.add_event(path, "enter(list)", f"len={len(data)}")
            n = len(data)

            # "Across loops": treat each index as an iteration, compare shape.
            u.add_event(path, "iterate(list_indices)", f"n={n}")
            shapes: List[str] = []

            for i, item in enumerate(data):
                idx_path = path + (i,)
                # loop context helps the reader "reason across iterations"
                iter_ctx = loop_ctx + [f"list({n})"]

                if is_scalar(item):
                    shape = f"scalar({type(item).__name__})"
                elif isinstance(item, dict):
                    shape = f"dict(keys={len(item)})"
                elif isinstance(item, list):
                    shape = f"list(len={len(item)})"
                else:
                    shape = f"other({type(item).__name__})"

                shapes.append(shape)
                u.add_event(idx_path, "iterate(item)", f"i={i} shape={shape} ctx={iter_ctx[-2:]}")

                # Extract common invariants like "every item has key X"
                self._maybe_extract_loopwise_invariants(
                    parent_path=path,
                    idx=i,
                    item=item,
                    u=u
                )

                self._walk(
                    data=item,
                    path=idx_path,
                    u=u,
                    depth=depth + 1,
                    loop_ctx=iter_ctx
                )

            # post-iteration: record shape consistency
            shape_counts: Dict[str, int] = {}
            for s in shapes:
                shape_counts[s] = shape_counts.get(s, 0) + 1
            u.schema_hints.setdefault("loop_shape_signature", {"by_list_path": {}})
            u.schema_hints["loop_shape_signature"]["by_list_path"][path] = shape_counts

            u.add_event(path, "exit(list)", f"shape_counts={shape_counts}")

        else:
            # scalar / terminal
            u.add_event(path, "scalar", data)

            # lightweight extraction rules: collect certain scalars by semantic role
            # (We can't rely on parent key here without parent context; we approximate.)
            # You can extend this with richer "context capture".
            if isinstance(data, (int, float)):
                # if there is a numeric leaf, store it by full path string
                u.extracted.setdefault("numbers", {})[path_to_str(path)] = data
            elif isinstance(data, str):
                # store short strings; could be labels/tags
                if len(data) <= 64:
                    u.extracted.setdefault("strings", {})[path_to_str(path)] = data

    def _maybe_extract_loopwise_invariants(self, parent_path, idx, item, u: Understanding):
        """
        Example "LLM across loops" behavior:
          If list items are dicts, track which keys appear consistently.
        """
        if not isinstance(item, dict):
            return

        # record keys observed at this list
        keys = set(item.keys())
        marker = f"{path_to_str(parent_path)}"

        # Use schema_hints to store "per-list key occurrence"
        store = u.schema_hints.setdefault("loop_key_coverage", {}).setdefault(marker, {})
        store.setdefault("seen_count", 0)
        store["seen_count"] += 1

        store.setdefault("keys", {})
        for k in keys:
            store["keys"][k] = store["keys"].get(k, 0) + 1

        # If later we finalize, we can infer invariants: keys present in ~all iterations.

    def _finalize(self, u: Understanding):
        # Convert sets to lists for JSON friendliness
        for role, meta in list(u.schema_hints.items()):
            if isinstance(meta, dict):
                for k in list(meta.keys()):
                    if isinstance(meta[k], set):
                        meta[k] = sorted(list(meta[k]))

        # Derive invariants for loop_key_coverage
        lkc = u.schema_hints.get("loop_key_coverage", {})
        for list_path_str, info in lkc.items():
            seen = info.get("seen_count", 0)
            key_counts = info.get("keys", {})
            if seen <= 0:
                continue
            if key_counts:
                # keys that appear in all iterations => strong invariant
                consistent = [k for k, c in key_counts.items() if c == seen]
                if consistent:
                    u.invariants.append(
                        f"List@{list_path_str} has invariant keys_in_every_item={sorted(consistent)} (n={seen})"
                    )

                # keys that appear frequently => soft invariant
                freq = [k for k, c in key_counts.items() if c / seen >= 0.66]
                if freq:
                    u.invariants.append(
                        f"List@{list_path_str} has frequent keys>=66%={sorted(freq)} (n={seen})"
                    )


def path_to_str(path: Tuple[Union[str, int], ...]) -> str:
    def fmt(p):
        if isinstance(p, int):
            return f"[{p}]"
        # quote strings with special chars
        if re.search(r"[^A-Za-z0-9_]", p):
            return f".{repr(p)}"
        return f".{p}"

    if not path:
        return "$"
    s = "$"
    for p in path:
        s += fmt(p)
    return s


if __name__ == "__main__":
    # Demo nested data with nested loops: dict->list->dict->list etc.
    sample = {
        "run_id": "abc-123",
        "batches": [
            {
                "name": "alpha",
                "items": [
                    {"id": 1, "value": 3.14, "enabled": True},
                    {"id": 2, "value": 2.72, "enabled": False},
                ],
            },
            {
                "name": "beta",
                "items": [
                    {"id": 3, "value": 1.41, "enabled": True},
                    {"id": 4, "value": 0.577, "enabled": True},
                ],
            },
        ],
    }

    reader = NestedLLMReader(max_depth=20)
    understanding = reader.read(sample)

    print("=== Understanding Summary ===")
    print(understanding)
    print("\n=== Invariants inferred across loops ===")
    for inv in understanding.invariants:
        print("-", inv)

    print("\n=== Extracted (numbers) ===")
    for k, v in list(understanding.extracted.get("numbers", {}).items())[:10]:
        print(k, "=>", v)

    print("\n=== Extracted (strings) ===")
    for k, v in list(understanding.extracted.get("strings", {}).items())[:10]:
        print(k, "=>", v)

    print("\n=== Event Trace (first 30) ===")
    for ev in understanding.events[:30]:
        print(f"{path_to_str(ev.path):<40} {ev.kind:<18} {ev.value_summary}")
