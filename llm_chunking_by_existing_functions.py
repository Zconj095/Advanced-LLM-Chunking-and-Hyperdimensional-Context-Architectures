"""
llm_chunking_by_existing_functions.py

Concept:
An LLM "chunks" a script by each *existing* function definition.
This means we parse the Python source into an AST, find FunctionDef/AsyncFunctionDef,
and then cut the script into per-function chunks (plus optional prelude/imports).

Output:
- A JSON-serializable dict you can print/save.
- Includes: function name, signature-ish info, start/end line spans,
  and the exact source text for the function (best-effort via ast lineno).
- Handles nested functions as well (they will appear as chunks too).
"""

from __future__ import annotations

import ast
import json
from dataclasses import dataclass, asdict
from typing import Any, Dict, List, Optional, Tuple


# ----------------------------
# Data model
# ----------------------------

@dataclass
class FunctionChunk:
    kind: str  # "function" or "async_function"
    name: str
    lineno: int
    end_lineno: Optional[int]
    chunk_source: str
    parent_path: str  # e.g., "outer/inner"

    # Optional extras for chunk metadata
    args_repr: str
    decorator_list: List[str]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# ----------------------------
# Utilities
# ----------------------------

def _get_source_segment(lines: List[str], start: int, end: Optional[int]) -> str:
    """
    Best-effort slice from start..end lines (1-indexed).
    end may be None if Python version can't provide end_lineno.
    """
    if end is None:
        # Fallback: take until next "def"/EOF-ish heuristic would be complex.
        # We'll just take a single line chunk to avoid lying.
        return lines[start - 1].rstrip("\n")
    return "".join(lines[start - 1 : end]).rstrip() + "\n"


def _args_to_repr(fn: ast.AST) -> str:
    # Assumes fn is ast.FunctionDef or ast.AsyncFunctionDef
    assert isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
    args = fn.args
    parts: List[str] = []

    # positional-only
    for a in getattr(args, "posonlyargs", []):
        parts.append(a.arg)

    # regular args
    for a in args.args:
        parts.append(a.arg)

    # vararg
    if args.vararg:
        parts.append("*" + args.vararg.arg)

    # kwonlyargs
    if args.kwonlyargs:
        if not args.vararg:
            parts.append("*")  # indicate kwonly start without vararg
        for a in args.kwonlyargs:
            parts.append(a.arg)

    # kwarg
    if args.kwarg:
        parts.append("**" + args.kwarg.arg)

    return ", ".join(parts)


def _decorators_to_names(fn: ast.AST) -> List[str]:
    assert isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
    out: List[str] = []
    for d in fn.decorator_list:
        # Unparse is available on modern Python (3.9+). We'll best-effort.
        try:
            out.append(ast.unparse(d))  # type: ignore[attr-defined]
        except Exception:
            out.append(d.__class__.__name__)
    return out


# ----------------------------
# Core chunking logic
# ----------------------------

def chunk_script_by_existing_functions(
    script_source: str,
    *,
    include_prelude: bool = True,
    include_class_methods: bool = True,
    include_nested_functions: bool = True,
) -> Dict[str, Any]:
    """
    Parse a Python script and chunk it by each existing function definition.

    - include_prelude=True: returns an additional "prelude" chunk containing
      everything before the first function definition.
    - include_class_methods=True: class methods are naturally "functions" in AST
      and are included. If False, we skip methods by parent path detection.
    - include_nested_functions=True: nested defs inside functions are included.
      If False, only top-level defs are chunked.

    Note:
    This is syntax-aware. It does *not* ask an LLM to infer boundaries.
    The "LLM chunking concept" is simulated by producing chunks aligned to
    real function boundaries.
    """
    tree = ast.parse(script_source)
    lines = script_source.splitlines(keepends=True)

    first_def_lineno: Optional[int] = None
    prelude_text = ""
    if include_prelude:
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                first_def_lineno = getattr(node, "lineno", None)
                break
            if isinstance(node, ast.ClassDef):
                # If script begins with class but later functions, we still
                # want prelude before the first *any* function.
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        first_def_lineno = getattr(sub, "lineno", None)
                        break
                if first_def_lineno:
                    break

        if first_def_lineno:
            prelude_text = "".join(lines[: first_def_lineno - 1]).rstrip() + "\n"
        else:
            prelude_text = script_source.rstrip() + ("\n" if not script_source.endswith("\n") else "")

    chunks: List[FunctionChunk] = []

    # Walk AST and track parent path (very lightweight)
    def walk(node: ast.AST, parent_path: str):
        nonlocal chunks

        # We treat FunctionDef/AsyncFunctionDef nodes as chunk boundaries.
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # Filter nested vs top-level
            # We infer top-level by presence of parent path delimiter.
            is_nested = bool(parent_path)

            if not include_nested_functions and is_nested:
                # Do not chunk this nested function.
                # Still continue walking inside? Usually no, because nested defs
                # are excluded anyway.
                return

            # Filter methods if desired (best-effort):
            # If parent_path contains "class:" prefix, we skip.
            if not include_class_methods and "class:" in parent_path:
                return

            end_lineno = getattr(node, "end_lineno", None)
            lineno = getattr(node, "lineno", None)
            if lineno is None:
                return

            kind = "async_function" if isinstance(node, ast.AsyncFunctionDef) else "function"
            name = node.name
            chunk_src = _get_source_segment(lines, lineno, end_lineno)
            args_repr = _args_to_repr(node)
            decorators = _decorators_to_names(node)

            chunks.append(
                FunctionChunk(
                    kind=kind,
                    name=name,
                    lineno=lineno,
                    end_lineno=end_lineno,
                    chunk_source=chunk_src,
                    parent_path=parent_path,
                    args_repr=args_repr,
                    decorator_list=decorators,
                )
            )

            # IMPORTANT:
            # If we include this function as a chunk, we usually don't need to
            # recurse into its body for additional chunk boundaries unless
            # include_nested_functions=True (handled above).
            if include_nested_functions:
                for child in node.body:
                    walk(child, parent_path + "/" + name if parent_path or include_nested_functions else name)
            return

        # Continue walking
        for child in ast.iter_child_nodes(node):
            next_parent_path = parent_path

            # Add class context to parent path for filtering methods
            if isinstance(node, ast.ClassDef):
                next_parent_path = parent_path + "/class:" + node.name if parent_path else "class:" + node.name

            walk(child, next_parent_path)

    walk(tree, parent_path="")

    # Sort chunks by their start line for stable output
    chunks.sort(key=lambda c: (c.lineno, c.name))

    return {
        "prelude": prelude_text if include_prelude else None,
        "chunks": [c.to_dict() for c in chunks],
        "meta": {
            "chunking_strategy": "AST-defined function boundaries",
            "function_chunks_count": len(chunks),
            "include_prelude": include_prelude,
            "include_class_methods": include_class_methods,
            "include_nested_functions": include_nested_functions,
        },
    }


# ----------------------------
# Demo usage
# ----------------------------

if __name__ == "__main__":
    sample = r'''
import math

CONSTANT = 42

def top_level(a, b):
    def nested(x):
        return x * 2
    return nested(a) + b

class C:
    def method(self, z):
        return math.sin(z)

async def a_worker(msg):
    return msg.upper()
'''.lstrip("\n")

    result = chunk_script_by_existing_functions(
        sample,
        include_prelude=True,
        include_class_methods=True,
        include_nested_functions=True,
    )

    print(json.dumps(result, indent=2))
