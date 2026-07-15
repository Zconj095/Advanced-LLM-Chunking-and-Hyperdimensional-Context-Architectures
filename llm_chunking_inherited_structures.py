# llm_chunking_inherited_structures.py
# Concept: "LLM Chunking inherited structures across multiple classes"
#
# Goal (game-design / quantum-cognition flavored):
# 1) Discover where inherited structure begins (crossover / boundary points)
# 2) Measure density (information concentration per chunk)
# 3) Estimate "depth" (nesting / distance through inheritance / composition)
# 4) Provide chunk boundaries and a per-class "structure signature"
#
# Notes:
# - Works on Python source by AST inspection (no runtime execution).
# - "Depth" here is formalized as inheritance distance + structural nesting.
# - "Density" is derived from token-like counts of AST nodes + complexity weighting.

from __future__ import annotations

import ast
import hashlib
import math
import re
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Tuple, Iterable


# -----------------------------
# Data model
# -----------------------------

@dataclass
class Chunk:
    """A chunk is a contiguous structural region inside a class."""
    chunk_id: str
    path: str                   # e.g., "ClassA.methods[foo].body"
    start_line: int
    end_line: int
    inherited_from: Optional[str]
    depth_score: float
    density_score: float
    boundary_type: str         # "inherit_start" | "nest_boundary" | "module_boundary" | "unknown"

@dataclass
class ClassSignature:
    """Signature describing inherited structure density/depth and boundaries."""
    name: str
    module: str
    bases: List[str]
    inheritance_distance_map: Dict[str, int]
    chunks: List[Chunk]
    # aggregate stats
    total_density: float
    max_depth: float
    boundary_report: List[Tuple[str, str]]  # (boundary_type, where)


# -----------------------------
# Utilities
# -----------------------------

def sha1_short(s: str, n: int = 10) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:n]


def safe_unparse(node: ast.AST) -> str:
    """Best-effort textual summary of a node."""
    try:
        # Python 3.9+ has ast.unparse; fallback if unavailable.
        return ast.unparse(node)  # type: ignore[attr-defined]
    except Exception:
        return node.__class__.__name__


def node_kind(node: ast.AST) -> str:
    return node.__class__.__name__


def guess_base_names(cls: ast.ClassDef) -> List[str]:
    bases: List[str] = []
    for b in cls.bases:
        if isinstance(b, ast.Name):
            bases.append(b.id)
        elif isinstance(b, ast.Attribute):
            # e.g., module.Base
            bases.append(b.attr)
        else:
            bases.append(safe_unparse(b))
    return bases


# -----------------------------
# AST structural scoring
# -----------------------------

# "Density" proxy:
# - Count AST nodes in region
# - Weight node types by "information cost"
# - Penalize overly generic regions
#
# "Depth" proxy:
# - Inheritance distance: deeper base chain => higher depth
# - Structural nesting: if region is inside nested defs/loops/ifs => increases
#
# Boundary detection:
# - Inherited structure begins when a class overrides/mirrors region
# - We'll approximate by:
#   - methods in subclass sharing same name as base methods => inherit boundary
#   - or docstring/annotation patterns showing continuity (best-effort)
#
# This is a design tool, not a perfect semantic interpreter.


NODE_WEIGHTS: Dict[str, float] = {
    "FunctionDef": 2.0,
    "AsyncFunctionDef": 2.0,
    "ClassDef": 3.5,
    "Assign": 1.2,
    "AnnAssign": 1.4,
    "Return": 1.1,
    "If": 1.2,
    "For": 1.2,
    "While": 1.2,
    "Try": 1.5,
    "With": 1.0,
    "Call": 1.3,
    "Attribute": 1.0,
    "Subscript": 1.2,
    "BinOp": 1.1,
    "BoolOp": 1.0,
    "Compare": 1.1,
    "Name": 0.6,
    "Constant": 0.8,
    "Raise": 1.4,
    "ImportFrom": 0.7,
    "Import": 0.7,
    "Expr": 0.6,
    "Pass": 0.2,
}


def weight_for(node: ast.AST) -> float:
    return NODE_WEIGHTS.get(node_kind(node), 0.8)


def iter_nodes_with_depth(root: ast.AST, max_depth_cap: int = 64) -> Iterable[Tuple[ast.AST, int]]:
    """
    Yield (node, nesting_depth) where nesting_depth increases inside statements/defs.
    """
    def rec(n: ast.AST, d: int) -> Iterable[Tuple[ast.AST, int]]:
        if d > max_depth_cap:
            return
        yield (n, d)
        for child in ast.iter_child_nodes(n):
            # Increase depth for block-creating constructs
            inc = 1 if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.If, ast.For, ast.While, ast.Try, ast.With)) else 0
            yield from rec(child, min(max_depth_cap, d + inc))
    yield from rec(root, 0)


def compute_region_density(region: ast.AST) -> float:
    nodes = list(iter_nodes_with_depth(region))
    if not nodes:
        return 0.0
    # info score: weighted node count
    score = 0.0
    for n, _d in nodes:
        score += weight_for(n)
    # normalize by size
    # Use log compression so huge regions don't dominate
    return math.log(1.0 + score)


def compute_region_depth(region: ast.AST) -> float:
    nodes = list(iter_nodes_with_depth(region))
    if not nodes:
        return 0.0
    max_d = max(d for _n, d in nodes)
    mean_d = sum(d for _n, d in nodes) / len(nodes)
    # Depth score combines max and mean with diminishing returns
    return (0.65 * math.log(1.0 + max_d)) + (0.35 * math.log(1.0 + mean_d))


# -----------------------------
# Inheritance distance
# -----------------------------

def build_class_index(module_ast: ast.Module) -> Dict[str, ast.ClassDef]:
    idx: Dict[str, ast.ClassDef] = {}
    for node in module_ast.body:
        if isinstance(node, ast.ClassDef):
            idx[node.name] = node
    return idx


def compute_inheritance_distances(
    class_name: str,
    class_index: Dict[str, ast.ClassDef],
    max_depth: int = 12
) -> Dict[str, int]:
    """
    BFS/shortest-path inheritance graph using declared bases.
    """
    distances: Dict[str, int] = {}
    if class_name not in class_index:
        return distances

    queue: List[Tuple[str, int]] = [(class_name, 0)]
    seen = set([class_name])

    while queue:
        cur, d = queue.pop(0)
        if d > max_depth:
            continue
        if cur != class_name:
            distances[cur] = d

        cls = class_index.get(cur)
        if cls is None:
            continue

        for b in guess_base_names(cls):
            if b not in seen:
                seen.add(b)
                queue.append((b, d + 1))

    return distances


# -----------------------------
# Chunking logic
# -----------------------------

def get_method_summaries(cls: ast.ClassDef) -> Dict[str, ast.FunctionDef]:
    methods: Dict[str, ast.FunctionDef] = {}
    for n in cls.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            methods[n.name] = n  # type: ignore[assignment]
    return methods


def chunk_class_structure(
    cls: ast.ClassDef,
    module_name: str,
    class_index: Dict[str, ast.ClassDef],
    inherited_distance_map: Dict[str, int],
    max_chunks: int = 48
) -> List[Chunk]:
    """
    Produce chunks representing likely inherited regions:
    - class-level fields / annotations
    - methods (defs)
    - nested structures within each method (approx: entire method body as a chunk)
    """
    chunks: List[Chunk] = []

    # Gather base methods for boundary detection
    base_methods: Dict[str, List[str]] = {}  # base_name -> list(method names)
    for base_name in inherited_distance_map.keys():
        base_cls = class_index.get(base_name)
        if base_cls:
            base_methods[base_name] = list(get_method_summaries(base_cls).keys())

    sub_methods = get_method_summaries(cls)

    # 1) Class-level assignments / annotated assignments / docstring
    # We'll treat those as "inherited candidate surface"
    class_body_items = [n for n in cls.body]
    for item in class_body_items:
        if not hasattr(item, "lineno"):
            continue
        if len(chunks) >= max_chunks:
            break

        # Skip private helper constructs that are too noisy? (keep them but lower density)
        inherited_from = None
        boundary_type = "module_boundary"

        # Docstring: not a method; still structural.
        if isinstance(item, ast.Expr) and isinstance(getattr(item, "value", None), ast.Constant):
            # not "inherited_from"; just a shallow boundary
            boundary_type = "module_boundary"
        elif isinstance(item, (ast.Assign, ast.AnnAssign)):
            # If same attribute exists in a base class => inheritance boundary
            for base_name, dist in inherited_distance_map.items():
                base_cls = class_index.get(base_name)
                if not base_cls:
                    continue
                found = False
                for bn in base_cls.body:
                    if isinstance(bn, (ast.Assign, ast.AnnAssign)):
                        if isinstance(bn, ast.AnnAssign) and isinstance(bn.target, ast.Name):
                            if isinstance(item, ast.AnnAssign) and isinstance(item.target, ast.Name):
                                if bn.target.id == item.target.id:
                                    found = True
                        elif isinstance(bn, ast.Assign):
                            # best-effort: match first target name
                            if isinstance(item, ast.Assign) and item.targets:
                                bts = bn.targets[0]
                                its = item.targets[0]
                                if isinstance(bts, ast.Name) and isinstance(its, ast.Name) and bts.id == its.id:
                                    found = True
                if found:
                    inherited_from = base_name
                    boundary_type = "inherit_start"
                    break

        region = item
        depth_score = compute_region_depth(region)
        density_score = compute_region_density(region)

        # Add inheritance depth if inherited_from exists
        if inherited_from:
            depth_score += 0.6 * math.log(1.0 + inherited_distance_map.get(inherited_from, 0))

        path = f"Class({cls.name}).{node_kind(item)}"
        start_line = getattr(item, "lineno", -1)
        end_line = getattr(item, "end_lineno", start_line)

        chunk_id = sha1_short(f"{cls.name}|{path}|{start_line}:{end_line}", 12)
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                path=path,
                start_line=start_line,
                end_line=end_line,
                inherited_from=inherited_from,
                depth_score=float(density_score * 0.25 + depth_score),  # coupled
                density_score=float(density_score),
                boundary_type=boundary_type
            )
        )

    # 2) Methods: boundary when overriding base method name
    for name, m in sub_methods.items():
        if len(chunks) >= max_chunks:
            break

        inherited_from = None
        boundary_type = "nest_boundary"

        # determine if any base has same method name
        for base_name, dist in inherited_distance_map.items():
            base_cls = class_index.get(base_name)
            if not base_cls:
                continue
            if name in get_method_summaries(base_cls):
                inherited_from = base_name
                boundary_type = "inherit_start"
                break

        region = m
        density = compute_region_density(region)
        depth = compute_region_depth(region)

        if inherited_from:
            depth += 0.9 * math.log(1.0 + inherited_distance_map.get(inherited_from, 0))

        path = f"Class({cls.name}).method({name})"
        start_line = getattr(m, "lineno", -1)
        end_line = getattr(m, "end_lineno", start_line)

        chunk_id = sha1_short(f"{cls.name}|{name}|{start_line}:{end_line}|{inherited_from}", 12)
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                path=path,
                start_line=start_line,
                end_line=end_line,
                inherited_from=inherited_from,
                depth_score=float(depth),
                density_score=float(density),
                boundary_type=boundary_type
            )
        )

    return chunks


# -----------------------------
# Main extraction
# -----------------------------

def analyze_source(source: str, module_name: str = "<module>") -> Dict[str, ClassSignature]:
    """
    Returns per-class signatures:
    - inherited structure begin points (approx)
    - density/depth of chunks
    """
    tree = ast.parse(source)
    class_index = build_class_index(tree)

    results: Dict[str, ClassSignature] = {}
    for cls_name, cls in class_index.items():
        bases = guess_base_names(cls)
        dist_map = compute_inheritance_distances(cls_name, class_index)

        chunks = chunk_class_structure(
            cls=cls,
            module_name=module_name,
            class_index=class_index,
            inherited_distance_map=dist_map,
        )

        total_density = float(sum(c.density_score for c in chunks))
        max_depth = float(max((c.depth_score for c in chunks), default=0.0))

        boundary_report = []
        for c in chunks:
            boundary_report.append((c.boundary_type, c.path if c.inherited_from is None else f"{c.path} <- {c.inherited_from}"))

        results[cls_name] = ClassSignature(
            name=cls_name,
            module=module_name,
            bases=bases,
            inheritance_distance_map=dist_map,
            chunks=chunks,
            total_density=total_density,
            max_depth=max_depth,
            boundary_report=boundary_report
        )

    return results


# -----------------------------
# CLI / Example usage
# -----------------------------

if __name__ == "__main__":
    demo = r'''
class Base:
    x = 1
    y: int = 2

    def foo(self, a):
        if a > 0:
            return a + self.x
        return 0

    def bar(self):
        return self.y

class Child(Base):
    y: int = 10

    def foo(self, a):
        total = 0
        for i in range(a):
            total = total + i
        return total + self.y

    def baz(self):
        return "hello"

class GrandChild(Child):
    def bar(self):
        try:
            return super().bar()
        except Exception:
            return 0
'''
    sigs = analyze_source(demo, module_name="demo_module")

    for cls_name, sig in sigs.items():
        print("\n=== ClassSignature:", cls_name, "===")
        print("Bases:", sig.bases)
        print("Inheritance distances:", sig.inheritance_distance_map)
        print("Total density:", round(sig.total_density, 3))
        print("Max depth:", round(sig.max_depth, 3))
        print("Top chunks (by density):")
        for c in sorted(sig.chunks, key=lambda x: x.density_score, reverse=True)[:6]:
            print(
                f"- {c.boundary_type:>14} | {c.path} [{c.start_line}-{c.end_line}] "
                f"| density={c.density_score:.3f} depth={c.depth_score:.3f} "
                f"| inherited_from={c.inherited_from}"
            )
