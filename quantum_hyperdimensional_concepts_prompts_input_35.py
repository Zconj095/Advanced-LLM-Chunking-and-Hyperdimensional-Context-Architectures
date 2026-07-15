#!/usr/bin/env python3
"""
Script Interconnection Explainer (Python)

Given a “root” script (or entrypoint), this tool:
1) Parses Python import relationships (static via AST).
2) Builds a directed graph of “uses / references” edges:
   - root imports other scripts/modules -> edges root -> dep
   - optionally performs a lightweight local resolution:
     tries to map module names to local .py files in a provided search path.
3) Explains:
   - What the root script imports (dependencies)
   - What scripts import/use it (reverse dependencies)
   - Transitive closure (scripts it reaches / scripts that reach it)
4) Outputs:
   - JSON graph + human-readable report

No magic: pure dependency graph + transitive reasoning.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple


@dataclass
class Node:
    module: str                 # e.g., "pkg.foo.bar" or a path-like id
    path: Optional[str] = None # local resolved .py file path, if found
    kind: str = "module"        # "module" | "file"
    imports: Set[str] = field(default_factory=set)  # outgoing edges (module ids)


@dataclass
class Edge:
    src: str
    dst: str
    reason: str  # e.g., "import", "from-import"


class ImportGraph:
    def __init__(self) -> None:
        self.nodes: Dict[str, Node] = {}
        self.edges: List[Edge] = []

    def get_or_create(self, module_id: str, path: Optional[str] = None) -> Node:
        if module_id not in self.nodes:
            self.nodes[module_id] = Node(module=module_id, path=path)
        else:
            if path and not self.nodes[module_id].path:
                self.nodes[module_id].path = path
        return self.nodes[module_id]

    def add_edge(self, src: str, dst: str, reason: str) -> None:
        s = self.get_or_create(src)
        d = self.get_or_create(dst)
        if dst not in s.imports:
            s.imports.add(dst)
        self.edges.append(Edge(src=src, dst=dst, reason=reason))

    def to_adjacency(self) -> Dict[str, List[str]]:
        return {k: sorted(list(v.imports)) for k, v in self.nodes.items()}

    def reverse_adjacency(self) -> Dict[str, List[str]]:
        rev: Dict[str, List[str]] = {k: [] for k in self.nodes.keys()}
        for e in self.edges:
            rev.setdefault(e.dst, []).append(e.src)
        for k in rev:
            rev[k] = sorted(set(rev[k]))
        return rev

    def transitive_reach(self, start: str, limit: Optional[int] = None) -> Set[str]:
        # Forward: start -> dependencies -> dependencies' dependencies ...
        visited: Set[str] = set()
        stack: List[str] = [start]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for nxt in self.nodes.get(cur, Node(cur)).imports:
                if nxt not in visited:
                    stack.append(nxt)
            if limit is not None and len(visited) >= limit:
                break
        visited.discard(start)
        return visited

    def transitive_reverse(self, target: str, limit: Optional[int] = None) -> Set[str]:
        # Backward: scripts that (directly or indirectly) depend on target
        rev = self.reverse_adjacency()
        visited: Set[str] = set()
        stack: List[str] = [target]
        while stack:
            cur = stack.pop()
            if cur in visited:
                continue
            visited.add(cur)
            for prev in rev.get(cur, []):
                if prev not in visited:
                    stack.append(prev)
            if limit is not None and len(visited) >= limit:
                break
        visited.discard(target)
        return visited


def module_id_from_path(path: str, root: str) -> str:
    """
    Convert a filesystem path to a dotted module id relative to root.
    Example:
      root=/repo
      path=/repo/pkg/foo.py -> pkg.foo
      path=/repo/pkg/bar/baz.py -> pkg.bar.baz
    """
    rel = os.path.relpath(path, root)
    rel = rel.replace(os.sep, "/")
    if rel.endswith(".py"):
        rel = rel[:-3]
    rel = rel.strip("/")
    parts = [p for p in rel.split("/") if p and p != "__init__"]
    return ".".join(parts) if parts else ""


def try_resolve_module(module_name: str, search_paths: List[str]) -> Optional[str]:
    """
    Attempt to resolve a module name to a local .py file within search_paths.
    We only handle simple local file mapping:
      pkg.mod -> <search_path>/pkg/mod.py or <search_path>/pkg/mod/__init__.py
    """
    if not module_name:
        return None

    for sp in search_paths:
        # Map pkg.mod -> sp/pkg/mod.py
        candidate_py = os.path.join(sp, *module_name.split(".")) + ".py"
        if os.path.isfile(candidate_py):
            return candidate_py

        # Map pkg.mod -> sp/pkg/mod/__init__.py
        candidate_init = os.path.join(sp, *module_name.split("."), "__init__.py")
        if os.path.isfile(candidate_init):
            return candidate_init

    return None


def extract_imports_from_ast(tree: ast.AST) -> List[Tuple[str, str]]:
    """
    Returns list of (module_name, reason).
    module_name is the string after import/from ... which is typically enough
    for dependency mapping in many cases.
    """
    imports: List[Tuple[str, str]] = []

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name:
                    imports.append((alias.name, "import"))
        elif isinstance(node, ast.ImportFrom):
            # node.module can be None for "from . import x"
            # We record only node.module when present.
            if node.module:
                imports.append((node.module, "from-import"))
            else:
                # Relative import: "from .foo import bar" or "from . import x"
                # Without the package context, we cannot uniquely resolve to module_name here.
                imports.append(("", "relative-import-ignored"))

    # Deduplicate
    seen: Set[Tuple[str, str]] = set()
    out: List[Tuple[str, str]] = []
    for mod, reason in imports:
        key = (mod, reason)
        if key not in seen:
            seen.add(key)
            out.append((mod, reason))
    return out


def analyze_script(
    root_file: str,
    graph: ImportGraph,
    search_paths: List[str],
    max_files: Optional[int] = None,
) -> None:
    """
    Analyze the root_file and recursively analyze dependencies it resolves to local modules.
    """
    root_file = os.path.abspath(root_file)
    analyzed: Set[str] = set()
    to_visit: List[str] = [root_file]

    # Determine a "project root" for module id conversion:
    # choose the longest search path that prefixes the file.
    project_root = ""
    for sp in search_paths:
        sp_abs = os.path.abspath(sp)
        if root_file.startswith(sp_abs.rstrip(os.sep) + os.sep) or root_file == sp_abs:
            if len(sp_abs) > len(project_root):
                project_root = sp_abs
    if not project_root:
        # fall back: directory of root_file
        project_root = os.path.dirname(root_file)

    def module_id_for_file(f: str) -> str:
        return module_id_from_path(f, project_root)

    while to_visit:
        cur = to_visit.pop()
        cur = os.path.abspath(cur)
        if cur in analyzed:
            continue
        analyzed.add(cur)
        if max_files is not None and len(analyzed) > max_files:
            break

        try:
            with open(cur, "r", encoding="utf-8") as fh:
                source = fh.read()
        except OSError:
            continue

        try:
            tree = ast.parse(source, filename=cur)
        except SyntaxError:
            continue

        src_module_id = module_id_for_file(cur)
        graph.get_or_create(src_module_id, path=cur)

        imports = extract_imports_from_ast(tree)
        for mod_name, reason in imports:
            if not mod_name:
                continue
            resolved = try_resolve_module(mod_name, search_paths)
            if resolved:
                dst_module_id = module_id_for_file(resolved)
                graph.add_edge(src_module_id, dst_module_id, reason=reason)
                if resolved not in analyzed and resolved not in to_visit:
                    to_visit.append(resolved)
            else:
                # external dependency (stdlib/site-packages) - keep as an unresolved node id
                graph.add_edge(src_module_id, mod_name, reason=reason)
                graph.get_or_create(mod_name, path=None)


def explain_graph(graph: ImportGraph, root_module: str, topk: int = 30) -> str:
    """
    Human-readable explanation with:
    - Direct dependencies
    - Reverse dependencies
    - Transitive closure (forward/back)
    """
    if root_module not in graph.nodes:
        return f"[!] Root module '{root_module}' not present in graph."

    rev = graph.reverse_adjacency()

    direct = sorted(graph.nodes[root_module].imports)
    direct_rev = sorted(rev.get(root_module, []))

    forward = sorted(graph.transitive_reach(root_module))
    backward = sorted(graph.transitive_reverse(root_module))

    # Keep report tidy
    direct = direct[:topk]
    direct_rev = direct_rev[:topk]
    forward = forward[:topk]
    backward = backward[:topk]

    lines: List[str] = []
    lines.append(f"=== Interconnection Report ===")
    lines.append(f"Root: {root_module}")
    lines.append("")
    lines.append(f"Directly USED by root (imports): ({len(direct)})")
    for d in direct:
        lines.append(f"  - {d}")
    lines.append("")
    lines.append(f"Directly REFERENCING root (reverse imports): ({len(direct_rev)})")
    for s in direct_rev:
        lines.append(f"  - {s}")
    lines.append("")
    lines.append(f"Transitive USED modules (closure forward): ({len(forward)})")
    for d in forward:
        lines.append(f"  - {d}")
    lines.append("")
    lines.append(f"Transitive REFERENCING modules (closure backward): ({len(backward)})")
    for s in backward:
        lines.append(f"  - {s}")

    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build and explain import interconnection graph for Python scripts.")
    ap.add_argument("root_file", help="Path to the entrypoint script to analyze.")
    ap.add_argument(
        "--search-path",
        action="append",
        default=[],
        help="Project root(s) to resolve local modules. Can be provided multiple times.",
    )
    ap.add_argument("--max-files", type=int, default=None, help="Optional limit on analyzed files.")
    ap.add_argument("--json-out", default=None, help="Optional path to write graph JSON.")
    args = ap.parse_args()

    root_file = os.path.abspath(args.root_file)

    search_paths = [os.path.abspath(p) for p in args.search_path]
    if not search_paths:
        # default: directory containing root_file
        search_paths = [os.path.dirname(root_file)]

    graph = ImportGraph()
    analyze_script(root_file, graph, search_paths=search_paths, max_files=args.max_files)

    # Determine root module id
    # We recompute a plausible module id using the longest prefix search path
    project_root = ""
    for sp in search_paths:
        sp_abs = os.path.abspath(sp)
        if root_file.startswith(sp_abs.rstrip(os.sep) + os.sep) or root_file == sp_abs:
            if len(sp_abs) > len(project_root):
                project_root = sp_abs
    if not project_root:
        project_root = os.path.dirname(root_file)

    root_module = module_id_from_path(root_file, project_root)

    report = explain_graph(graph, root_module=root_module)
    print(report)

    if args.json_out:
        data = {
            "nodes": {
                k: {"path": v.path, "kind": v.kind, "imports": sorted(v.imports)}
                for k, v in graph.nodes.items()
            },
            "edges": [{"src": e.src, "dst": e.dst, "reason": e.reason} for e in graph.edges],
            "adjacency": graph.to_adjacency(),
            "reverse_adjacency": graph.reverse_adjacency(),
        }
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as fh:
            json.dump(data, fh, indent=2)
        print(f"\n[OK] Wrote JSON graph to: {args.json_out}")


if __name__ == "__main__":
    main()
