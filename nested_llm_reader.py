"""
nested_llm_reader.py

Concept: an "LLM" that reads nested variables across:
- classes
- structs (via dataclasses)
- functions (closures + nested scopes)
- multiple code snippets

This file is intentionally self-contained and runnable. It demonstrates:
1) Multiple "code snippets" as strings.
2) A safe AST-based "reader" that extracts variables, fields, closures, and
   cross-snippet references by naming conventions.
3) A hyper-compact "quantum-ish" scoring/aggregation layer to rank what the
   LLM should attend to next (game-design flavored, but implemented deterministically).
"""

from __future__ import annotations

import ast
import dataclasses
import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple


# -----------------------------
# Example "structs" (dataclasses)
# -----------------------------

@dataclass
class StructPoint:
    x: float
    y: float


@dataclass
class StructPose:
    pos: StructPoint
    theta: float


# -----------------------------
# Example code snippets
# -----------------------------

SNIPPET_1 = r'''
class Engine:
    def __init__(self, pose, config):
        self.pose = pose
        self.config = config

    def step(self, dt):
        speed = self.config["speed"]
        self.pose.theta = self.pose.theta + speed * dt
        return self.pose

config = {"speed": 3.5}
pose = StructPose(StructPoint(1.0, 2.0), 0.0)
engine = Engine(pose, config)
'''

SNIPPET_2 = r'''
from math import sin

def controller(engine, gains):
    def inner(target_theta):
        current = engine.pose.theta
        error = target_theta - current
        torque = gains["k"] * error + gains["d"] * sin(error)
        return torque
    return inner

gains = {"k": 2.0, "d": 0.1}
policy = controller(engine, gains)
'''

SNIPPET_3 = r'''
def simulate(policy, steps, dt):
    # nested variables + generator-like flow
    t = 0.0
    for i in range(steps):
        target_theta = (i * 0.05) + 0.2
        torque = policy(target_theta)
        t = t + dt
    return t
'''


# -----------------------------
# Utility: Stable hashing + "quantum-ish" scoring
# -----------------------------

def stable_hash(s: str) -> int:
    # small deterministic hash (not cryptographic)
    h = 1469598103934665603
    for ch in s:
        h ^= ord(ch)
        h *= 1099511628211
        h &= (1 << 64) - 1
    return h


def amplitude_score(token: str, context_key: str) -> float:
    """
    Quantum-ish attention amplitude:
    - Use a phase-like term from stable hashing
    - Convert to probability-ish weight via soft magnitude
    """
    h = stable_hash(token + "|" + context_key)
    phase = (h % 10_000) / 10_000.0 * 2.0 * math.pi
    # pseudo "interference": amplitude in (-1,1), then squared as "probability"
    amp = math.sin(phase) + 0.3 * math.cos(3 * phase)
    return float(amp * amp)


# -----------------------------
# AST Reader: LLM-like extraction of nested variables
# -----------------------------

@dataclass
class SymbolRef:
    """
    A "what to read" descriptor: variable name + nesting path + scope.
    """
    name: str
    path: str          # e.g. "engine.pose.theta"
    scope: str         # e.g. "module", "class Engine", "function controller.inner"
    snippet_id: str
    kind: str           # "Name" | "Attribute" | "Call" | "Dict" etc.
    lineno: int


class NestedVariableLLMReader(ast.NodeVisitor):
    """
    Reads nested variables across multiple snippets using AST introspection.
    It does NOT execute code; it extracts structure.

    It attempts to recognize:
    - class attributes (self.<field>)
    - nested attributes (<obj>.<field>.<subfield>)
    - function closures (inner functions referencing outer variables)
    - dict literal keys (e.g. gains["k"])
    """
    def __init__(self, snippet_id: str, source: str):
        self.snippet_id = snippet_id
        self.source = source
        self.refs: List[SymbolRef] = []

        self.current_scope_stack: List[str] = ["module"]
        self.local_bindings: set[str] = set()

        # Map "object variables" to known object shapes (lightweight inference)
        # Example: if we see policy = controller(engine, gains)
        # we might infer that 'policy' depends on 'engine' and 'gains'.
        self.dependencies: Dict[str, List[str]] = {}

    # ---------- scope helpers ----------
    def _scope(self) -> str:
        return ".".join(self.current_scope_stack)

    def visit_ClassDef(self, node: ast.ClassDef):
        self.current_scope_stack.append(f"class {node.name}")
        self.generic_visit(node)
        self.current_scope_stack.pop()

    def visit_FunctionDef(self, node: ast.FunctionDef):
        self.current_scope_stack.append(f"function {node.name}")
        # register params as local-ish bindings (helps capture closures)
        for arg in node.args.args:
            self.local_bindings.add(arg.arg)
        self.generic_visit(node)
        self.current_scope_stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        # treat same as sync
        self.visit_FunctionDef(node)  # type: ignore[arg-type]

    def visit_Lambda(self, node: ast.Lambda):
        # for completeness; seldom needed
        self.generic_visit(node)

    # ---------- capturing nested attributes ----------
    def _attr_chain(self, node: ast.AST) -> Optional[List[str]]:
        """
        Convert nested Attribute chain to list:
        engine.pose.theta -> ["engine", "pose", "theta"]
        """
        if isinstance(node, ast.Attribute):
            left = self._attr_chain(node.value)
            if not left:
                return None
            return left + [node.attr]
        if isinstance(node, ast.Name):
            return [node.id]
        if isinstance(node, ast.Call):
            # policy(target_theta): not an attribute chain
            return None
        if isinstance(node, ast.Subscript):
            # gains["k"] : return ["gains", "k"] sometimes, but key can be dynamic.
            base = self._attr_chain(node.value)
            if not base:
                return None
            if isinstance(node.slice, ast.Constant):
                return base + [str(node.slice.value)]
            return base + ["<sub>"]
        return None

    def visit_Attribute(self, node: ast.Attribute):
        chain = self._attr_chain(node)
        if chain and len(chain) >= 2:
            path = ".".join(chain)
            self.refs.append(SymbolRef(
                name=chain[-1],
                path=path,
                scope=self._scope(),
                snippet_id=self.snippet_id,
                kind="Attribute",
                lineno=getattr(node, "lineno", -1),
            ))
        self.generic_visit(node)

    # ---------- capturing Name references ----------
    def visit_Name(self, node: ast.Name):
        # avoid spamming builtins and local-only noise
        if node.id in {"self", "True", "False", "None"}:
            self.generic_visit(node)
            return
        self.refs.append(SymbolRef(
            name=node.id,
            path=node.id,
            scope=self._scope(),
            snippet_id=self.snippet_id,
            kind="Name",
            lineno=getattr(node, "lineno", -1),
        ))
        self.generic_visit(node)

    # ---------- capture assignment dependencies ----------
    def visit_Assign(self, node: ast.Assign):
        # Track pattern: target = function_call(args...)
        if isinstance(node.value, ast.Call):
            call = node.value
            target_names: List[str] = []
            for t in node.targets:
                if isinstance(t, ast.Name):
                    target_names.append(t.id)

            # Extract arg names as dependencies
            arg_deps: List[str] = []
            for a in call.args:
                deps = self._extract_names_from_expr(a)
                arg_deps.extend(deps)

            # Also check keyword args
            for kw in call.keywords:
                if kw.value is None:
                    continue
                arg_deps.extend(self._extract_names_from_expr(kw.value))

            for target in target_names:
                self.dependencies.setdefault(target, [])
                for d in arg_deps:
                    if d not in self.dependencies[target]:
                        self.dependencies[target].append(d)

        self.generic_visit(node)

    def _extract_names_from_expr(self, expr: ast.AST) -> List[str]:
        """
        Extract Name identifiers from an expression recursively.
        """
        names: List[str] = []
        for n in ast.walk(expr):
            if isinstance(n, ast.Name):
                names.append(n.id)
        return names


# -----------------------------
# Aggregator: rank attention targets
# -----------------------------

def aggregate_attention(refs: List[SymbolRef], global_context: List[SymbolRef]) -> List[Tuple[SymbolRef, float]]:
    """
    Rank refs by a "quantum attention" score that uses:
    - token name
    - context keys built from other scopes/snippets
    """
    # Build context keys: scope + snippet presence
    context_keys = [f"{r.snippet_id}|{r.scope}" for r in global_context]

    ranked: List[Tuple[SymbolRef, float]] = []
    for r in refs:
        token = r.path
        ctx_key = f"{r.scope}|{r.snippet_id}"
        # base amplitude with interference across other context keys
        base = amplitude_score(token, ctx_key)
        interference = 0.0
        for ck in context_keys[::max(1, len(context_keys)//25 or 1)]:
            interference += 0.02 * amplitude_score(token, ck)
        ranked.append((r, base + interference))
    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked


# -----------------------------
# "LLM reading" orchestrator (conceptual)
# -----------------------------

def llm_read_nested_variables(snippets: Dict[str, str], top_k: int = 20) -> Dict[str, Any]:
    """
    Returns:
    - all extracted SymbolRefs
    - ranked "attention plan" for nested reads
    - dependency graph hints between snippet-level bindings
    """
    all_refs: List[SymbolRef] = []
    all_deps: Dict[str, List[str]] = {}

    readers: Dict[str, NestedVariableLLMReader] = {}
    for sid, src in snippets.items():
        tree = ast.parse(src)
        reader = NestedVariableLLMReader(snippet_id=sid, source=src)
        reader.visit(tree)
        readers[sid] = reader

        all_refs.extend(reader.refs)
        # merge dependencies
        for k, v in reader.dependencies.items():
            all_deps.setdefault(k, [])
            for dep in v:
                if dep not in all_deps[k]:
                    all_deps[k].append(dep)

    ranked = aggregate_attention(all_refs, all_refs)
    plan = [{
        "path": r.path,
        "scope": r.scope,
        "snippet": r.snippet_id,
        "kind": r.kind,
        "lineno": r.lineno,
        "attention": score
    } for (r, score) in ranked[:top_k]]

    return {
        "extracted_count": len(all_refs),
        "dependencies_hint": all_deps,
        "attention_plan": plan,
    }


# -----------------------------
# Demo run
# -----------------------------

if __name__ == "__main__":
    snippets = {
        "snippet_1": SNIPPET_1,
        "snippet_2": SNIPPET_2,
        "snippet_3": SNIPPET_3,
    }

    result = llm_read_nested_variables(snippets, top_k=18)
    print("=== LLM Nested Variable Read (AST-based, non-executing) ===")
    print(f"Extracted: {result['extracted_count']} symbol references\n")

    print("Dependencies hint (binding -> depends-on names found in call args):")
    for k, deps in sorted(result["dependencies_hint"].items()):
        print(f"  {k} <- {deps}")

    print("\nAttention plan (ranked nested reads):")
    for item in result["attention_plan"]:
        print(f"  {item['snippet']} | {item['scope']} | {item['path']} ({item['kind']}) "
              f"@{item['lineno']}  attention={item['attention']:.4f}")
