# llm_chunked_multilang_router.py
"""
Concept: An LLM that chunks multiple programming languages, maps symbol-level
interfaces, and understands how they connect across language boundaries.

This file is a *design sketch* implemented in Python:
- Chunker: splits code into semantically meaningful segments
- LanguageDetector: tags each chunk with a language
- SymbolExtractor: extracts "interfaces" (imports, function defs, exports, types)
- GraphBuilder: builds a cross-language dependency graph
- Connector: proposes how chunks connect (e.g., JS calls into Python module API)
- Assembler: orders and emits a coherent "transpiled plan" output

No magical behavior: everything is deterministic plumbing that models the idea.
"""

from __future__ import annotations

import re
import json
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional, Iterable
from collections import defaultdict


# -----------------------------
# Data models
# -----------------------------

@dataclass(frozen=True)
class Chunk:
    id: str
    lang: str
    span: Tuple[int, int]
    text: str
    symbols_in: Tuple[str, ...]      # e.g., imported names, called APIs
    symbols_out: Tuple[str, ...]     # e.g., exported names, defined functions/classes
    symbols_type: Tuple[str, ...]    # e.g., {"type:class", "type:function"} compressed as strings

@dataclass(frozen=True)
class Edge:
    src: str         # chunk id
    dst: str         # chunk id
    kind: str        # e.g., "calls", "imports", "exports_to"
    confidence: float

@dataclass
class AssemblyPlan:
    ordered_chunks: List[str]
    edges: List[Edge]
    notes: List[str]


# -----------------------------
# Utilities
# -----------------------------

def _norm_name(s: str) -> str:
    s = s.strip()
    # Remove common wrappers for comparisons
    s = re.sub(r"^[\s\(\[\{]*", "", s)
    s = re.sub(r"[\s\)\]\}\;,\:]*$", "", s)
    return s

def _tokenize_identifiers(text: str) -> List[str]:
    # Conservative identifier extraction
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*", text)


# -----------------------------
# Chunking
# -----------------------------

class Chunker:
    """
    Chunking strategy:
    - For each language block, split by likely semantic boundaries:
      * Python: def/class boundaries + import sections
      * JS/TS: export/function declarations + import statements + class/function bodies
      * SQL: semicolon-separated statements
    - In mixed code, we apply heuristic separators; in real systems you'd use a parser.
    """

    def __init__(self, max_chars: int = 1200, overlap: int = 120):
        self.max_chars = max_chars
        self.overlap = overlap

    def chunk(self, code: str, lang: str) -> List[Tuple[str, Tuple[int, int]]]:
        # Simple heuristic chunking by boundaries, then fallback to windowing.
        boundaries: List[int] = []

        if lang == "python":
            for m in re.finditer(r"^(def\s+\w+\s*\(|class\s+\w+\s*\(|import\s+|from\s+\w+\s+import\s+)",
                                code, flags=re.M):
                boundaries.append(m.start())
        elif lang in ("javascript", "typescript"):
            for m in re.finditer(r"^(import\s.+|export\s+(?:default\s+)?(?:class|function)|"
                                 r"(?:function\s+\w+\s*\(|class\s+\w+\s*\{|const\s+\w+\s*=|let\s+\w+\s*=))",
                                code, flags=re.M):
                boundaries.append(m.start())
        elif lang == "sql":
            # statement boundaries by semicolon
            for m in re.finditer(r";\s*(?:\n|$)", code):
                boundaries.append(m.end())

        boundaries = sorted(set(boundaries))
        if not boundaries:
            boundaries = [0]

        # If too many boundary points, we still window.
        chunks: List[Tuple[str, Tuple[int, int]]] = []
        starts = boundaries
        if starts[0] != 0:
            starts = [0] + starts

        for i, s in enumerate(starts):
            e = starts[i + 1] if i + 1 < len(starts) else len(code)
            segment = code[s:e].strip("\n")
            if not segment.strip():
                continue
            # Enforce size limits
            if len(segment) <= self.max_chars:
                chunks.append((segment, (s, e)))
            else:
                chunks.extend(self._window_chunk(segment, base_start=s))
        return chunks

    def _window_chunk(self, segment: str, base_start: int) -> List[Tuple[str, Tuple[int, int]]]:
        out: List[Tuple[str, Tuple[int, int]]] = []
        i = 0
        while i < len(segment):
            j = min(len(segment), i + self.max_chars)
            sub = segment[i:j].strip("\n")
            if sub.strip():
                out.append((sub, (base_start + i, base_start + j)))
            i = j - self.overlap
            if i < 0:
                i = 0
            if j == len(segment):
                break
        return out


# -----------------------------
# Language detection (heuristic)
# -----------------------------

class LanguageDetector:
    """
    Very heuristic detection.
    In a real system you'd use file extension + parser.
    Here we accept a "code fence" style or single-lang input.
    """

    LANGS = ("python", "typescript", "javascript", "sql")

    def detect(self, code: str) -> List[Tuple[str, str]]:
        """
        Returns list of (lang, block_text). Supports markdown code fences:
        ```python ... ```
        """
        fence_pat = re.compile(r"```(\w+)\s*\n(.*?)```", flags=re.S)
        blocks: List[Tuple[str, str]] = []
        for m in fence_pat.finditer(code):
            lang = (m.group(1) or "").strip().lower()
            body = m.group(2) or ""
            if lang in self.LANGS:
                blocks.append((lang, body))
        if blocks:
            return blocks

        # Fallback: attempt to infer
        # SQL: presence of SELECT/FROM/CREATE
        if re.search(r"\bSELECT\b|\bFROM\b|\bCREATE\b", code, flags=re.I):
            return [("sql", code)]
        # TS/JS: export/import keywords and type annotations
        if re.search(r"\bexport\b|\bimport\b", code):
            if re.search(r":\s*\w+[\w\[\]\<\>]*\s*(=|;|\)|,)", code):
                return [("typescript", code)]
            return [("javascript", code)]
        # Python: def/class/import
        if re.search(r"^\s*(def|class)\s+\w+", code, flags=re.M) or re.search(r"^\s*(import|from)\s+\w+", code, flags=re.M):
            return [("python", code)]

        # Default
        return [("python", code)]


# -----------------------------
# Symbol extraction
# -----------------------------

class SymbolExtractor:
    """
    Extract lightweight "interfaces":
    - Python: defined function/class names; imports; calls like module.func(...)
    - JS/TS: imports/exports, named exports; calls like foo.bar(...), fetch(...)
    - SQL: table references, function/proc calls (very heuristic)
    """

    def extract(self, chunk_text: str, lang: str) -> Tuple[Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
        in_syms: List[str] = []
        out_syms: List[str] = []
        type_syms: List[str] = []

        if lang == "python":
            # imports
            for m in re.finditer(r"^\s*from\s+([A-Za-z_][A-Za-z0-9_\.]*)\s+import\s+(.+)$", chunk_text, flags=re.M):
                mod = m.group(1)
                names = m.group(2)
                in_syms.append(mod)
                for name in re.split(r",\s*", names):
                    name = name.strip()
                    name = re.sub(r"\s+as\s+.+$", "", name)
                    if name:
                        in_syms.append(name)
            for m in re.finditer(r"^\s*import\s+([A-Za-z_][A-Za-z0-9_\.]*)(?:\s+as\s+(\w+))?", chunk_text, flags=re.M):
                mod = m.group(1)
                asname = m.group(2)
                in_syms.append(mod)
                if asname:
                    in_syms.append(asname)

            # defs/exports
            for m in re.finditer(r"^\s*(def|class)\s+([A-Za-z_][A-Za-z0-9_]*)\s*(\(|:)", chunk_text, flags=re.M):
                kind = m.group(1)
                name = m.group(2)
                out_syms.append(name)
                type_syms.append(f"type:{kind}")

            # calls: module.func(...)
            for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\.\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(", chunk_text):
                in_syms.append(_norm_name(f"{m.group(1)}.{m.group(2)}"))
            # bare function calls: foo(...)
            # (only include ones that look like local or imported names by heuristic)
            for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", chunk_text):
                in_syms.append(m.group(1))

        elif lang in ("javascript", "typescript"):
            # imports
            for m in re.finditer(r"^\s*import\s+(.+?)\s+from\s+['\"](.+?)['\"]\s*;?\s*$", chunk_text, flags=re.M):
                spec = m.group(1).strip()
                mod = m.group(2)
                in_syms.append(mod)
                # named imports: { a, b as c }
                brace = re.search(r"\{\s*(.*?)\s*\}", spec)
                if brace:
                    parts = [p.strip() for p in brace.group(1).split(",") if p.strip()]
                    for p in parts:
                        p = re.sub(r"\s+as\s+.+$", "", p)
                        in_syms.append(p)
                # default import: import Foo from ...
                default = re.match(r"^([A-Za-z_][A-Za-z0-9_]*)", spec)
                if default and "{" not in spec:
                    in_syms.append(default.group(1))

            # exports
            # export function X(...) / export class X / export { A, B as C }
            for m in re.finditer(r"^\s*export\s+(?:async\s+)?(function|class)\s+([A-Za-z_][A-Za-z0-9_]*)\s*\(", chunk_text, flags=re.M):
                kind = m.group(1)
                name = m.group(2)
                out_syms.append(name)
                type_syms.append(f"type:{kind}")
            for m in re.finditer(r"^\s*export\s+(?:async\s+)?(function|class)\s+([A-Za-z_][A-Za-z0-9_]*)\b", chunk_text, flags=re.M):
                kind = m.group(1)
                name = m.group(2)
                out_syms.append(name)
                type_syms.append(f"type:{kind}")
            for m in re.finditer(r"^\s*export\s*\{\s*(.*?)\s*\}\s*;?\s*$", chunk_text, flags=re.M):
                items = [it.strip() for it in m.group(1).split(",") if it.strip()]
                for it in items:
                    it = re.sub(r"\s+as\s+.+$", "", it)
                    out_syms.append(it)

            # calls: foo.bar(...)
            for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\.\s*([A-Za-z_][A-Za-z0-9_]*)\s*\(", chunk_text):
                in_syms.append(_norm_name(f"{m.group(1)}.{m.group(2)}"))
            for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", chunk_text):
                in_syms.append(m.group(1))

        elif lang == "sql":
            # crude table refs
            for m in re.finditer(r"\bFROM\s+([A-Za-z_][A-Za-z0-9_]*)\b", chunk_text, flags=re.I):
                in_syms.append(m.group(1))
            for m in re.finditer(r"\bJOIN\s+([A-Za-z_][A-Za-z0-9_]*)\b", chunk_text, flags=re.I):
                in_syms.append(m.group(1))
            # create table defines "out" symbol as table name
            for m in re.finditer(r"\bCREATE\s+TABLE\s+([A-Za-z_][A-Za-z0-9_]*)\b", chunk_text, flags=re.I):
                out_syms.append(m.group(1))
                type_syms.append("type:table")
            # stored procedures/functions
            for m in re.finditer(r"\bCREATE\s+(?:PROCEDURE|FUNCTION)\s+([A-Za-z_][A-Za-z0-9_]*)\b", chunk_text, flags=re.I):
                out_syms.append(m.group(1))
                type_syms.append("type:routine")
        else:
            # unknown
            pass

        # dedupe while preserving order
        def dedupe(xs: List[str]) -> List[str]:
            seen = set()
            out = []
            for x in xs:
                x = _norm_name(x)
                if not x:
                    continue
                if x not in seen:
                    out.append(x)
                    seen.add(x)
            return out

        return tuple(dedupe(in_syms)), tuple(dedupe(out_syms)), tuple(dedupe(type_syms))


# -----------------------------
# Graph building & connection
# -----------------------------

class GraphBuilder:
    """
    Builds:
    - symbol->chunk index for outputs
    - edges when an input symbol matches another chunk's output symbol
    """

    def build(self, chunks: List[Chunk]) -> Tuple[Dict[str, List[str]], Dict[str, List[str]], List[Edge]]:
        out_index: Dict[str, List[str]] = defaultdict(list)
        in_index: Dict[str, List[str]] = defaultdict(list)

        for c in chunks:
            for s in c.symbols_out:
                out_index[s].append(c.id)
            for s in c.symbols_in:
                in_index[s].append(c.id)

        edges: List[Edge] = []
        # For each input symbol, connect to chunks that export it.
        # Confidence is heuristic: exact symbol match yields strong confidence.
        for sym, dst_chunks in out_index.items():
            if sym in in_index:
                src_chunks = in_index[sym]
                for src in src_chunks:
                    for dst in dst_chunks:
                        if src == dst:
                            continue
                        edges.append(Edge(src=src, dst=dst, kind="connects_to", confidence=0.92))

        # additional heuristic: module import strings matching SQL table names etc.
        # (keep it simple and optional)
        for c in chunks:
            if c.lang in ("typescript", "javascript"):
                # connect db client usage to SQL table definitions by keyword overlap
                for sym in c.symbols_in:
                    # if SQL created table named sym exists as output, connect.
                    if sym in out_index:
                        for dst in out_index[sym]:
                            if dst != c.id:
                                edges.append(Edge(src=c.id, dst=dst, kind="db_symbol_link", confidence=0.70))

        # dedupe edges
        uniq = {}
        for e in edges:
            key = (e.src, e.dst, e.kind)
            if key not in uniq or uniq[key].confidence < e.confidence:
                uniq[key] = e
        return dict(out_index), dict(in_index), list(uniq.values())


class Connector:
    """
    Creates an assembly plan:
    - order chunks topologically when possible
    - otherwise fall back to a stable heuristic order:
      python defs first, then imports usage, then sql last, etc.
    """

    def plan(self, chunks: List[Chunk], edges: List[Edge]) -> AssemblyPlan:
        chunk_ids = [c.id for c in chunks]
        lang_of = {c.id: c.lang for c in chunks}

        # Build adjacency for ordering
        adj = defaultdict(set)
        indeg = defaultdict(int)
        for e in edges:
            adj[e.src].add(e.dst)
        # compute indeg
        for src, dsts in adj.items():
            for dst in dsts:
                indeg[dst] += 1
                indeg.setdefault(src, indeg.get(src, 0))

        # Kahn's algorithm with tie-breaking
        def tie_score(cid: str) -> int:
            # Prefer producer definitions earlier (exports/out symbols) by language:
            # SQL usually defines schema first, then code integrates.
            l = lang_of.get(cid, "")
            if l == "sql":
                return 0
            if l == "python":
                return 1
            if l in ("typescript", "javascript"):
                return 2
            return 3

        queue = [cid for cid in chunk_ids if indeg[cid] == 0]
        queue.sort(key=tie_score)

        ordered: List[str] = []
        while queue:
            cid = queue.pop(0)
            ordered.append(cid)
            for dst in adj[cid]:
                indeg[dst] -= 1
                if indeg[dst] == 0:
                    queue.append(dst)
                    queue.sort(key=tie_score)

        # If cycle or disconnected, append any missing
        if len(ordered) != len(chunk_ids):
            missing = [cid for cid in chunk_ids if cid not in ordered]
            missing.sort(key=tie_score)
            ordered.extend(missing)

        notes = [
            "Ordered via cross-language symbol edges (heuristic graph).",
            f"Detected {len(edges)} inter-chunk connection edges."
        ]
        return AssemblyPlan(ordered_chunks=ordered, edges=edges, notes=notes)


# -----------------------------
# Orchestrator: Chunk + Connect + Plan
# -----------------------------

class MultiLangChunkRouter:
    def __init__(self, max_chars: int = 1200):
        self.detector = LanguageDetector()
        self.chunker = Chunker(max_chars=max_chars)
        self.extractor = SymbolExtractor()
        self.graph = GraphBuilder()
        self.connector = Connector()

    def analyze(self, code: str) -> AssemblyPlan:
        blocks = self.detector.detect(code)

        all_chunks: List[Chunk] = []
        idx = 0
        for (lang, body) in blocks:
            chunks = self.chunker.chunk(body, lang)
            for seg_text, (s, e) in chunks:
                idx += 1
                cid = f"chunk_{idx}"
                in_syms, out_syms, type_syms = self.extractor.extract(seg_text, lang)
                all_chunks.append(Chunk(
                    id=cid,
                    lang=lang,
                    span=(s, e),
                    text=seg_text,
                    symbols_in=in_syms,
                    symbols_out=out_syms,
                    symbols_type=type_syms
                ))

        _, _, edges = self.graph.build(all_chunks)
        return self.connector.plan(all_chunks, edges)


# -----------------------------
# Demo / CLI-ish usage
# -----------------------------

def _demo():
    mixed = r"""
```sql
CREATE TABLE users(id INT, name TEXT);
CREATE TABLE messages(id INT, user_id INT, body TEXT);
```

```python
from db import get_users

def format_user(u):
    return {"id": u["id"], "name": u["name"]}

def load_users():
    users = get_users()
    return [format_user(u) for u in users]
```

```typescript
import { load_users } from "./users";

export async function getUsersDTO() {
  const rows = await load_users();
  return rows.map((u: any) => ({ userId: u.id, fullName: u.name }));
}
```
"""

    router = MultiLangChunkRouter(max_chars=900)
    plan = router.analyze(mixed)

    print(json.dumps(asdict(plan), indent=2))


if __name__ == "__main__":
    _demo()
