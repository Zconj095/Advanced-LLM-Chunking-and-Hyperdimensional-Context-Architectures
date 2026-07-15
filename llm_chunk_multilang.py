# llm_chunk_multilang.py
# Concept: An LLM that chunks and aligns multiple programming languages within one "program space".
# Design goals (game/AI flavored, quantum-ish but practical):
#  - Split input into language-aware chunks
#  - Maintain a shared hyper-vector of "meaning state" across languages
#  - Emit per-language patches that can be reassembled deterministically

from __future__ import annotations

import re
import json
import math
import hashlib
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional


# -----------------------------
# Utilities
# -----------------------------

def stable_hash(text: str, nbytes: int = 16) -> str:
    h = hashlib.sha256(text.encode("utf-8")).digest()[:nbytes]
    return h.hex()


def tokenize_simple(s: str) -> List[str]:
    # Minimal tokenization for demonstration (not a real tokenizer).
    return re.findall(r"[A-Za-z_][A-Za-z0-9_]*|\d+|[^\sA-Za-z0-9_]", s, flags=re.UNICODE)


def cosine_sim(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for y in b)) or 1.0
    return dot / (na * nb)


def embed_stub(tokens: List[str], dim: int = 64, seed: str = "seed") -> List[float]:
    """
    Lightweight "embedding" that is deterministic without external ML deps.
    Not a true semantic embedding—meant as a chunk-routing/state toy model.
    """
    v = [0.0] * dim
    for i, tok in enumerate(tokens[:2000]):
        h = stable_hash(f"{seed}:{tok}:{i}", nbytes=8)
        # map hex -> indices/weights
        idx = int(h[:4], 16) % dim
        w = (int(h[4:8], 16) % 1000) / 1000.0 - 0.5
        v[idx] += w
    # normalize
    norm = math.sqrt(sum(x*x for x in v)) or 1.0
    return [x / norm for x in v]


# -----------------------------
# Language detection
# -----------------------------

LANG_HINTS = {
    "python": [r"\bdef\b", r"\bimport\b", r"^\s*class\s+\w+", r"#\s*", r"print\("],
    "javascript": [r"\bfunction\b", r"\bconst\b", r"\blet\b", r"=>", r"console\.log"],
    "typescript": [r"^\s*type\s+\w+", r"^\s*interface\s+\w+", r":\s*\w+(\s*[\[\]<])?", r"export\s+type"],
    "c": [r"\b#include\b", r"\bint\s+\w+", r"\bprintf\s*\(", r";"],
    "cpp": [r"\btemplate\s*<", r"\bstd::", r"::", r"\bclass\s+\w+"],
    "java": [r"\bpublic\s+class\b", r"\bSystem\.out\.println\b", r";", r"\bimplements\b"],
    "sql": [r"\bSELECT\b", r"\bFROM\b", r"\bWHERE\b", r"\bJOIN\b", r"\bINSERT\b"],
    "bash": [r"^#!.*(bash|sh)", r"\becho\b", r"\bcd\b", r"\bgrep\b", r"\bchmod\b"],
}

# For splitting: detect fenced blocks like ```python ... ```
FENCE_RE = re.compile(
    r"```(?P<lang>[a-zA-Z0-9_+-]*)\n(?P<body>.*?)```",
    flags=re.DOTALL
)


def detect_languages_from_fences(text: str) -> List[Tuple[str, str]]:
    """
    Returns list of (lang, body). If no fences are present, returns best-effort single chunk.
    """
    matches = list(FENCE_RE.finditer(text))
    if matches:
        out = []
        for m in matches:
            lang = (m.group("lang") or "").strip().lower()
            body = m.group("body")
            if not lang:
                lang = "unknown"
            out.append((lang, body))
        return out

    # No fences: heuristically classify the whole text
    t = text.strip()
    if not t:
        return [("unknown", text)]

    scored = []
    for lang, patterns in LANG_HINTS.items():
        score = 0
        for p in patterns:
            if re.search(p, t, flags=re.MULTILINE):
                score += 1
        if score > 0:
            scored.append((score, lang))
    if not scored:
        return [("unknown", text)]
    scored.sort(reverse=True)
    return [(scored[0][1], text)]


def normalize_lang(lang: str) -> str:
    lang = lang.lower()
    if lang in ("py", "python3"):
        return "python"
    if lang in ("ts", "typescript"):
        return "typescript"
    if lang in ("js", "javascript"):
        return "javascript"
    if lang in ("c++", "cpp"):
        return "cpp"
    return lang or "unknown"


# -----------------------------
# Chunk model
# -----------------------------

@dataclass
class Chunk:
    lang: str
    idx: int
    start_line: int
    end_line: int
    text: str
    meaning_state: Dict[str, object]
    patch_target: str  # e.g., "module:foo", "function:bar", "db:query_1"


@dataclass
class ChunkPlan:
    global_state_id: str
    chunks: List[Chunk]
    reassembly_manifest: Dict[str, object]


# -----------------------------
# "Quantum-ish" state & alignment
# -----------------------------

def make_global_state_id(all_text: str) -> str:
    return stable_hash(all_text, nbytes=16)


def meaning_state_for_chunk(chunk_text: str, chunk_lang: str, global_seed: str) -> Dict[str, object]:
    """
    Shared meaning state across languages:
      - embed_stub: pseudo-hypervector
      - signals: language-specific token signatures
    """
    toks = tokenize_simple(chunk_text)
    vec = embed_stub(toks, dim=64, seed=global_seed + ":" + chunk_lang)

    # simple signatures
    signatures = {
        "tok_count": len(toks),
        "top_tokens": sorted(
            {t: toks.count(t) for t in set(toks)}.items(),
            key=lambda kv: kv[1],
            reverse=True
        )[:8],
    }
    return {
        "embedding": vec,            # toy state
        "sig": signatures,
    }


# -----------------------------
# Chunking rules
# -----------------------------

def split_lines(body: str) -> List[str]:
    # Preserve lines for deterministic reassembly
    return body.splitlines(keepends=True)


def chunk_by_headings(body: str, lang: str, max_lines: int = 80, overlap_lines: int = 6) -> List[str]:
    """
    Language-aware-ish chunking:
      - python/js/ts: chunk around def/class/function boundaries
      - sql: chunk around statements
      - others: chunk by blank blocks / max_lines
    """
    lines = split_lines(body)
    total = len(lines)
    if total == 0:
        return [""]

    def is_boundary(line: str) -> bool:
        if lang == "python":
            return bool(re.match(r"^\s*(def|class)\s+\w+", line))
        if lang in ("javascript", "typescript"):
            return bool(re.match(r"^\s*(function|class)\s+\w+", line)) or "=>" in line
        if lang in ("c", "cpp", "java"):
            return bool(re.match(r"^\s*(public\s+)?(class|struct|template)\s+\w+", line)) or bool(re.match(r"^\s*\w[\w\s\*]*\s+\w+\s*\([^;]*\)\s*{", line))
        if lang == "sql":
            return bool(re.search(r";\s*$", line)) or bool(re.match(r"^\s*(SELECT|INSERT|UPDATE|DELETE|WITH|CREATE)\b", line, flags=re.I))
        if lang == "bash":
            return bool(re.match(r"^\s*(function\s+\w+|\w+\(\)|\w+=)", line))
        return bool(line.strip() == "")

    # If very large: we still chunk, but we try to honor boundaries.
    chunks = []
    i = 0
    while i < total:
        # try to find nearest boundary in window
        window_end = min(total, i + max_lines)
        boundary_idx = None
        for j in range(i, window_end):
            if j != i and is_boundary(lines[j]):
                boundary_idx = j
                break
        end = boundary_idx if boundary_idx is not None else window_end
        chunk_text = "".join(lines[i:end])

        chunks.append(chunk_text)

        # overlap
        if overlap_lines > 0:
            i = max(0, end - overlap_lines)
        else:
            i = end

        # avoid infinite loop
        if end == total:
            break
    # merge tiny chunks
    merged = []
    for c in chunks:
        if not c.strip():
            continue
        if merged and (len(merged[-1].splitlines()) < 5) and (len(c.splitlines()) < 5):
            merged[-1] += c
        else:
            merged.append(c)
    return merged


# -----------------------------
# Patch target mapping
# -----------------------------

def infer_patch_target(chunk_text: str, lang: str) -> str:
    """
    Identify what the chunk is likely modifying/representing.
    In real systems this might use ASTs; here we do regex inference.
    """
    if lang == "python":
        m = re.search(r"^\s*(def|class)\s+(\w+)", chunk_text, flags=re.MULTILINE)
        if m:
            return f"py:{m.group(1)}:{m.group(2)}"
    if lang in ("javascript", "typescript"):
        m = re.search(r"^\s*(function|class)\s+(\w+)", chunk_text, flags=re.MULTILINE)
        if m:
            return f"js:{m.group(1)}:{m.group(2)}"
        m = re.search(r"^\s*(export\s+)?type\s+(\w+)", chunk_text, flags=re.MULTILINE)
        if m:
            return f"ts:type:{m.group(2)}"
        m = re.search(r"^\s*interface\s+(\w+)", chunk_text, flags=re.MULTILINE)
        if m:
            return f"ts:interface:{m.group(1)}"
    if lang == "sql":
        m = re.search(r"^\s*(SELECT|INSERT|UPDATE|DELETE|WITH)\b", chunk_text, flags=re.IGNORECASE | re.MULTILINE)
        if m:
            return f"sql:{m.group(1).upper()}"
    if lang in ("c", "cpp"):
        m = re.search(r"^\s*(class|struct)\s+(\w+)", chunk_text, flags=re.MULTILINE)
        if m:
            return f"{lang}:{m.group(1)}:{m.group(2)}"
    if lang == "java":
        m = re.search(r"^\s*(public\s+)?class\s+(\w+)", chunk_text, flags=re.MULTILINE)
        if m:
            return f"java:class:{m.group(2)}"

    # fallback: hash-based target
    return f"{lang}:patch:{stable_hash(chunk_text, nbytes=8)}"


# -----------------------------
# Reassembly manifest
# -----------------------------

def build_reassembly_manifest(chunks: List[Chunk]) -> Dict[str, object]:
    """
    Manifest for deterministic reconstruction:
      - order by global idx
      - per-language grouping
      - line ranges for each chunk
    """
    langs: Dict[str, List[int]] = {}
    for c in chunks:
        langs.setdefault(c.lang, []).append(c.idx)

    return {
        "version": "1.0",
        "chunk_order": [c.idx for c in chunks],
        "by_language": langs,
        "ranges": {str(c.idx): {"start_line": c.start_line, "end_line": c.end_line} for c in chunks},
    }


# -----------------------------
# Main planner
# -----------------------------

def plan_chunking_multilang(
    input_text: str,
    *,
    max_lines_per_chunk: int = 80,
    overlap_lines: int = 6
) -> ChunkPlan:
    blocks = detect_languages_from_fences(input_text)
    normalized_blocks = [(normalize_lang(l), b) for l, b in blocks]

    global_state_id = make_global_state_id(input_text)
    global_seed = "global:" + global_state_id

    all_text_for_manifest = []
    chunks: List[Chunk] = []

    # For deterministic line ranges, we track line offsets per block.
    # (In a real system we'd map back to original document positions across blocks.)
    global_idx = 0
    for lang, body in normalized_blocks:
        parts = chunk_by_headings(body, lang, max_lines=max_lines_per_chunk, overlap_lines=overlap_lines)
        base_lines = split_lines(body)
        # We'll estimate line ranges by cumulative sizes of chunk strings.
        # Approximate: compute line count per chunk based on its own text.
        cursor = 0
        for p in parts:
            plines = p.splitlines(keepends=True)
            start_line = cursor
            end_line = cursor + len(plines)
            cursor = end_line

            meaning = meaning_state_for_chunk(p, lang, global_seed)
            target = infer_patch_target(p, lang)

            chunks.append(
                Chunk(
                    lang=lang,
                    idx=global_idx,
                    start_line=start_line,
                    end_line=end_line,
                    text=p,
                    meaning_state=meaning,
                    patch_target=target,
                )
            )
            all_text_for_manifest.append(p)
            global_idx += 1

    manifest = build_reassembly_manifest(chunks)
    return ChunkPlan(
        global_state_id=global_state_id,
        chunks=chunks,
        reassembly_manifest=manifest,
    )


# -----------------------------
# Demo / CLI-like usage
# -----------------------------

if __name__ == "__main__":
    example = r"""
```python
import math

def kepler(M, e, iters=20):
    # Solve E - e sin E = M
    E = M
    for _ in range(iters):
        E = E - (E - e*math.sin(E) - M) / (1 - e*math.cos(E))
    return E
```

```sql
WITH filtered AS (
  SELECT id, value
  FROM telemetry
  WHERE value > 0
)
SELECT id, value
FROM filtered;
```

```typescript
export type Vec3 = [number, number, number];

export function add(a: Vec3, b: Vec3): Vec3 {
  return [a[0]+b[0], a[1]+b[1], a[2]+b[2]];
}
```
""".strip()

    plan = plan_chunking_multilang(example, max_lines_per_chunk=60, overlap_lines=5)

    # Print a compact JSON description
    out = {
        "global_state_id": plan.global_state_id,
        "num_chunks": len(plan.chunks),
        "manifest": plan.reassembly_manifest,
        "chunks_preview": [
            {
                "idx": c.idx,
                "lang": c.lang,
                "range": [c.start_line, c.end_line],
                "target": c.patch_target,
                "text_preview": c.text[:120].replace("\n", "\\n"),
                "sig_tok_count": c.meaning_state["sig"]["tok_count"],
            }
            for c in plan.chunks
        ],
    }
    print(json.dumps(out, indent=2))
