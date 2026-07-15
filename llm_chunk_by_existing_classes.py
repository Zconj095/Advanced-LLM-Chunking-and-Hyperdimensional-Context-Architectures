"""
llm_chunk_by_existing_classes.py

Concept:
- An LLM takes a monolithic script and chunks it along semantic boundaries
  corresponding to the *existing* classes in the given codebase.
- In practice we:
  1) Read a script (string or file)
  2) Extract/collect "existing classes" from a provided reference source
  3) Chunk the script by mapping contiguous spans to the most relevant class
  4) Output chunks labeled with the class they align to

This is written as a practical skeleton. Replace the scoring model with your
LLM call of choice (OpenAI/Anthropic/local) as needed.

No magic: this uses embedding-like similarity hooks (you decide how to implement).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Sequence, Tuple


# -----------------------------
# Data models
# -----------------------------

@dataclass(frozen=True)
class ClassDef:
    name: str
    file: str
    # Optional: textual signature / docstring snippet you can embed
    signature: str


@dataclass(frozen=True)
class Chunk:
    class_name: str
    start: int  # char index in original script
    end: int    # char index in original script
    text: str


# -----------------------------
# "Existing class" extraction
# -----------------------------

_CLASS_DEF_RE = re.compile(
    r"""^\s*(?:class)\s+([A-Za-z_]\w*)\s*(?:\(([^)]*)\))?\s*:\s*(#.*)?$""",
    re.MULTILINE,
)


def extract_python_classes(source: str, file_hint: str = "<memory>") -> List[ClassDef]:
    """
    Minimal parser:
    - Extracts top-level `class Name(...):` declarations.
    - Signature includes class name + bases (if present).
    - You can expand this to parse docstrings and method lists if you want.
    """
    classes: List[ClassDef] = []

    # Find class declaration lines
    for m in _CLASS_DEF_RE.finditer(source):
        name = m.group(1)
        bases = (m.group(2) or "").strip()
        signature = f"class {name}({bases})" if bases else f"class {name}"
        classes.append(ClassDef(name=name, file=file_hint, signature=signature))

    return classes


def extract_classes_from_paths(paths: Sequence[str | Path]) -> List[ClassDef]:
    out: List[ClassDef] = []
    for p in paths:
        p = Path(p)
        src = p.read_text(encoding="utf-8", errors="ignore")
        out.extend(extract_python_classes(src, file_hint=str(p)))
    return out


# -----------------------------
# Chunking strategy
# -----------------------------

def default_span_tokenizer(script: str, window: int = 900, overlap: int = 120) -> List[Tuple[int, int, str]]:
    """
    Splits script into overlapping character windows.
    We'll score each window against classes and later merge adjacent windows of the same winning class.

    You can replace with sentence-based segmentation for better quality.
    """
    if window <= overlap:
        raise ValueError("window must be > overlap")

    spans: List[Tuple[int, int, str]] = []
    n = len(script)
    step = window - overlap
    start = 0
    while start < n:
        end = min(n, start + window)
        spans.append((start, end, script[start:end]))
        if end >= n:
            break
        start += step
    return spans


def chunk_by_class(
    script: str,
    classes: Sequence[ClassDef],
    score_span: Callable[[str, Sequence[ClassDef]], str],
    *,
    tokenizer: Callable[[str], List[Tuple[int, int, str]]] = default_span_tokenizer,
    merge_same_class: bool = True,
) -> List[Chunk]:
    """
    score_span(span_text, classes) -> chosen class name for that span

    Then we merge neighboring spans with the same class label into larger chunks.
    """
    if not classes:
        raise ValueError("No classes provided")

    spans = tokenizer(script)
    labeled: List[Tuple[int, int, str, str]] = []  # (start, end, class_name, text)
    for s, e, t in spans:
        chosen = score_span(t, classes)
        labeled.append((s, e, chosen, t))

    # Merge contiguous spans with same class (with overlap)
    merged: List[Chunk] = []
    for s, e, cls, t in labeled:
        if not merged:
            merged.append(Chunk(class_name=cls, start=s, end=e, text=script[s:e]))
            continue

        last = merged[-1]
        if merge_same_class and cls == last.class_name and s <= last.end:
            # Extend last chunk end and text region
            new_end = max(last.end, e)
            merged[-1] = Chunk(
                class_name=last.class_name,
                start=last.start,
                end=new_end,
                text=script[last.start:new_end],
            )
        else:
            merged.append(Chunk(class_name=cls, start=s, end=e, text=script[s:e]))

    return merged


# -----------------------------
# Scoring hooks (LLM/embedding)
# -----------------------------

def keyword_signature_score_span(span_text: str, classes: Sequence[ClassDef]) -> str:
    """
    Simple baseline scoring without an LLM:
    - Computes a naive overlap between class signatures/name and the span.
    Replace this with embeddings or LLM ranking in production.

    This exists so the file runs as-is.
    """
    span_lower = span_text.lower()
    best_cls = classes[0].name
    best_score = float("-inf")

    for c in classes:
        name = c.name.lower()
        sig = c.signature.lower()

        # crude heuristics
        score = 0.0
        if name in span_lower:
            score += 5.0
        # token overlaps with signature
        sig_tokens = [tok for tok in re.split(r"[^a-z0-9_]+", sig) if tok]
        for tok in sig_tokens:
            if tok in span_lower:
                score += 1.0

        # small boost for class name substring anywhere
        score += span_lower.count(name) * 2.0

        if score > best_score:
            best_score = score
            best_cls = c.name

    return best_cls


# -----------------------------
# Example CLI / usage
# -----------------------------

def main():
    """
    Example usage:
      python llm_chunk_by_existing_classes.py script.txt ./src

    Behavior:
      - Extract class declarations from .py files in ./src
      - Chunk script by assigning each window to the best matching class
      - Print chunk boundaries
    """
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("script", type=str, help="Path to the script/text to chunk")
    ap.add_argument("class_paths", nargs="+", type=str, help="Paths to search for classes (.py files or dirs)")
    ap.add_argument("--window", type=int, default=900, help="Window size for span tokenization (chars)")
    ap.add_argument("--overlap", type=int, default=120, help="Overlap between spans (chars)")
    args = ap.parse_args()

    script_path = Path(args.script)
    script_text = script_path.read_text(encoding="utf-8", errors="ignore")

    # Collect class files
    class_files: List[Path] = []
    for cp in args.class_paths:
        p = Path(cp)
        if p.is_dir():
            class_files.extend(sorted(p.rglob("*.py")))
        elif p.is_file():
            class_files.append(p)
        else:
            raise FileNotFoundError(cp)

    classes = extract_classes_from_paths(class_files)
    if not classes:
        raise RuntimeError("No classes found in provided paths")

    # Tokenizer with provided window/overlap
    def tok(s: str) -> List[Tuple[int, int, str]]:
        return default_span_tokenizer(s, window=args.window, overlap=args.overlap)

    chunks = chunk_by_class(
        script_text,
        classes=classes,
        score_span=keyword_signature_score_span,  # replace with LLM ranking if desired
        tokenizer=tok,
        merge_same_class=True,
    )

    # Print results
    print(f"Found {len(classes)} classes.")
    print(f"Generated {len(chunks)} chunks:\n")
    for i, ch in enumerate(chunks, 1):
        preview = ch.text.strip().replace("\n", " ")
        preview = preview[:200] + ("..." if len(preview) > 200 else "")
        print(f"[{i:02d}] class={ch.class_name} chars=({ch.start},{ch.end}) preview={preview}")


if __name__ == "__main__":
    main()
