"""
llm_chunking_primary_classes.py

Concept:
- Chunk an LLM response (or any text) into segments.
- Only allow chunks that correspond to *primary classes* (top-level categories).
- Never create chunks that correspond to nested classes inside primary classes.
- Useful when you want to preserve a strict hierarchy constraint:
  primary ⟂ secondary (no secondary splitting).

This file:
- Defines a PrimaryClass enum (the only class level we recognize).
- Provides heuristics to classify text into one of those primary classes.
- Implements chunking that guarantees: each chunk is aligned to exactly one primary class,
  and we never further subdivide a primary chunk by detecting secondary/nested classes.
- Includes a simple pipeline and example usage.

Note:
- “Classes” here are semantic categories, not Python classes.
- The restriction means: chunk boundaries are determined only by primary categories,
  and we do not introduce nested/secondary category segmentation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Iterable, List, Tuple, Dict
import re


# -----------------------------
# Primary-only classification
# -----------------------------

class PrimaryClass(Enum):
    """Only these classes may appear in chunking outputs."""
    SUMMARY = "SUMMARY"
    INSTRUCTIONS = "INSTRUCTIONS"
    DEFINITIONS = "DEFINITIONS"
    EXAMPLES = "EXAMPLES"
    PROCEDURE = "PROCEDURE"
    OTHER = "OTHER"


PRIMARY_CLASSES: Tuple[PrimaryClass, ...] = tuple(PrimaryClass)


@dataclass(frozen=True)
class Chunk:
    primary_class: PrimaryClass
    text: str
    start: int  # character index in original text
    end: int    # character index in original text


# -----------------------------
# Heuristics for primary class
# -----------------------------

_PRIMARY_PATTERNS: Dict[PrimaryClass, Tuple[str, ...]] = {
    PrimaryClass.SUMMARY: (
        r"\bsummary\b",
        r"\boverview\b",
        r"\bin brief\b",
        r"\bkey points?\b",
        r"^\s*(?:tl;dr|tldr)\b",
    ),
    PrimaryClass.INSTRUCTIONS: (
        r"\b(do|don't|must|should|required)\b",
        r"\bsteps?\b",
        r"\bhow to\b",
        r"\binstructions?\b",
    ),
    PrimaryClass.DEFINITIONS: (
        r"\bdefine\b",
        r"\bdefinition\b",
        r"\bmeans\b",
        r"=\s*",
        r"\brefers to\b",
    ),
    PrimaryClass.EXAMPLES: (
        r"\bexample(s)?\b",
        r"^\s*example\b",
        r"^\s*[-*]\s+for example",
    ),
    PrimaryClass.PROCEDURE: (
        r"\bprocedure\b",
        r"\balgorithm\b",
        r"\bpipeline\b",
        r"\bmethod\b",
        r"\bprocess\b",
        r"\bworkflow\b",
    ),
    PrimaryClass.OTHER: (),
}


def _normalize(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip())


def classify_primary(fragment: str) -> PrimaryClass:
    """
    Classify a fragment into exactly one of the primary classes.
    No nested/secondary class outputs.
    """
    text = fragment.strip()
    lowered = text.lower()

    # Quick cues: if a label-like header exists, trust it strongly.
    header = re.match(r"^\s*([A-Za-z][A-Za-z0-9 _-]{0,30}):\s*", text)
    if header:
        label = header.group(1).strip().lower()
        if "summary" in label or "overview" in label or label in ("tl;dr", "tldr"):
            return PrimaryClass.SUMMARY
        if "instruction" in label or "do" in label or "guide" in label:
            return PrimaryClass.INSTRUCTIONS
        if "define" in label or "definition" in label or "terminology" in label:
            return PrimaryClass.DEFINITIONS
        if "example" in label or "samples" in label:
            return PrimaryClass.EXAMPLES
        if "procedure" in label or "algorithm" in label or "method" in label or "workflow" in label:
            return PrimaryClass.PROCEDURE

    # Pattern scoring (primary-only).
    scores: Dict[PrimaryClass, int] = {pc: 0 for pc in PRIMARY_CLASSES}
    for pc, patterns in _PRIMARY_PATTERNS.items():
        if pc is PrimaryClass.OTHER:
            continue
        for pat in patterns:
            if re.search(pat, lowered, flags=re.IGNORECASE | re.MULTILINE):
                scores[pc] += 1

    best_pc = max(scores, key=lambda k: scores[k])
    if scores[best_pc] <= 0:
        return PrimaryClass.OTHER
    return best_pc


# -----------------------------
# Chunking with primary-only constraint
# -----------------------------

def _split_into_candidate_blocks(text: str) -> List[Tuple[int, int, str]]:
    """
    We create candidate blocks by line breaks / paragraph breaks.
    Then we label each block with a primary class.
    Importantly: we do NOT attempt to detect secondary/nested classes within blocks.
    """
    # Paragraph split (keeps indices via reconstruction approach).
    blocks: List[Tuple[int, int, str]] = []
    start = 0
    # Use double newline boundaries first.
    # If not present, fall back to single newline blocks.
    if "\n\n" in text:
        parts = re.split(r"(\n\s*\n)", text)
        # parts alternates: segment, delimiter, segment, delimiter...
        idx = 0
        for part in parts:
            if not part:
                continue
            part_len = len(part)
            if part.strip() == "":
                # delimiter chunk, advance idx; keep grouping by attaching to previous block
                idx += part_len
                start = idx
            else:
                # segment block
                s = idx
                e = idx + part_len
                blocks.append((s, e, part))
                idx += part_len
        # The above can produce odd boundaries; so do a simpler approach:
        # We'll instead implement robust line/paragraph block builder:
        # But keep this method minimal—use another reliable splitter below.
        pass

    # Robust approach: split paragraphs by blank lines.
    blocks.clear()
    paragraph_re = re.compile(r"\n\s*\n", flags=re.MULTILINE)
    pos = 0
    for m in paragraph_re.finditer(text):
        s = pos
        e = m.start()
        block = text[s:e]
        if block.strip():
            blocks.append((s, e, block))
        pos = m.end()
    # tail
    if pos <= len(text):
        block = text[pos:]
        if block.strip():
            blocks.append((pos, len(text), block))

    # If still too few, split by single newline as fallback.
    if len(blocks) <= 1:
        blocks.clear()
        line_re = re.compile(r"\n", flags=re.MULTILINE)
        pos = 0
        for m in line_re.finditer(text):
            s = pos
            e = m.start()
            line = text[s:e]
            if line.strip():
                blocks.append((s, e, line))
            pos = m.end()
        if pos < len(text):
            tail = text[pos:]
            if tail.strip():
                blocks.append((pos, len(text), tail))
    return blocks


def chunk_by_primary_only(text: str, *, min_chars: int = 60) -> List[Chunk]:
    """
    Chunk text into primary-class segments.
    Constraint:
    - Each chunk is formed by merging consecutive candidate blocks of the same primary class.
    - We never introduce sub-chunking based on secondary/nested classification.

    Returns ordered chunks covering the text (not necessarily 1:1 exact coverage).
    """
    blocks = _split_into_candidate_blocks(text)
    if not blocks:
        return []

    # Label each candidate block with a primary class.
    labeled: List[Tuple[PrimaryClass, int, int, str]] = []
    for s, e, b in blocks:
        pc = classify_primary(b)
        labeled.append((pc, s, e, b))

    # Merge consecutive blocks with same primary class.
    chunks: List[Chunk] = []
    cur_pc: PrimaryClass | None = None
    cur_s = 0
    cur_e = 0
    cur_parts: List[str] = []

    def flush():
        nonlocal cur_pc, cur_s, cur_e, cur_parts, chunks
        if cur_pc is None:
            return
        merged = "\n\n".join(p.strip() for p in cur_parts if p.strip())
        if merged.strip():
            # Only keep if meets min size; otherwise append to previous chunk if possible.
            chunk_obj = Chunk(primary_class=cur_pc, text=merged, start=cur_s, end=cur_e)
            chunks.append(chunk_obj)
        cur_pc = None
        cur_parts = []

    for pc, s, e, b in labeled:
        # If we have an active chunk, merge only if same primary class.
        if cur_pc is None:
            cur_pc = pc
            cur_s, cur_e = s, e
            cur_parts = [b]
        elif pc == cur_pc:
            cur_e = e
            cur_parts.append(b)
        else:
            flush()
            cur_pc = pc
            cur_s, cur_e = s, e
            cur_parts = [b]

    flush()

    # Enforce min_chars by simple post-merge with previous (still primary-only).
    merged_chunks: List[Chunk] = []
    for ch in chunks:
        if not merged_chunks:
            merged_chunks.append(ch)
            continue
        prev = merged_chunks[-1]
        if len(ch.text) < min_chars and ch.primary_class == prev.primary_class:
            # Merge into previous
            merged_chunks[-1] = Chunk(
                primary_class=prev.primary_class,
                text=(prev.text.rstrip() + "\n\n" + ch.text.lstrip()).strip(),
                start=prev.start,
                end=ch.end,
            )
        elif len(ch.text) < min_chars and ch.primary_class != prev.primary_class:
            # Still do not split by secondary classes; we can attach to OTHER-ish bucket.
            # For safety, keep as its own chunk.
            merged_chunks.append(ch)
        else:
            merged_chunks.append(ch)

    return merged_chunks


# -----------------------------
# Example usage
# -----------------------------

def demo() -> None:
    text = """
Summary: This document describes primary-only chunking for LLM outputs.

Instructions: You must label text using only primary classes.
Do not create nested categories or sub-class chunks.

Definitions: A primary class is a top-level semantic category.
Examples: For example, Summary, Instructions, Definitions.

Procedure: First, split by paragraphs.
Then classify each block at the primary level.
Finally merge consecutive blocks with the same primary class.

(Other) Miscellaneous notes go here.
""".strip()

    chunks = chunk_by_primary_only(text, min_chars=40)
    for i, ch in enumerate(chunks, 1):
        print(f"\n--- Chunk {i} [{ch.primary_class.value}] {ch.start}:{ch.end} ---")
        print(ch.text)


if __name__ == "__main__":
    demo()
