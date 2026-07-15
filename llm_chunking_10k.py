"""
llm_chunking_10k.py

Concept: an LLM "chunks" over a 10k-line codebase *conceptually* into a single
giant chunk representation (i.e., one chunk for the whole file), while still
retaining the ability to:
  1) segment internally for retrieval/attention simulation,
  2) compile a context manifold representation,
  3) "transpile/assemble" the final response from subspaces.

This file is a *game/design-style* artifact: it implements an architecture
that uses ONE external chunk id, but internally maps that chunk into
sub-block embeddings and reconstructs an output plan.

No external services required.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Iterable
import hashlib
import math
import textwrap


# -----------------------------
# Utility: deterministic hashing
# -----------------------------
def stable_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# -----------------------------
# "Quantum-ish" toy primitives
# (Not real quantum; just the structure)
# -----------------------------
def l2_norm(v: Iterable[float]) -> float:
    return math.sqrt(sum(x * x for x in v))


def normalize(v: List[float]) -> List[float]:
    n = l2_norm(v)
    if n == 0:
        return v
    return [x / n for x in v]


def cosine_sim(a: List[float], b: List[float]) -> float:
    aa = normalize(a)
    bb = normalize(b)
    return sum(x * y for x, y in zip(aa, bb))


def embed_stub(text: str, dim: int = 64) -> List[float]:
    """
    Lightweight deterministic embedding:
    - Seeds pseudo-random values from sha256(text)
    - Produces a fixed-dimension vector for cosine-style scoring
    """
    h = hashlib.sha256(text.encode("utf-8")).digest()
    # expand digest bytes into floats deterministically
    out = []
    for i in range(dim):
        b = h[i % len(h)]
        # map byte [0..255] -> [-1..1]
        out.append((b / 127.5) - 1.0)
    return out


# -----------------------------
# Data structures
# -----------------------------
@dataclass
class Block:
    block_id: int
    start_line: int
    end_line: int
    text: str
    embedding: List[float]


@dataclass
class Chunk:
    """
    Externally: a single chunk (one chunk id) that covers the whole code.
    Internally: it has sub-blocks to keep structure.
    """
    chunk_id: str
    total_lines: int
    blocks: List[Block]
    manifold_vector: List[float]  # aggregated representation
    index: Dict[int, Tuple[int, int]]  # block_id -> (start_line, end_line)


# -----------------------------
# Core: chunking "over 10k lines" as one chunk
# -----------------------------
def chunk_code_as_one_giant_chunk(
    code: str,
    *,
    max_lines_target: int = 10_000,
    internal_block_size: int = 250,
    overlap: int = 25,
    embed_dim: int = 64,
) -> Chunk:
    """
    Creates ONE external chunk that covers up to ~max_lines_target lines.
    Internally splits into overlapping blocks for "attention simulation".
    """
    lines = code.splitlines()
    total = len(lines)

    # Optionally clamp to ~10k lines for the concept.
    if total > max_lines_target:
        lines = lines[:max_lines_target]
        total = max_lines_target

    # Build internal blocks
    blocks: List[Block] = []
    idx: Dict[int, Tuple[int, int]] = {}

    block_starts = list(range(0, total, internal_block_size - overlap))
    for b_idx, start in enumerate(block_starts):
        end = min(total, start + internal_block_size)
        block_lines = lines[start:end]
        block_text = "\n".join(block_lines)

        emb = embed_stub(block_text, dim=embed_dim)
        blocks.append(
            Block(
                block_id=b_idx,
                start_line=start,
                end_line=end,
                text=block_text,
                embedding=emb,
            )
        )
        idx[b_idx] = (start, end)

        if end >= total:
            break

    # Aggregate into a "manifold vector"
    # Use mean of embeddings weighted by a simple position-based kernel.
    # (This stands in for hyperdimensional manifold fusion.)
    # Weight: earlier blocks slightly higher by default (you can flip this).
    weights = []
    for blk in blocks:
        # position in [0..1]
        t = (blk.start_line + blk.end_line) / (2 * max(1, total))
        w = 1.0 - 0.25 * t  # gentle preference toward earlier blocks
        weights.append(w)

    manifold_dim = embed_dim
    agg = [0.0] * manifold_dim
    wsum = sum(weights) if weights else 1.0
    for blk, w in zip(blocks, weights):
        for i in range(manifold_dim):
            agg[i] += (w / wsum) * blk.embedding[i]

    chunk_id = f"ONE_CHUNK__{stable_hash(code)[:12]}__upTo{total}"

    return Chunk(
        chunk_id=chunk_id,
        total_lines=total,
        blocks=blocks,
        manifold_vector=normalize(agg),
        index=idx,
    )


# -----------------------------
# Assembly: "transpile/assemble" response from relevant internal blocks
# -----------------------------
def retrieve_relevant_blocks(
    chunk: Chunk,
    query: str,
    *,
    top_k: int = 6,
) -> List[Block]:
    q_emb = embed_stub(query, dim=len(chunk.manifold_vector))
    scored = []
    for blk in chunk.blocks:
        s = cosine_sim(q_emb, blk.embedding)
        scored.append((s, blk))
    scored.sort(key=lambda x: x[0], reverse=True)
    return [b for _, b in scored[: min(top_k, len(scored))]]


def assemble_answer_plan(
    query: str,
    relevant_blocks: List[Block],
) -> str:
    """
    Produces an "LLM plan" based on extracted relevant block spans.
    This simulates how an LLM would use one giant chunk but focus internally.
    """
    spans = []
    for b in relevant_blocks:
        spans.append(f"[lines {b.start_line+1}-{b.end_line}] block={b.block_id}")
    spans_text = ", ".join(spans) if spans else "[]"

    # Minimal but structured output format.
    return textwrap.dedent(
        f"""\
        === Giant-Chunk Assembly Plan ===
        Query: {query}

        Using externally: chunk spans as ONE chunk = internal focus via top blocks.
        Relevant internal spans: {spans_text}

        Steps:
          1) Read focused blocks.
          2) Extract entities & constraints from those spans.
          3) Synthesize patch/action plan.
          4) Emit final response anchored to those line ranges.

        (This is a simulation scaffold; plug into a real LLM to generate actual text.)
        """
    )


# -----------------------------
# Demo runner
# -----------------------------
def demo():
    # Create a synthetic "10k lines of code" input conceptually.
    # Replace this with your actual file content for real usage.
    N = 10_500
    code_lines = []
    for i in range(N):
        if i % 997 == 0:
            code_lines.append(f"def important_{i}():\n    return {i}\n")
        else:
            code_lines.append(f"# line {i}\nprint({i} % 7)\n")
    code = "".join(code_lines)

    chunk = chunk_code_as_one_giant_chunk(
        code,
        max_lines_target=10_000,
        internal_block_size=250,
        overlap=25,
        embed_dim=64,
    )

    query = "Where is the function that returns the line index from the code?"
    relevant = retrieve_relevant_blocks(chunk, query, top_k=6)
    plan = assemble_answer_plan(query, relevant)

    print(plan)
    print(f"External chunk id: {chunk.chunk_id}")
    print(f"Total lines in chunk: {chunk.total_lines}")
    print(f"Internal blocks: {len(chunk.blocks)}")
    print("Manifold vector (first 8 dims):", chunk.manifold_vector[:8])


if __name__ == "__main__":
    demo()
