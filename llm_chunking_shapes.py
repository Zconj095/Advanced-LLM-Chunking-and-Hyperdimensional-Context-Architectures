#!/usr/bin/env python3
"""
llm_chunking_shapes.py

A compact, game-design-friendly Python module that "chunks" text into different
shapes/sizes—treating each chunking strategy like a quantum-measurement pattern:
multiple partitions of the same data, each emphasizing different local structure.

No external dependencies.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Iterable, List, Dict, Tuple, Optional


@dataclass(frozen=True)
class Chunk:
    id: str
    start: int
    end: int
    text: str
    meta: Dict[str, object]


class Chunker:
    """
    Chunk data into different "shapes" and sizes.

    Strategies implemented:
      - linear (fixed window, optional overlap)
      - pyramid (coarse-to-fine: big chunks first, then smaller)
      - sliding_multiscale (multiple window sizes, each with overlap)
      - boundaries (sentence/paragraph-aware)
      - ragged_blocks (irregular block sizes, like fractal-ish partitioning)
    """

    def __init__(self, text: str):
        self.text = text
        self.n = len(text)

    # ----------------------------
    # Utilities
    # ----------------------------
    @staticmethod
    def _make_id(strategy: str, i: int, shape: str) -> str:
        return f"{strategy}:{shape}:{i}"

    @staticmethod
    def _clamp(a: int, lo: int, hi: int) -> int:
        return max(lo, min(hi, a))

    # ----------------------------
    # Strategy 1: Linear window
    # ----------------------------
    def chunk_linear(self, chunk_size: int = 512, overlap: int = 64, shape: str = "line") -> List[Chunk]:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be > 0")
        if overlap < 0:
            raise ValueError("overlap must be >= 0")
        if overlap >= chunk_size:
            raise ValueError("overlap must be < chunk_size")

        step = chunk_size - overlap
        chunks: List[Chunk] = []
        i = 0
        for start in range(0, self.n, step):
            end = min(start + chunk_size, self.n)
            if start >= end:
                break
            chunks.append(
                Chunk(
                    id=self._make_id("linear", i, shape),
                    start=start,
                    end=end,
                    text=self.text[start:end],
                    meta={"chunk_size": chunk_size, "overlap": overlap, "step": step, "shape": shape},
                )
            )
            i += 1
            if end >= self.n:
                break
        return chunks

    # ----------------------------
    # Strategy 2: Pyramid (multi-res)
    # ----------------------------
    def chunk_pyramid(
        self,
        base_chunk_size: int = 256,
        levels: int = 4,
        overlap: int = 32,
        growth: float = 2.0,
        shape: str = "pyramid",
    ) -> List[Chunk]:
        """
        Create chunks at increasing granularity (large-to-small).
        Level 0: largest chunks, then smaller down the pyramid.
        """
        if levels <= 0:
            raise ValueError("levels must be > 0")
        if base_chunk_size <= 0:
            raise ValueError("base_chunk_size must be > 0")
        if overlap < 0:
            raise ValueError("overlap must be >= 0")

        # Largest first
        chunks: List[Chunk] = []
        seen_spans = set()

        for lvl in range(levels):
            chunk_size = int(base_chunk_size * (growth ** (levels - lvl - 1)))
            ov = min(overlap, max(0, chunk_size // 4))
            if ov >= chunk_size:
                ov = max(0, chunk_size - 1)

            linear_chunks = self.chunk_linear(chunk_size=chunk_size, overlap=ov, shape=f"{shape}:L{lvl}")
            for c in linear_chunks:
                key = (c.start, c.end, lvl, chunk_size)
                if key in seen_spans:
                    continue
                seen_spans.add(key)
                chunks.append(
                    Chunk(
                        id=self._make_id("pyramid", len(chunks), f"{shape}:L{lvl}"),
                        start=c.start,
                        end=c.end,
                        text=c.text,
                        meta={**c.meta, "pyramid_level": lvl, "chunk_size": chunk_size, "overlap": ov},
                    )
                )

        # Optional: keep stable ordering by start then end then pyramid level
        chunks.sort(key=lambda x: (x.start, x.end, x.meta.get("pyramid_level", 0)))
        return chunks

    # ----------------------------
    # Strategy 3: Sliding multiscale
    # ----------------------------
    def chunk_sliding_multiscale(
        self,
        window_sizes: Iterable[int] = (128, 256, 512),
        overlap_frac: float = 0.25,
        shape: str = "multiscale",
    ) -> List[Chunk]:
        """
        Produce partitions at multiple window sizes simultaneously.
        """
        sizes = list(window_sizes)
        if not sizes:
            raise ValueError("window_sizes must not be empty")
        if any(s <= 0 for s in sizes):
            raise ValueError("all window sizes must be > 0")
        if not (0.0 <= overlap_frac < 1.0):
            raise ValueError("overlap_frac must be in [0, 1)")

        chunks: List[Chunk] = []
        idx = 0
        for ws in sizes:
            ov = int(ws * overlap_frac)
            ov = max(0, min(ov, ws - 1))
            linear_chunks = self.chunk_linear(chunk_size=ws, overlap=ov, shape=f"{shape}:ws{ws}")
            for c in linear_chunks:
                chunks.append(
                    Chunk(
                        id=self._make_id("multiscale", idx, f"{shape}:ws{ws}"),
                        start=c.start,
                        end=c.end,
                        text=c.text,
                        meta={**c.meta, "window_size": ws, "overlap_frac": overlap_frac},
                    )
                )
                idx += 1
        return chunks

    # ----------------------------
    # Strategy 4: Sentence/paragraph aware (ragged boundary)
    # ----------------------------
    def chunk_boundaries(
        self,
        target_size: int = 512,
        min_size: int = 128,
        shape: str = "boundaries",
    ) -> List[Chunk]:
        """
        Split on paragraph boundaries first, then sentence-ish using '.' heuristics,
        and pack into target-size chunks with ragged edges.
        """
        if target_size <= 0:
            raise ValueError("target_size must be > 0")
        if min_size <= 0:
            raise ValueError("min_size must be > 0")
        if min_size > target_size:
            raise ValueError("min_size must be <= target_size")

        # Rough paragraph split with character spans
        paras: List[Tuple[int, int]] = []
        start = 0
        while start < self.n:
            # Find next double newline (paragraph boundary)
            j = self.text.find("\n\n", start)
            if j == -1:
                paras.append((start, self.n))
                break
            paras.append((start, j))
            start = j + 2

        chunks: List[Chunk] = []
        buf_start: Optional[int] = None
        buf_end: Optional[int] = None

        def flush(buf_s: int, buf_e: int, chunk_index: int) -> None:
            nonlocal chunks
            if buf_e <= buf_s:
                return
            txt = self.text[buf_s:buf_e]
            if len(txt) < min_size and chunks:
                # If too small, merge into previous chunk if possible
                prev = chunks[-1]
                # Merge spans (best-effort; keep exact text)
                merged = self.text[prev.start:buf_e]
                chunks[-1] = Chunk(
                    id=prev.id,
                    start=prev.start,
                    end=buf_e,
                    text=merged,
                    meta={**prev.meta, "merged": True, "shape": shape},
                )
            else:
                chunks.append(
                    Chunk(
                        id=self._make_id("boundaries", chunk_index, shape),
                        start=buf_s,
                        end=buf_e,
                        text=txt,
                        meta={"target_size": target_size, "min_size": min_size, "shape": shape},
                    )
                )

        chunk_index = 0
        for ps, pe in paras:
            # Sentence-ish split inside paragraph
            para = self.text[ps:pe]
            # Keep '.' split including the delimiter
            segs: List[Tuple[int, int]] = []
            k = 0
            while k < len(para):
                dot = para.find(".", k)
                if dot == -1:
                    segs.append((k, len(para)))
                    break
                seg_end = dot + 1
                segs.append((k, seg_end))
                k = seg_end
                # handle whitespace after periods
                while k < len(para) and para[k] in " \t\r\n":
                    k += 1

            for ss, se in segs:
                abs_s = ps + ss
                abs_e = ps + se
                seg_len = abs_e - abs_s
                if buf_start is None:
                    buf_start, buf_end = abs_s, abs_e
                else:
                    # Extend buffer
                    buf_end = abs_e

                # If buffer reached target, flush
                if buf_end - buf_start >= target_size:
                    flush(buf_start, buf_end, chunk_index)
                    chunk_index += 1
                    buf_start, buf_end = None, None

                # If a segment itself is huge, flush it alone
                if seg_len >= target_size:
                    if buf_start is not None:
                        flush(buf_start, buf_end, chunk_index)
                        chunk_index += 1
                        buf_start, buf_end = None, None
                    flush(abs_s, abs_e, chunk_index)
                    chunk_index += 1

        if buf_start is not None and buf_end is not None:
            flush(buf_start, buf_end, chunk_index)

        return chunks

    # ----------------------------
    # Strategy 5: Ragged blocks (irregular sizes)
    # ----------------------------
    def chunk_ragged_blocks(
        self,
        min_chunk: int = 128,
        max_chunk: int = 1024,
        jitter: float = 0.35,
        shape: str = "ragged",
    ) -> List[Chunk]:
        """
        Build irregular partitions with a simple deterministic pseudo-random schedule.
        (Deterministic: derived from content length / indices, so it’s stable.)
        """
        import math

        if min_chunk <= 0 or max_chunk <= 0:
            raise ValueError("min_chunk and max_chunk must be > 0")
        if min_chunk > max_chunk:
            raise ValueError("min_chunk must be <= max_chunk")
        if not (0.0 <= jitter <= 1.0):
            raise ValueError("jitter must be in [0, 1]")

        chunks: List[Chunk] = []
        i = 0
        pos = 0

        # Deterministic "noise" function
        def noise(t: int) -> float:
            # in [0,1)
            return (math.sin(0.0007 * (t + 1) * (self.n + 3)) * 0.5 + 0.5)

        while pos < self.n:
            base = (min_chunk + max_chunk) / 2.0
            n1 = noise(i * 17 + pos)
            n2 = noise(i * 31 + pos * 3)
            # jitter around base, but clipped to [min_chunk, max_chunk]
            size = base * (1.0 + (n1 - 0.5) * 2.0 * jitter)
            # also introduce a bias to vary near min/max
            size = size * (0.6 + 0.8 * n2)
            size = int(self._clamp(size, min_chunk, max_chunk))

            end = min(pos + size, self.n)
            if end <= pos:
                break

            chunks.append(
                Chunk(
                    id=self._make_id("ragged", i, shape),
                    start=pos,
                    end=end,
                    text=self.text[pos:end],
                    meta={"min_chunk": min_chunk, "max_chunk": max_chunk, "jitter": jitter, "shape": shape},
                )
            )
            i += 1
            pos = end

        return chunks

    # ----------------------------
    # Dispatcher: choose multiple shapes at once
    # ----------------------------
    def chunk_all(
        self,
        linear: Optional[Dict[str, object]] = None,
        pyramid: Optional[Dict[str, object]] = None,
        multiscale: Optional[Dict[str, object]] = None,
        boundaries: Optional[Dict[str, object]] = None,
        ragged: Optional[Dict[str, object]] = None,
        dedup: bool = True,
    ) -> Dict[str, List[Chunk]]:
        """
        Generate multiple chunking 'shapes' at once.
        """
        results: Dict[str, List[Chunk]] = {}
        linear = linear or {"chunk_size": 512, "overlap": 64}
        pyramid = pyramid or {"base_chunk_size": 256, "levels": 3, "overlap": 32}
        multiscale = multiscale or {"window_sizes": (128, 256, 512), "overlap_frac": 0.25}
        boundaries = boundaries or {"target_size": 512, "min_size": 128}
        ragged = ragged or {"min_chunk": 128, "max_chunk": 1024, "jitter": 0.35}

        results["linear"] = self.chunk_linear(**linear, shape="line")
        results["pyramid"] = self.chunk_pyramid(**pyramid, shape="pyramid")
        results["multiscale"] = self.chunk_sliding_multiscale(**multiscale, shape="multiscale")
        results["boundaries"] = self.chunk_boundaries(**boundaries, shape="boundaries")
        results["ragged"] = self.chunk_ragged_blocks(**ragged, shape="ragged")

        if dedup:
            # Dedup exact spans per strategy set (but keep different strategies).
            for k, chunks in results.items():
                seen = set()
                deduped = []
                for c in chunks:
                    key = (c.start, c.end)
                    if key in seen:
                        continue
                    seen.add(key)
                    deduped.append(c)
                results[k] = deduped

        return results


# ----------------------------
# Example usage (safe demo)
# ----------------------------
def _demo() -> None:
    sample = (
        "Quantum chunking is like measuring a signal multiple ways. "
        "We partition text into windows, pyramids, and irregular blocks.\n\n"
        "Each strategy emphasizes different local structure. "
        "For LLM retrieval-augmented generation, multi-scale chunks can improve coverage. "
        "Try generating linear, pyramid, multiscale, boundary-aware, and ragged partitions."
    )

    c = Chunker(sample)
    shapes = c.chunk_all(
        linear={"chunk_size": 80, "overlap": 20},
        pyramid={"base_chunk_size": 40, "levels": 3, "overlap": 10},
        multiscale={"window_sizes": (50, 80, 120), "overlap_frac": 0.2},
        boundaries={"target_size": 90, "min_size": 30},
        ragged={"min_chunk": 30, "max_chunk": 90, "jitter": 0.5},
    )

    for name, chunks in shapes.items():
        print(f"\n== {name} ({len(chunks)} chunks) ==")
        for ch in chunks[:3]:
            print(f"- [{ch.start}:{ch.end}] {repr(ch.text[:60])}...")


if __name__ == "__main__":
    _demo()
