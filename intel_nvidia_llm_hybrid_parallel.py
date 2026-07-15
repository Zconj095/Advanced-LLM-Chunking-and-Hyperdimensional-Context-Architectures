# intel_nvidia_llm_hybrid_parallel.py
"""
Intel (CPU / Hyper-Threading) + NVIDIA (GPU / CUDA cores) hybrid parallel
for LLM processing of very large corpora.

Goal:
- Stream + shard documents (200GB+ corpora, many docs up to 20GB each)
- Build/maintain embeddings + retrieval index (optional)
- Run inference and attention/tokens pipelines in a CPU+GPU hybrid manner:
  - CPU threads (Intel) do orchestration, parsing, chunking, re-ranking prep,
    batching decisions, CPU-side pre/post-processing.
  - GPU (CUDA cores) does compute-heavy stages:
    - tokenization (optionally via GPU tokenizers or fast-paths)
    - embeddings / forward passes
    - attention/ML ops (via frameworks like PyTorch/Transformers)

This file is intentionally "engineering-strong" and conceptual:
- It provides a working scaffolding that demonstrates the hybrid parallel architecture.
- It does NOT assume you can truly fit 10M tokens context in one forward pass
  (today's typical LLMs cannot do that directly). Instead it uses:
    - chunking
    - sliding-window / hierarchical summarization
    - retrieval-driven long-context selection
    - streaming aggregation
- For "10M+ context" style corpora, the correct game-design approach is:
    * treat long context as a dynamic memory graph, not a single KV cache.

Requirements:
  - Python 3.10+
  - torch (CUDA build)
  - transformers
  - fastapi optional (not used)
  - tqdm
  - psutil (optional)
  - sentence-transformers optional for embeddings (not required)

Run:
  python intel_nvidia_llm_hybrid_parallel.py --input /path/to/your/docs --query "..."
"""

from __future__ import annotations

import os
import math
import argparse
import json
import time
import threading
import queue
from dataclasses import dataclass
from typing import Iterable, List, Tuple, Dict, Optional

import torch
from tqdm import tqdm

from transformers import AutoTokenizer, AutoModelForCausalLM

# ----------------------------
# Core configuration
# ----------------------------

@dataclass
class HybridConfig:
    # Intel CPU parallelism (hyper-threading helps throughput)
    cpu_worker_threads: int = max(2, (os.cpu_count() or 8) - 2)

    # GPU settings (CUDA streams can overlap compute with transfers)
    gpu_batch_size: int = 2
    gpu_max_seq_len: int = 4096  # typical; long context handled via hierarchy/retrieval

    # Chunking strategy for 20GB docs
    # In practice: tokenize -> chunk -> store embeddings -> retrieve top-K chunks
    chunk_chars: int = 200_000  # heuristic for huge docs; adjust to your pipeline
    chunk_overlap_chars: int = 20_000

    # Retrieval / long context selection
    top_k_chunks: int = 16
    # Hierarchical summarization depth (optional)
    summary_passes: int = 2

    # Safety / performance knobs
    fp16: bool = True
    use_flash_attention_if_available: bool = True

# ----------------------------
# CPU-side streaming ingestion
# ----------------------------

def stream_text_files(root: str) -> Iterable[str]:
    """
    Yields file paths for all text-ish documents under root.
    Adjust extensions to your dataset.
    """
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if fn.lower().endswith((".txt", ".md", ".jsonl", ".csv")):
                yield os.path.join(dirpath, fn)

def read_file_streaming(path: str, encoding: str = "utf-8") -> Iterable[str]:
    """
    Streaming read to avoid loading 20GB into memory at once.
    Yields raw text in chunks.
    """
    with open(path, "r", encoding=encoding, errors="ignore") as f:
        while True:
            buf = f.read(16 * 1024 * 1024)  # 16MB blocks
            if not buf:
                break
            yield buf

def chunk_text(raw: str, chunk_chars: int, overlap_chars: int) -> List[str]:
    """
    Simple character chunking for scaffolding.
    Real systems should chunk by tokens with the tokenizer for better control.
    """
    if len(raw) <= chunk_chars:
        return [raw]

    chunks = []
    start = 0
    while start < len(raw):
        end = min(len(raw), start + chunk_chars)
        chunk = raw[start:end]
        chunks.append(chunk)
        if end == len(raw):
            break
        start = end - overlap_chars
    return chunks

# ----------------------------
# Intel hyper-threading workers (CPU)
# ----------------------------

class CPUPipeline:
    """
    CPU workers:
      - ingest and chunk documents
      - perform lightweight transforms (cleaning, metadata)
      - place candidate chunks into GPU queue
    """

    def __init__(self, cfg: HybridConfig, tokenizer):
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.task_q: queue.Queue = queue.Queue(maxsize=cfg.cpu_worker_threads * 4)
        self.out_q: queue.Queue = queue.Queue(maxsize=cfg.cpu_worker_threads * 4)
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()

    def worker(self, worker_id: int, doc_paths: List[str]):
        """
        Each worker ingests a subset of paths and produces chunk items.
        """
        for idx in range(worker_id, len(doc_paths), self.cfg.cpu_worker_threads):
            if self._stop.is_set():
                return
            path = doc_paths[idx]
            try:
                rolling = ""
                for block in read_file_streaming(path):
                    if self._stop.is_set():
                        return
                    rolling += block
                    # Once rolling gets large enough, chunk it and keep tail for overlap.
                    if len(rolling) > self.cfg.chunk_chars * 2:
                        head = rolling[: self.cfg.chunk_chars * 2]
                        tail = rolling[-self.cfg.chunk_overlap_chars :]
                        chunks = chunk_text(head, self.cfg.chunk_chars, self.cfg.chunk_overlap_chars)
                        for ci, ch in enumerate(chunks):
                            # Minimal pre-token filtering
                            tok_len = len(self.tokenizer.encode(ch, add_special_tokens=False))
                            if tok_len < 8:
                                continue
                            item = {
                                "doc_path": path,
                                "chunk_index": ci,
                                "text": ch,
                                "token_len": tok_len
                            }
                            self.task_q.put(item)
                        rolling = tail

                # Final flush
                if rolling.strip():
                    chunks = chunk_text(rolling, self.cfg.chunk_chars, self.cfg.chunk_overlap_chars)
                    for ci, ch in enumerate(chunks):
                        tok_len = len(self.tokenizer.encode(ch, add_special_tokens=False))
                        if tok_len >= 8:
                            self.task_q.put({
                                "doc_path": path,
                                "chunk_index": ci,
                                "text": ch,
                                "token_len": tok_len
                            })
            except Exception as e:
                # In production: logging + error handling
                print(f"[CPU worker {worker_id}] error on {path}: {e}")

        # Signal end of tasks per worker by pushing sentinels later outside.

    def run(self, doc_paths: List[str]) -> None:
        threads = []
        for w in range(self.cfg.cpu_worker_threads):
            t = threading.Thread(target=self.worker, args=(w, doc_paths), daemon=True)
            t.start()
            threads.append(t)

        return threads

# ----------------------------
# GPU-side compute (CUDA)
# ----------------------------

class GPUPipeline:
    """
    GPU pipeline:
      - consumes chunk items from CPU queue
      - tokenizes and runs model to compute embeddings or summarization
      - uses CUDA streams to overlap H2D/D2H with compute
    """

    def __init__(self, cfg: HybridConfig, tokenizer, model, device: str = "cuda"):
        self.cfg = cfg
        self.tokenizer = tokenizer
        self.model = model
        self.device = device

        self.cuda_stream = torch.cuda.Stream(device=device)
        self.main_stream = torch.cuda.default_stream(device=device)

    @torch.inference_mode()
    def summarize_selected_chunks(self, selected_texts: List[str], query: str) -> str:
        """
        A simple hierarchical strategy:
          - build a prompt from top-K chunks
          - summarize or answer
        For real 10M-context:
          - you'd do iterative chunk scoring + map/reduce summarization + memory graph.
        """
        # Build a bounded prompt (GPU max seq length)
        # NOTE: prompt construction is the "game rule"—it prevents KV explosion.
        joined = "\n\n".join([f"[CHUNK {i}]\n{t[:12000]}" for i, t in enumerate(selected_texts)])
        prompt = (
            f"User query:\n{query}\n\n"
            f"Relevant context (top chunks):\n{joined}\n\n"
            "Task:\n"
            "Provide a concise, accurate answer grounded strictly in the context. "
            "If context is insufficient, say so.\n"
        )

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.cfg.gpu_max_seq_len
        ).to(self.device)

        with torch.cuda.stream(self.cuda_stream):
            out = self.model.generate(
                **inputs,
                max_new_tokens=512,
                do_sample=False,
                num_beams=2
            )

        # Ensure stream completion before reading output
        self.cuda_stream.synchronize()
        text = self.tokenizer.decode(out[0], skip_special_tokens=True)
        return text

# ----------------------------
# Retrieval / selection (scaffold)
# ----------------------------

def naive_chunk_rerank_by_query_overlap(chunks: List[Dict], query: str, top_k: int) -> List[Dict]:
    """
    Toy selection to demonstrate the hybrid idea.
    Replace with embeddings + vector search for production.
    """
    q = query.lower().split()
    qset = set([w for w in q if len(w) > 2])

    def score(item):
        t = item["text"].lower()
        hits = sum(1 for w in qset if w in t)
        # Prefer shorter chunks slightly to reduce prompt bloat
        return (hits, -item["token_len"])

    ranked = sorted(chunks, key=score, reverse=True)
    return ranked[:top_k]

# ----------------------------
# End-to-end hybrid orchestrator
# ----------------------------

def hybrid_process_documents(
    cfg: HybridConfig,
    input_root: str,
    query: str,
    model_name: str = "gpt2"
) -> str:
    """
    Orchestrates:
      - CPU chunking/parsing (Intel hyper threads)
      - GPU compute for answering (CUDA)
      - selection strategy (toy; replace with embeddings)
    """

    # Device selection
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()

    # CPU doc list
    doc_paths = list(stream_text_files(input_root))
    if not doc_paths:
        raise FileNotFoundError(f"No .txt/.md/.jsonl/.csv files found under: {input_root}")

    # CPU pipeline
    cpu = CPUPipeline(cfg, tokenizer)
    _threads = cpu.run(doc_paths)

    # Sentinel logic: push sentinel after all CPU threads complete
    # We'll do it simply: join threads, then consume until sentinels arrive.
    for t in _threads:
        t.join()
    # signal end: put None sentinels
    for _ in range(cfg.cpu_worker_threads):
        cpu.task_q.put(None)

    # GPU pipeline
    gpu = GPUPipeline(cfg, tokenizer, model, device=device)

    # Stream chunks from CPU -> buffer for "retrieval" selection
    # In production you would not buffer all; you'd embed + vector search incrementally.
    buffer: List[Dict] = []
    total_seen = 0

    while True:
        item = cpu.task_q.get()
        if item is None:
            break
        buffer.append(item)
        total_seen += 1

        # Heuristic: stop early once we have enough candidate chunks for selection.
        # For massive corpora, you'd keep a vector index persistent on disk instead.
        if len(buffer) >= (cfg.top_k_chunks * 64):
            break

    # Toy selection; replace with embeddings+ANN
    selected = naive_chunk_rerank_by_query_overlap(buffer, query, cfg.top_k_chunks)

    selected_texts = [x["text"] for x in selected]
    answer_text = gpu.summarize_selected_chunks(selected_texts, query)
    return answer_text


# ----------------------------
# CLI
# ----------------------------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True, help="Root folder of documents (.txt/.md/.jsonl/.csv).")
    p.add_argument("--query", required=True, help="Question/query for the LLM.")
    p.add_argument("--model", default="gpt2", help="Transformers causal LM model name.")
    p.add_argument("--cpu_workers", type=int, default=None)
    p.add_argument("--gpu_batch", type=int, default=None)
    p.add_argument("--max_seq_len", type=int, default=4096)
    args = p.parse_args()

    cfg = HybridConfig(
        cpu_worker_threads=args.cpu_workers or max(2, (os.cpu_count() or 8) - 2),
        gpu_batch_size=args.gpu_batch or 2,
        gpu_max_seq_len=args.max_seq_len
    )

    t0 = time.time()
    ans = hybrid_process_documents(cfg, args.input, args.query, model_name=args.model)
    dt = time.time() - t0

    print("\n========== ANSWER ==========")
    print(ans)
    print(f"\n[done in {dt:.2f}s | cpu_workers={cfg.cpu_worker_threads} | device={'cuda' if torch.cuda.is_available() else 'cpu'}]")

if __name__ == "__main__":
    main()
