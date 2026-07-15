#!/usr/bin/env python3
"""
LLM Chunking + "Read-and-Speak" Explanation Pipeline

What this file does:
1) Loads a massive document (PDF/text/markdown/plain text).
2) Chunks it down into manageable pieces (token-aware if tiktoken is available,
   otherwise a heuristic char-based fallback).
3) Summarizes each chunk (optional).
4) Builds a compact global outline from chunk summaries (optional).
5) Uses an LLM to generate an explanation spoken to the user.
6) Uses text-to-speech (TTS) to "explain information from the data that has been read".

Notes:
- Requires OpenAI API key in environment: OPENAI_API_KEY
- Requires ffmpeg (often) for some TTS backends; this script uses gTTS by default.
- gTTS may be slow for long outputs; consider limiting speaking length.

Install:
  pip install openai tiktoken pypdf2 gtts tqdm

Run:
  python chunk_and_speak.py --input path/to/doc.pdf --model gpt-4o-mini --speak

"""

from __future__ import annotations

import argparse
import os
import re
import sys
from dataclasses import dataclass
from typing import List, Optional, Dict, Tuple, Iterable

from tqdm import tqdm

# Optional imports
try:
    import tiktoken  # token-aware chunking
except Exception:
    tiktoken = None

try:
    from PyPDF2 import PdfReader  # PDF parsing
except Exception:
    PdfReader = None

try:
    from gtts import gTTS  # simple speech synthesis
except Exception:
    gTTS = None

from openai import OpenAI


# -----------------------------
# Utilities: token counting / splitting
# -----------------------------

def get_encoder(model: str):
    if tiktoken is None:
        return None
    try:
        return tiktoken.encoding_for_model(model)
    except Exception:
        # fall back to a generic encoding
        return tiktoken.get_encoding("cl100k_base")


def estimate_tokens(text: str, model: str) -> int:
    enc = get_encoder(model)
    if enc is None:
        # heuristic: ~4 chars per token for English
        return max(1, len(text) // 4)
    return len(enc.encode(text))


def chunk_text(
    text: str,
    model: str,
    max_tokens: int = 1200,
    overlap_tokens: int = 150
) -> List[str]:
    """
    Chunk a massive document into token-aware segments with overlap.

    Strategy:
    - Split into paragraphs
    - Build chunks until max_tokens is reached
    - Add overlap to preserve context across boundaries
    """
    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    enc = get_encoder(model)

    # Split by blank lines to preserve structure
    paragraphs = re.split(r"\n\s*\n+", text)

    if enc is None:
        # Char-based fallback
        chunks: List[str] = []
        cur: List[str] = []
        cur_len = 0

        approx_token_chars = 4
        max_chars = max_tokens * approx_token_chars
        overlap_chars = overlap_tokens * approx_token_chars

        for p in paragraphs:
            p = p.strip()
            if not p:
                continue
            if cur_len + len(p) + 2 > max_chars and cur:
                chunk = "\n\n".join(cur).strip()
                chunks.append(chunk)

                # overlap by tail
                tail = chunk[-overlap_chars:] if overlap_chars < len(chunk) else chunk
                cur = [tail]
                cur_len = len(tail)

            cur.append(p)
            cur_len += len(p) + 2

        if cur:
            chunks.append("\n\n".join(cur).strip())
        return chunks

    # Token-aware build
    def tok_len(s: str) -> int:
        return len(enc.encode(s))

    chunks: List[str] = []
    cur: List[str] = []
    cur_tokens = 0

    for p in paragraphs:
        p = p.strip()
        if not p:
            continue

        p_tokens = tok_len(p)
        # If a paragraph alone is too big, hard-split it by tokens
        if p_tokens > max_tokens:
            # Flush current chunk first
            if cur:
                chunks.append("\n\n".join(cur).strip())
                cur = []
                cur_tokens = 0

            toks = enc.encode(p)
            start = 0
            while start < len(toks):
                end = min(start + max_tokens, len(toks))
                seg = enc.decode(toks[start:end]).strip()
                chunks.append(seg)
                # overlap
                start = max(0, end - overlap_tokens)
            continue

        # Normal paragraph add
        if cur_tokens + p_tokens + 2 > max_tokens and cur:
            chunks.append("\n\n".join(cur).strip())

            # overlap: take last overlap_tokens from previous chunk
            prev = chunks[-1]
            prev_toks = enc.encode(prev)
            tail_toks = prev_toks[-overlap_tokens:] if overlap_tokens < len(prev_toks) else prev_toks
            tail = enc.decode(tail_toks).strip()
            cur = [tail] if tail else []
            cur_tokens = tok_len(tail) if tail else 0

        cur.append(p)
        cur_tokens += p_tokens + 2

    if cur:
        chunks.append("\n\n".join(cur).strip())

    return chunks


# -----------------------------
# Document loading
# -----------------------------

def load_text_from_file(path: str) -> str:
    ext = os.path.splitext(path)[1].lower()

    if ext == ".pdf":
        if PdfReader is None:
            raise RuntimeError("PyPDF2 not installed. Install with: pip install pypdf2")
        reader = PdfReader(path)
        parts: List[str] = []
        for page in reader.pages:
            parts.append(page.extract_text() or "")
        return "\n\n".join(parts).strip()

    # For common text-like formats
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read().strip()


# -----------------------------
# LLM prompting: chunk summarization + global explanation
# -----------------------------

@dataclass
class LLMConfig:
    model: str
    temperature: float = 0.2


def summarize_chunk(client: OpenAI, cfg: LLMConfig, chunk: str, chunk_index: int, total: int) -> str:
    """
    Create a compact summary from a chunk.
    """
    prompt = (
        "You are an expert technical explainer.\n"
        "Summarize the following document chunk for later synthesis.\n\n"
        f"Chunk {chunk_index+1} of {total}\n"
        "Return:\n"
        "1) 3-7 key bullet points\n"
        "2) Any definitions\n"
        "3) Any important claims or procedures\n\n"
        "CHUNK:\n"
        f"{chunk}\n"
    )

    resp = client.chat.completions.create(
        model=cfg.model,
        temperature=cfg.temperature,
        messages=[
            {"role": "system", "content": "You are precise and thorough. No fluff."},
            {"role": "user", "content": prompt},
        ],
    )
    return resp.choices[0].message.content.strip()


def synthesize_outline(client: OpenAI, cfg: LLMConfig, summaries: List[str], max_topics: int = 12) -> str:
    """
    Turn chunk summaries into a coherent outline.
    """
    joined = "\n\n".join([f"[Summary {i+1}]\n{s}" for i, s in enumerate(summaries)])

    prompt = (
        "You are building a teaching outline.\n"
        f"Create a structured outline with at most {max_topics} topics that covers the entire material.\n"
        "Use the chunk summaries as evidence.\n\n"
        "Return:\n"
        "Title\n"
        "1) Topic A - what it is / why it matters\n"
        "2) Topic B - what it is / why it matters\n"
        "...\n"
        "Also include a short 'How to study this' section.\n\n"
        f"CHUNK SUMMARIES:\n{joined}\n"
    )

    resp = client.chat.completions.create(
        model=cfg.model,
        temperature=cfg.temperature,
        messages=[
            {"role": "system", "content": "Synthesize, don't hallucinate. Only use what summaries suggest."},
            {"role": "user", "content": prompt},
        ],
    )
    return resp.choices[0].message.content.strip()


def explain_from_outline(
    client: OpenAI,
    cfg: LLMConfig,
    outline: str,
    target_audience: str = "a curious learner",
    style: str = "clear, conversational, and structured",
) -> str:
    """
    Generate a spoken-style explanation from an outline.
    """
    prompt = (
        f"Write a spoken explanation for {target_audience}.\n"
        f"Style: {style}\n\n"
        "Requirements:\n"
        "- Use short sections with headings.\n"
        "- Include analogies only if they clarify.\n"
        "- Avoid jargon or define it immediately.\n"
        "- Finish with 5 quick check questions.\n\n"
        f"OUTLINE:\n{outline}\n"
    )

    resp = client.chat.completions.create(
        model=cfg.model,
        temperature=cfg.temperature,
        messages=[
            {"role": "system", "content": "You are a teacher. Speak like a human."},
            {"role": "user", "content": prompt},
        ],
    )
    return resp.choices[0].message.content.strip()


# -----------------------------
# Text-to-speech
# -----------------------------

def speak_text(text: str, out_file: str = "explanation.mp3", lang: str = "en") -> None:
    """
    Convert text to speech using gTTS.
    """
    if gTTS is None:
        raise RuntimeError("gTTS not installed. Install with: pip install gtts")
    # gTTS length limit: keep it reasonable by splitting
    # We'll create multiple segments if needed.
    max_chars = 4500
    chunks = [text[i:i+max_chars] for i in range(0, len(text), max_chars)]

    # Generate sequential mp3 segments
    temp_files = []
    for i, c in enumerate(chunks):
        tts = gTTS(text=c, lang=lang)
        tmp = f"{out_file}.part{i}.mp3"
        tts.save(tmp)
        temp_files.append(tmp)

    # Concatenate parts (requires ffmpeg). If not available, we keep the parts.
    # We'll try to concatenate; if fail, user can join manually.
    try:
        import subprocess
        concat_list = f"{out_file}.concat.txt"
        with open(concat_list, "w", encoding="utf-8") as f:
            for tf in temp_files:
                f.write(f"file '{tf}'\n")

        # ffmpeg concat demuxer
        cmd = [
            "ffmpeg", "-y",
            "-f", "concat", "-safe", "0",
            "-i", concat_list,
            "-c", "copy",
            out_file
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        # Cleanup
        for tf in temp_files:
            try:
                os.remove(tf)
            except OSError:
                pass
        try:
            os.remove(concat_list)
        except OSError:
            pass

        print(f"[TTS] Saved: {out_file}")
    except Exception:
        print("[TTS] Concatenation failed (ffmpeg missing?). Saved parts:")
        for tf in temp_files:
            print(" -", tf)


# -----------------------------
# Main pipeline
# -----------------------------

def run_pipeline(
    input_path: str,
    model: str,
    max_tokens: int,
    overlap_tokens: int,
    summarize_chunks: bool,
    speak: bool,
    out_audio: str,
):
    client = OpenAI()

    cfg = LLMConfig(model=model)

    print("[Load] Reading document...")
    doc_text = load_text_from_file(input_path)
    print(f"[Load] Document chars: {len(doc_text):,}")

    print("[Chunk] Chunking document...")
    chunks = chunk_text(doc_text, model=model, max_tokens=max_tokens, overlap_tokens=overlap_tokens)
    print(f"[Chunk] Total chunks: {len(chunks)}")

    # Safety: prevent runaway for extremely large docs
    # You can increase but expect higher cost/time.
    if len(chunks) > 60:
        print("[Warn] Large document detected; trimming to first 60 chunks for safety.")
        chunks = chunks[:60]

    summaries: List[str] = []
    if summarize_chunks:
        print("[Summarize] Summarizing chunks...")
        for i, ch in enumerate(tqdm(chunks, desc="Chunks")):
            summaries.append(summarize_chunk(client, cfg, ch, i, len(chunks)))

    else:
        # If not summarizing, treat each chunk as a "summary" for synthesis
        summaries = chunks

    print("[Synthesize] Building global outline...")
    outline = synthesize_outline(client, cfg, summaries)

    print("[Explain] Generating spoken explanation...")
    explanation = explain_from_outline(client, cfg, outline)

    # Output files / console
    print("\n" + "=" * 80)
    print(explanation)
    print("=" * 80 + "\n")

    if speak:
        print("[Speak] Converting explanation to speech...")
        speak_text(explanation, out_file=out_audio)


def parse_args():
    p = argparse.ArgumentParser(description="Chunk a massive document with an LLM and speak an explanation.")
    p.add_argument("--input", required=True, help="Path to a .pdf or text/markdown file.")
    p.add_argument("--model", default="gpt-4o-mini", help="OpenAI model name.")
    p.add_argument("--max-tokens", type=int, default=1200, help="Chunk max tokens (token-aware if possible).")
    p.add_argument("--overlap-tokens", type=int, default=150, help="Chunk overlap tokens.")
    p.add_argument("--no-summarize", action="store_true", help="Skip chunk summarization (cost saver).")
    p.add_argument("--speak", action="store_true", help="Use TTS to speak the explanation (requires gTTS).")
    p.add_argument("--out-audio", default="explanation.mp3", help="Output audio filename.")
    return p.parse_args()


def main():
    args = parse_args()
    run_pipeline(
        input_path=args.input,
        model=args.model,
        max_tokens=args.max_tokens,
        overlap_tokens=args.overlap_tokens,
        summarize_chunks=not args.no_summarize,
        speak=args.speak,
        out_audio=args.out_audio,
    )


if __name__ == "__main__":
    main()
