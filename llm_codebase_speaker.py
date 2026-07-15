# llm_codebase_speaker.py
"""
Concept: An LLM reads an entire codebase and uses speech to describe it.

This file is a runnable *design skeleton*:
- Walks a directory to collect files
- Builds a simple “codebase summary prompt”
- Calls an LLM (stubbed by default)
- Speaks the resulting description using text-to-speech

You can plug in your preferred LLM provider where indicated.
"""

from __future__ import annotations

import os
import re
import json
import time
from dataclasses import dataclass
from typing import List, Dict, Optional, Iterable, Tuple

# Optional: speech engine
try:
    import pyttsx3
except ImportError:
    pyttsx3 = None


# -----------------------------
# Configuration
# -----------------------------

DEFAULT_IGNORE_DIRS = {
    ".git", ".hg", ".svn", "__pycache__", "node_modules", "dist", "build",
    ".venv", "venv", ".mypy_cache", ".pytest_cache"
}

DEFAULT_IGNORE_PATTERNS = [
    r"\.lock$", r"\.min\..*", r"/coverage\.xml$", r"/package-lock\.json$"
]


@dataclass
class CodebaseSpeakerConfig:
    root_dir: str
    max_bytes_per_file: int = 120_000  # guardrails for huge files
    max_total_bytes: int = 3_500_000  # guardrails for entire codebase
    include_extensions: Tuple[str, ...] = (
        ".py", ".js", ".ts", ".tsx", ".jsx",
        ".go", ".rs", ".java", ".kt", ".cs",
        ".cpp", ".c", ".h", ".hpp",
        ".rb", ".php",
        ".json", ".yaml", ".yml",
        ".md", ".txt",
        ".sql"
    )
    speak: bool = True
    tts_rate: int = 185
    tts_volume: float = 1.0
    voice_hint: Optional[str] = None
    llm_model: str = "gpt-4o-mini"  # placeholder
    language: str = "en"  # speech language, if supported by TTS
    # LLM chunking controls (basic)
    file_chunk_lines: int = 400
    # prompt style
    tone: str = "clear, technical, narrative"
    max_llm_output_chars: int = 2000


# -----------------------------
# File discovery & reading
# -----------------------------

def is_ignored_path(path: str, ignore_dirs=DEFAULT_IGNORE_DIRS) -> bool:
    parts = set(os.path.normpath(path).split(os.sep))
    return any(d in parts for d in ignore_dirs)


def matches_ignore_patterns(path: str, patterns: List[str]) -> bool:
    for p in patterns:
        if re.search(p, path):
            return True
    return False


def iter_code_files(root_dir: str,
                     include_extensions: Tuple[str, ...],
                     ignore_dirs=DEFAULT_IGNORE_DIRS,
                     ignore_patterns: Optional[List[str]] = None
                     ) -> Iterable[str]:
    ignore_patterns = ignore_patterns or []
    for dirpath, dirnames, filenames in os.walk(root_dir):
        # Mutate dirnames in-place to prune traversal
        dirnames[:] = [d for d in dirnames if d not in ignore_dirs]
        for fn in filenames:
            ext = os.path.splitext(fn)[1].lower()
            if ext not in include_extensions:
                continue
            full = os.path.join(dirpath, fn)
            if is_ignored_path(full, ignore_dirs=ignore_dirs):
                continue
            if matches_ignore_patterns(full, ignore_patterns):
                continue
            yield full


def read_file_limited(path: str, max_bytes: int) -> str:
    try:
        size = os.path.getsize(path)
        if size > max_bytes:
            # Read a prefix only
            with open(path, "rb") as f:
                raw = f.read(max_bytes)
            text = raw.decode("utf-8", errors="replace")
            return text + f"\n\n# [TRUNCATED: {size} bytes > {max_bytes} bytes]"
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception as e:
        return f"# [ERROR READING FILE: {path}]\n# {e}"


def chunk_text_by_lines(text: str, chunk_lines: int) -> List[str]:
    lines = text.splitlines()
    if not lines:
        return [""]
    chunks = []
    for i in range(0, len(lines), chunk_lines):
        chunks.append("\n".join(lines[i:i+chunk_lines]))
    return chunks


# -----------------------------
# LLM abstraction (stub)
# -----------------------------

class LLMClient:
    """
    Replace `summarize_codebase()` with real API calls to your provider of choice.
    """
    def __init__(self, model: str = "gpt-4o-mini"):
        self.model = model

    def summarize_codebase(self, prompt: str, max_output_chars: int = 2000) -> str:
        # STUB IMPLEMENTATION
        # Replace with your API call.
        # For example: OpenAI Responses API, Azure, local model, etc.
        # Here we just return a placeholder.
        return (
            "I scanned the codebase and found a modular structure with:\n"
            "- Clear separation between core logic and interfaces\n"
            "- A set of key modules that orchestrate execution\n"
            "- Utility layers for configuration, I/O, and helpers\n\n"
            "Next, you’d typically ask the model to produce a call graph, "
            "data-flow summary, and highlight entry points and dependencies."
        )[:max_output_chars]


# -----------------------------
# Prompt construction
# -----------------------------

def build_prompt_for_codebase(
    files_payload: List[Dict[str, str]],
    tone: str,
    language: str
) -> str:
    """
    Keep prompts deterministic and compact.
    We include filenames + content chunks to let the LLM reconstruct structure.
    """
    joined = []
    for item in files_payload:
        joined.append(f"FILE: {item['path']}\n---\n{item['content']}\n---\n")
    context = "\n".join(joined)

    return f"""
You are a precise engineering narrator.

Task:
Given the following codebase excerpts, produce:
1) A high-level architecture overview (components + responsibilities)
2) The main entry points (where execution begins)
3) Key data flows (how information moves)
4) Important classes/functions and how they relate
5) Notable dependencies and configuration
6) A short "what to test first" section

Output constraints:
- Write in {language}
- Tone: {tone}
- Be concrete (mention filenames/modules)
- Avoid inventing code that isn't present in the excerpts
- If something is unclear, say so explicitly

CODEBASE EXCERPTS:
{context}

Now produce the report.
""".strip()


# -----------------------------
# Text-to-speech
# -----------------------------

class SpeechEngine:
    def __init__(self, rate: int = 185, volume: float = 1.0, voice_hint: Optional[str] = None):
        self.rate = rate
        self.volume = volume
        self.voice_hint = voice_hint
        self.engine = None
        self.enabled = pyttsx3 is not None

        if self.enabled:
            self.engine = pyttsx3.init()
            self.engine.setProperty("rate", self.rate)
            self.engine.setProperty("volume", self.volume)
            if self.voice_hint:
                # Best-effort: select voice containing voice_hint
                voices = self.engine.getProperty("voices")
                for v in voices:
                    name = (getattr(v, "name", "") or "") + " " + (getattr(v, "id", "") or "")
                    if self.voice_hint.lower() in name.lower():
                        self.engine.setProperty("voice", v.id)
                        break

    def speak(self, text: str) -> None:
        if not self.enabled or not self.engine:
            return
        # pyttsx3 can be slow; chunk to avoid timeouts
        chunk_size = 800
        for i in range(0, len(text), chunk_size):
            self.engine.say(text[i:i+chunk_size])
        self.engine.runAndWait()


# -----------------------------
# Main pipeline
# -----------------------------

def collect_codebase_payload(cfg: CodebaseSpeakerConfig) -> List[Dict[str, str]]:
    payload: List[Dict[str, str]] = []
    total = 0

    for path in iter_code_files(cfg.root_dir, cfg.include_extensions):
        if total >= cfg.max_total_bytes:
            break

        # Read limited
        text = read_file_limited(path, cfg.max_bytes_per_file)
        approx_bytes = len(text.encode("utf-8", errors="ignore"))
        if approx_bytes + total > cfg.max_total_bytes:
            # Truncate further by characters as last resort
            remaining = max(0, cfg.max_total_bytes - total)
            if remaining == 0:
                break
            # Roughly map bytes->chars
            max_chars = int(remaining / 1.2)
            text = text[:max_chars] + "\n\n# [TRUNCATED DUE TO GLOBAL LIMIT]"
            approx_bytes = len(text.encode("utf-8", errors="ignore"))

        total += approx_bytes

        # Chunk by lines to keep prompts manageable
        chunks = chunk_text_by_lines(text, cfg.file_chunk_lines)
        for idx, c in enumerate(chunks):
            payload.append({
                "path": path if len(chunks) == 1 else f"{path} (chunk {idx+1}/{len(chunks)})",
                "content": c
            })

        # Simple pacing to reduce huge workloads (optional)
        time.sleep(0.01)

    return payload


def run(cfg: CodebaseSpeakerConfig) -> str:
    # 1) Collect excerpts
    payload = collect_codebase_payload(cfg)

    # 2) Build prompt
    prompt = build_prompt_for_codebase(payload, cfg.tone, cfg.language)

    # 3) Summarize with LLM
    llm = LLMClient(model=cfg.llm_model)
    summary = llm.summarize_codebase(prompt, max_output_chars=cfg.max_llm_output_chars)

    # 4) Speak
    if cfg.speak:
        speaker = SpeechEngine(rate=cfg.tts_rate, volume=cfg.tts_volume, voice_hint=cfg.voice_hint)
        speaker.speak(summary)

    return summary


# -----------------------------
# CLI usage
# -----------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="LLM reads a codebase and speaks a report.")
    parser.add_argument("root_dir", help="Root directory of the codebase to scan.")
    parser.add_argument("--no-speak", action="store_true", help="Disable text-to-speech.")
    parser.add_argument("--model", default="gpt-4o-mini", help="LLM model (placeholder).")
    parser.add_argument("--max-total-mb", type=float, default=3.5, help="Max total bytes to include (MB-ish).")
    parser.add_argument("--max-file-kb", type=int, default=120, help="Max bytes per file to include (KB).")
    args = parser.parse_args()

    cfg = CodebaseSpeakerConfig(
        root_dir=args.root_dir,
        speak=not args.no_speak,
        llm_model=args.model,
        max_total_bytes=int(args.max_total_mb * 1_000_000),
        max_bytes_per_file=int(args.max_file_kb * 1_000),
    )

    report = run(cfg)
    print("\n=== CODEBASE REPORT ===\n")
    print(report)
