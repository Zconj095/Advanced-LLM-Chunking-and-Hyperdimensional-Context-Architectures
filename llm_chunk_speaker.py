# llm_chunk_speaker.py
# Concept: an LLM-like processor that ingests *spoken words over time*,
# segments (chunks) them, and emits incremental “spoken” outputs.
#
# This is a simulation of a streaming speech-to-LLM chunker:
# - It buffers incoming words.
# - It chunks based on punctuation likelihood (EOS), pauses, length, and confidence.
# - It “speaks” the chunk by yielding tokens at a controlled rate.
#
# No external services required.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Iterator, List, Optional, Tuple
import time
import math


# -----------------------------
# Data model
# -----------------------------

@dataclass
class WordEvent:
    """
    A single observed word at a time.
    pause_s: how long the speaker paused *after* this word (simulates prosody)
    """
    word: str
    t: float
    pause_s: float = 0.0
    # Optional confidence from upstream ASR/word predictor.
    confidence: float = 0.95


@dataclass
class Chunk:
    text: str
    start_t: float
    end_t: float
    words: List[WordEvent] = field(default_factory=list)

    @property
    def length(self) -> int:
        return len(self.words)

    def __str__(self) -> str:
        return self.text


# -----------------------------
# Chunking heuristics
# -----------------------------

class SpeakerChunker:
    """
    Streaming chunker for "multiple spoken words while speaking".

    Chunk boundaries are chosen using:
    - pause triggers (end-of-phrase)
    - target chunk length (avoid too long/too short)
    - punctuation proxies via special words (e.g., "period", "comma", "question")
    - confidence (if low confidence, we may finalize earlier to reduce hallucination)
    """

    EOS_WORDS = {"period", "comma", "question", "exclamation"}

    def __init__(
        self,
        target_chunk_words: int = 18,
        min_chunk_words: int = 6,
        max_chunk_words: int = 32,
        pause_end_s: float = 0.55,     # pause that likely means end-of-phrase
        pause_soft_s: float = 0.28,   # soft pause encourages a split
        low_conf_cutoff: float = 0.72,
    ):
        self.target = target_chunk_words
        self.min_words = min_chunk_words
        self.max_words = max_chunk_words
        self.pause_end_s = pause_end_s
        self.pause_soft_s = pause_soft_s
        self.low_conf_cutoff = low_conf_cutoff

    @staticmethod
    def _normalize_word(w: str) -> str:
        # Minimal normalization for joining.
        w = w.strip()
        if not w:
            return ""
        # You can expand this: handle contractions, punctuation, etc.
        return w

    def _join_words(self, events: List[WordEvent]) -> str:
        parts: List[str] = []
        for ev in events:
            w = self._normalize_word(ev.word)
            if not w:
                continue
            # If you want punctuation tokens handling, customize here.
            if w in {"period", "comma", "question", "exclamation"}:
                # convert spoken punctuation into symbols (simple proxy)
                symbol = {"period": ".", "comma": ",", "question": "?", "exclamation": "!"}[w]
                if parts:
                    parts[-1] = parts[-1] + symbol
                continue
            parts.append(w)
        # Simple join:
        text = ""
        for p in parts:
            if not text:
                text = p
            else:
                # naive: avoid double spaces; punctuation already appended to previous word
                if p[:1] in ".,?!;:":
                    text += " " + p
                else:
                    text += " " + p
        return text.strip()

    def should_split(self, buffer: List[WordEvent]) -> bool:
        if not buffer:
            return False

        last = buffer[-1]
        n = len(buffer)

        # Hard cap: never let chunk grow too large.
        if n >= self.max_words:
            return True

        # If buffer too small, avoid splitting on weak signals.
        if n < self.min_words:
            # But still allow strong end signals.
            if last.pause_s >= self.pause_end_s:
                return True
            if last.confidence < self.low_conf_cutoff:
                return True
            return False

        # Strong end-of-phrase trigger.
        if last.pause_s >= self.pause_end_s:
            return True

        # Soft pause encourages splitting near target size.
        if last.pause_s >= self.pause_soft_s and n >= math.floor(self.target * 0.75):
            return True

        # Spoken punctuation tokens split aggressively.
        if self._normalize_word(last.word).lower() in self.EOS_WORDS:
            return True

        # If confidence is very low, finalize earlier.
        if last.confidence < self.low_conf_cutoff and n >= self.min_words:
            return True

        # Near target length, finalize to keep streaming cadence.
        if n >= self.target and last.pause_s >= 0.12:
            return True

        return False

    def push_word(self, events: Iterable[WordEvent]) -> Iterator[Chunk]:
        """
        Consume word events and yield chunks as soon as boundaries are detected.
        """
        buffer: List[WordEvent] = []
        start_t: Optional[float] = None

        for ev in events:
            w = self._normalize_word(ev.word)
            if not w:
                continue

            if start_t is None:
                start_t = ev.t

            # Append
            buffer.append(ev)

            # Decide to split
            if self.should_split(buffer):
                end_t = buffer[-1].t
                chunk = Chunk(
                    text=self._join_words(buffer),
                    start_t=start_t if start_t is not None else buffer[0].t,
                    end_t=end_t,
                    words=buffer[:],
                )
                yield chunk
                buffer.clear()
                start_t = None

        # Flush remaining buffer
        if buffer:
            chunk = Chunk(
                text=self._join_words(buffer),
                start_t=start_t if start_t is not None else buffer[0].t,
                end_t=buffer[-1].t,
                words=buffer[:],
            )
            yield chunk


# -----------------------------
# "Speaking" simulation
# -----------------------------

class ChunkSpeaker:
    """
    Simulates an LLM emitting tokens word-by-word (or char-by-char) with timing.
    For game/UI design, you can map "token latency" to typewriter speed.
    """

    def __init__(self, chars_per_second: float = 18.0, jitter: float = 0.08):
        self.cps = max(1e-6, chars_per_second)
        self.jitter = jitter

    def speak(self, chunk: Chunk) -> Iterator[Tuple[str, float]]:
        """
        Yields (increment, delay_s). In a real system, you'd sleep(delay_s).
        """
        text = chunk.text
        if not text:
            return

        # Simple emission: char-by-char
        # You could also emit by word or by a tokenization function.
        for ch in text:
            delay = (1.0 / self.cps) * (1.0 + (self.jitter * (0.5 - 0.5)))
            # Keep delay stable but structure is there for future jitter
            yield ch, delay


# -----------------------------
# Demo runner
# -----------------------------

def demo_stream_words() -> List[WordEvent]:
    """
    Example spoken stream. You can replace this with real ASR events.
    """
    now = time.time()
    seq = [
        ("I", 0.05, 0.0, 0.97),
        ("want", 0.10, 0.0, 0.94),
        ("to", 0.15, 0.0, 0.95),
        ("build", 0.22, 0.05, 0.93),
        ("a", 0.28, 0.02, 0.96),
        ("quantum", 0.34, 0.04, 0.91),
        ("chunker", 0.40, 0.18, 0.88),
        ("that", 0.48, 0.00, 0.90),
        ("splits", 0.55, 0.05, 0.89),
        ("when", 0.62, 0.06, 0.92),
        ("there's", 0.70, 0.10, 0.90),
        ("a", 0.78, 0.09, 0.95),
        ("pause", 0.86, 0.62, 0.93),   # strong pause -> split
        ("then", 0.95, 0.04, 0.96),
        ("keeps", 1.02, 0.03, 0.90),
        ("streaming", 1.10, 0.07, 0.91),
        ("smoothly", 1.18, 0.08, 0.92),
        ("with", 1.25, 0.05, 0.93),
        ("stable", 1.33, 0.05, 0.91),
        ("latency", 1.42, 0.12, 0.90),
        ("period", 1.50, 0.00, 0.86),  # punctuation proxy token
    ]
    t0 = now
    out: List[WordEvent] = []
    t = t0
    for w, dt, pause, conf in seq:
        t += dt
        out.append(WordEvent(word=w, t=t, pause_s=pause, confidence=conf))
    return out


def run_demo(live_speak: bool = False) -> None:
    events = demo_stream_words()
    chunker = SpeakerChunker(
        target_chunk_words=10,
        min_chunk_words=5,
        max_chunk_words=18,
        pause_end_s=0.55,
        pause_soft_s=0.25,
        low_conf_cutoff=0.72,
    )
    speaker = ChunkSpeaker(chars_per_second=28.0)

    print("=== Streaming chunking ===")
    chunks = list(chunker.push_word(events))
    for i, ch in enumerate(chunks, 1):
        print(f"\n[Chunk {i}] ({ch.start_t:.2f} -> {ch.end_t:.2f}) : {ch.text}")

        if live_speak:
            buf = []
            for inc, delay in speaker.speak(ch):
                buf.append(inc)
                print("".join(buf), end="\r", flush=True)
                time.sleep(delay)
            print("".join(buf))


if __name__ == "__main__":
    run_demo(live_speak=False)
