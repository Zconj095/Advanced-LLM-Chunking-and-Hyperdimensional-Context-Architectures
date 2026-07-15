# llm_speech_rate.py
# Concept: An LLM constrained/conditioned by a "speech listening rate".
# This is a toy, game-design-ready simulation: we treat "listening rate"
# as how fast the model ingests audio/time slices and therefore how often
# it "commits" tokens to output.

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple


@dataclass
class GenerationConfig:
    # Listening rate in "audio frames per second" (conceptual)
    listening_rate_hz: float = 12.0

    # How many audio frames exist in the environment (total duration is frames / rate)
    total_audio_frames: int = 240

    # Tokenization granularity: tokens per "commit event"
    tokens_per_commit: int = 3

    # Base probability of outputting a token per commit event (toy model)
    base_commit_prob: float = 0.7

    # Randomness level for commit decisions
    temperature: float = 0.6

    # If True, listening rate can affect "context efficiency"
    use_context_efficiency: bool = True


def softplus(x: float) -> float:
    return math.log1p(math.exp(x))


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


@dataclass
class Event:
    t_sec: float
    audio_frame: int
    committed_tokens: List[str]
    committed_count: int
    commit_probability: float


class ToyLLMSpeechRateSimulator:
    """
    A minimal simulation of "LLM speech listening rate":
    - Audio arrives as frames.
    - The "model" only commits output when enough listening time accumulates.
    - Listening rate changes how quickly commits can occur.
    - We also model a mild "context efficiency" improvement with higher listening rate.

    Output tokens are placeholders; the point is the control mechanism.
    """

    def __init__(self, config: GenerationConfig, seed: int = 42):
        self.cfg = config
        self.rng = random.Random(seed)

        # A tiny "vocab" to show output composition.
        self.vocab = [
            "I", "hear", "your", "signal", "and", "compose", "meaning", "from",
            "time", "slices", "into", "intent", "with", "care", "and", "precision"
        ]

        self.events: List[Event] = []

    def _context_efficiency(self, listening_rate_hz: float) -> float:
        """
        Toy function: higher listening rate -> more efficient aggregation,
        but with diminishing returns.
        """
        # Scale around a nominal rate.
        x = (listening_rate_hz - 10.0) / 10.0
        # Softplus ensures positivity, then saturate.
        eff = softplus(x) / 2.0
        return clamp(eff, 0.0, 1.0)

    def _commit_probability(self, frame_idx: int) -> float:
        """
        Probability of committing output at this frame.
        Listening rate influences this probability (conceptually: faster listening
        captures more stable context, enabling more confident incremental output).
        """
        # Convert frame index to "time"
        t_sec = frame_idx / max(1e-9, self.cfg.listening_rate_hz)

        # Context efficiency (optional)
        if self.cfg.use_context_efficiency:
            eff = self._context_efficiency(self.cfg.listening_rate_hz)
        else:
            eff = 0.5

        # Toy: early in the stream is less certain, later stabilizes.
        # "stabilization" horizon is tied to listening rate (faster rates stabilize sooner).
        horizon = 4.0 + (10.0 / max(1e-9, self.cfg.listening_rate_hz))
        early_penalty = math.exp(-t_sec / horizon)

        # Temperature affects randomness; higher temperature reduces commitment sharpness.
        # We'll interpret it by inflating noise via a logistic input divisor.
        temp = max(1e-6, self.cfg.temperature)

        # Base commit tendency + context efficiency - early uncertainty
        raw = (self.cfg.base_commit_prob + 0.25 * eff) - 0.25 * early_penalty

        # Convert to probability via sigmoid with temperature scaling
        p = sigmoid(raw / temp)

        # Bound p for sanity
        return clamp(p, 0.0, 1.0)

    def _sample_tokens(self, k: int) -> List[str]:
        return [self.rng.choice(self.vocab) for _ in range(k)]

    def run(self) -> Dict[str, object]:
        """
        Returns:
            {
              "config": ...,
              "timeline": [Event, ...],
              "output_text": str,
              "summary": {...}
            }
        """
        self.events.clear()

        output_tokens: List[str] = []
        frames = self.cfg.total_audio_frames

        # "Commit schedule":
        # At a fixed listening rate, we commit every N frames depending on rate.
        # Higher rate -> more frequent commits (smaller interval).
        # Interval is clamped to avoid extremes.
        interval_frames = clamp(int(round(60.0 / max(1e-9, self.cfg.listening_rate_hz))), 2, 50)

        for frame_idx in range(frames):
            if frame_idx % interval_frames != 0:
                continue

            p = self._commit_probability(frame_idx)
            if self.rng.random() < p:
                k = self.cfg.tokens_per_commit
                new_tokens = self._sample_tokens(k)
                output_tokens.extend(new_tokens)

                t_sec = frame_idx / max(1e-9, self.cfg.listening_rate_hz)
                self.events.append(
                    Event(
                        t_sec=t_sec,
                        audio_frame=frame_idx,
                        committed_tokens=new_tokens,
                        committed_count=k,
                        commit_probability=p,
                    )
                )

        output_text = " ".join(output_tokens).strip()
        total_commits = len(self.events)
        total_tokens = len(output_tokens)

        summary = {
            "interval_frames": interval_frames,
            "total_frames": frames,
            "total_commits": total_commits,
            "total_tokens": total_tokens,
            "approx_duration_sec": frames / max(1e-9, self.cfg.listening_rate_hz),
            "avg_commit_prob": (sum(e.commit_probability for e in self.events) / total_commits)
            if total_commits > 0 else 0.0,
        }

        return {
            "config": self.cfg,
            "timeline": self.events,
            "output_text": output_text,
            "summary": summary,
        }


def demo() -> None:
    # Compare different listening rates.
    for rate in [6.0, 10.0, 14.0, 20.0]:
        cfg = GenerationConfig(
            listening_rate_hz=rate,
            total_audio_frames=240,
            tokens_per_commit=3,
            base_commit_prob=0.68,
            temperature=0.65,
        )
        sim = ToyLLMSpeechRateSimulator(cfg, seed=7)
        result = sim.run()

        print("=" * 80)
        print(f"Listening rate: {rate:.1f} Hz")
        print("Summary:", result["summary"])
        print("Output sample:", result["output_text"][:140], "..." if len(result["output_text"]) > 140 else "")


if __name__ == "__main__":
    demo()
