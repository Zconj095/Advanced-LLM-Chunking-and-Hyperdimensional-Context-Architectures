# llm_speech_synthesis.py
"""
Concept: an LLM-like text generator that is coupled with speech synthesis
to realize vocal patterns (prosody control) from the generated text.

This is a *game-design-friendly* “quantum-ish” architecture:
- The "LLM" here is an interchangeable module (rule-based stub by default).
- A "VocalPattern" describes how to shape speech parameters over time.
- A "ProsodyPlanner" converts text features into synthesis parameters.
- A "SpeechEngine" renders audio.

Requirements:
  pip install pyttsx3
(Optional):
  pip install numpy
"""

from __future__ import annotations

import re
import time
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

try:
    import numpy as np  # optional, for richer pattern math
except Exception:
    np = None

import pyttsx3


# -----------------------------
# Quantum-ish utilities (for game logic)
# -----------------------------

def softsign(x: float) -> float:
    return x / (1.0 + abs(x))


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def tokenize_words(text: str) -> List[str]:
    return re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", text)


# -----------------------------
# Vocal pattern model
# -----------------------------

@dataclass
class VocalPattern:
    """
    A vocal pattern is a compact set of targets that shape prosody.
    Designed to be mapped onto TTS parameters.
    """
    mood: float = 0.0         # -1 calm/soft .. +1 excited/bright
    intensity: float = 0.5   # 0..1
    pace: float = 0.5        # 0..1
    breathiness: float = 0.2 # affects pauses/segmentation heuristically
    warmth: float = 0.5      # affects articulation heuristics


class ProsodyPlanner:
    """
    Converts text to prosody "control curves".
    Since classic TTS engines (like pyttsx3) don't expose full SSML,
    we approximate using: rate, pause segmentation, and punctuation rules.
    """

    def __init__(self, base_rate: int = 175):
        self.base_rate = base_rate

    def _estimate_features(self, text: str) -> Dict[str, float]:
        # Lightweight text feature extraction
        words = tokenize_words(text)
        alnum = [w for w in words if re.match(r"^[A-Za-z0-9']+$", w)]
        length = len(alnum) if alnum else 1

        # punctuation density
        punct = sum(1 for w in words if re.match(r"^[\.\,\!\?\:;]+$", w))
        punct_density = punct / length

        # sentence splits
        sentence_marks = re.findall(r"[\.\!\?]+", text)
        sentence_count = max(1, len(sentence_marks))

        # emphasis heuristic: exclamation/question increases intensity
        exclam = text.count("!")
        ques = text.count("?")
        emphasis = (exclam + ques) / sentence_count

        # long-word tendency
        long_word = sum(1 for w in alnum if len(w) >= 7) / length

        return {
            "length": float(length),
            "punct_density": float(punct_density),
            "emphasis": float(emphasis),
            "long_word": float(long_word),
            "sentence_count": float(sentence_count),
        }

    def plan_segments(
        self,
        text: str,
        pattern: VocalPattern
    ) -> List[Tuple[str, Dict[str, float]]]:
        """
        Split text into segments with parameter suggestions for each segment.
        """
        # Segment by punctuation while keeping delimiter.
        # This is heuristic and works well for game audio loops.
        parts = re.split(r"([\.!\?])", text)
        segments = []
        buffer = ""

        for i in range(0, len(parts), 2):
            chunk = parts[i].strip()
            punct = parts[i + 1].strip() if i + 1 < len(parts) else ""
            if not chunk and not punct:
                continue
            buffer = f"{chunk}{punct}".strip()
            if buffer:
                segments.append(buffer)

        if not segments:
            segments = [text.strip()]

        # Compute features per segment
        planned = []
        for seg in segments:
            feats = self._estimate_features(seg)

            # Map pattern + text features to control variables.
            # We'll derive a target "rate" and a "pause" heuristic.
            mood = pattern.mood
            intensity = pattern.intensity
            pace = pattern.pace
            breath = pattern.breathiness
            warmth = pattern.warmth

            # rate target
            # - more intensity -> faster slightly
            # - more punctuation -> slightly slower for clarity
            # - long words -> slower for articulation
            rate_factor = (
                1.0
                + 0.35 * mood
                + 0.25 * (intensity - 0.5)
                + 0.25 * (pace - 0.5)
                - 0.15 * clamp(feats["punct_density"] * 2.0, 0.0, 1.0)
                - 0.10 * clamp(feats["long_word"] * 3.0, 0.0, 1.0)
            )

            rate = int(clamp(self.base_rate * rate_factor, 90, 260))

            # pause heuristic:
            # - breathiness adds extra micro-pauses
            # - question/exclamations adds a beat
            pause = 0.06 + 0.25 * clamp(breath, 0.0, 1.0)
            pause += 0.18 * clamp(feats["emphasis"], 0.0, 2.0)
            if seg.endswith("?"):
                pause += 0.12
            if seg.endswith("!"):
                pause += 0.08

            # pitch proxy:
            # pyttsx3 has limited pitch control depending on engine.
            # We'll keep it as a "conceptual" value for display and future SSML engines.
            pitch = 1.0 + 0.3 * softsign(mood) + 0.25 * (intensity - 0.5)

            # volume proxy:
            volume = 1.0 + 0.2 * (warmth - 0.5) + 0.15 * (intensity - 0.5)
            volume = clamp(volume, 0.6, 1.2)

            planned.append((seg, {"rate": float(rate), "pause": float(pause), "pitch_proxy": pitch, "volume_proxy": volume}))

        return planned


# -----------------------------
# LLM-like text generation stub
# -----------------------------

class SimpleLLM:
    """
    A minimal “LLM concept” stub:
    Replace this with a real LLM (OpenAI/Transformers) while keeping the same
    output-to-speech interface.
    """

    def __init__(self, style: str = "calm"):
        self.style = style

    def generate(self, prompt: str, max_tokens: int = 80) -> str:
        prompt = prompt.strip()
        if not prompt:
            prompt = "Speak."

        # Heuristic "style" responses
        if self.style == "rin":
            return f"Listen. {prompt} ... We'll shape it into something steady, then bright."
        if self.style == "leon":
            return f"Understood. {prompt} is a system. We compute the waveform of intent and release it."
        if self.style == "whisper":
            return f"{prompt} ... carefully. Let the words carry only what matters."
        if self.style == "excited":
            return f"{prompt}! Good. Now speak it louder, faster—like momentum turned to breath."
        # default:
        return f"{prompt} Let's proceed with clarity and rhythm."


# -----------------------------
# Speech Engine
# -----------------------------

class SpeechEngine:
    """
    pyttsx3 wrapper with parameter control.
    """
    def __init__(self, voice_index: Optional[int] = None):
        self.engine = pyttsx3.init()
        self._configure_voice(voice_index)

    def _configure_voice(self, voice_index: Optional[int]):
        voices = self.engine.getProperty("voices")
        if not voices:
            return
        if voice_index is None:
            return
        voice_index = int(clamp(voice_index, 0, len(voices) - 1))
        self.engine.setProperty("voice", voices[voice_index].id)

    def speak_segment(self, text: str, rate: int, volume: float = 1.0):
        # pyttsx3 uses "rate" and "volume" (0..1 typically)
        self.engine.setProperty("rate", int(rate))
        self.engine.setProperty("volume", float(clamp(volume, 0.0, 1.0)))
        self.engine.say(text)

    def run(self):
        self.engine.runAndWait()


# -----------------------------
# Orchestrator
# -----------------------------

class LLMWithVocalPatterns:
    """
    Orchestrates: prompt -> LLM text -> prosody plan -> speech synthesis.
    """

    def __init__(
        self,
        llm: Optional[SimpleLLM] = None,
        voice_index: Optional[int] = None,
        base_rate: int = 175
    ):
        self.llm = llm or SimpleLLM(style="leon")
        self.planner = ProsodyPlanner(base_rate=base_rate)
        self.speech = SpeechEngine(voice_index=voice_index)

    def speak(
        self,
        prompt: str,
        pattern: Optional[VocalPattern] = None,
        max_tokens: int = 80,
        show_plan: bool = True
    ) -> str:
        pattern = pattern or VocalPattern(mood=0.1, intensity=0.6, pace=0.55, breathiness=0.25, warmth=0.6)

        text = self.llm.generate(prompt, max_tokens=max_tokens)
        plan = self.planner.plan_segments(text, pattern)

        if show_plan:
            print("\n[LLM OUTPUT]")
            print(text)
            print("\n[PROSODY PLAN]")
            for seg, p in plan:
                print(f"- segment: {seg!r}")
                print(f"  rate={p['rate']:.0f}, pause={p['pause']:.2f}, pitch_proxy={p['pitch_proxy']:.2f}, volume_proxy={p['volume_proxy']:.2f}")

        # Render speech with pauses (heuristic).
        for seg, p in plan:
            # pyttsx3 volume range is 0..1; map our proxy
            volume = clamp(p["volume_proxy"], 0.0, 1.0)
            self.speech.speak_segment(seg, rate=int(p["rate"]), volume=volume)
            time.sleep(p["pause"])

        self.speech.run()
        return text


# -----------------------------
# Example usage
# -----------------------------

if __name__ == "__main__":
    app = LLMWithVocalPatterns(llm=SimpleLLM(style="rin"), voice_index=None)

    # Try different vocal patterns:
    patterns = [
        VocalPattern(mood=-0.6, intensity=0.35, pace=0.35, breathiness=0.45, warmth=0.55),  # calm/soft
        VocalPattern(mood=0.2, intensity=0.65, pace=0.55, breathiness=0.20, warmth=0.65),  # balanced
        VocalPattern(mood=0.9, intensity=0.85, pace=0.75, breathiness=0.15, warmth=0.75),  # bright/excited
    ]

    prompt = "Describe how the voice should sound for a decisive moment"

    for i, pat in enumerate(patterns, 1):
        print(f"\n=== Run {i} ===")
        app.speak(prompt, pattern=pat, max_tokens=80, show_plan=True)
        time.sleep(0.4)
