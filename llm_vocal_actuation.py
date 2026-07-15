# llm_vocal_actuation.py
# Concept: an LLM "speaks" by translating its generated text into vocal-actuation
# parameters (breath, pitch, loudness, timing) and then into audio control signals.
#
# This is a game/AI design friendly scaffold: it does NOT synthesize real audio
# with an actual vocoder by default; it produces a structured "actuation plan"
# you can plug into a TTS engine, embedded DSP, or a simulation.

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import math
import time
import re
import random


# ----------------------------
# Utilities: simple token-ish units
# ----------------------------

_WORD_RE = re.compile(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9']+")


def tokenize_for_speech(text: str) -> List[str]:
    """
    Lightweight tokenization for prosody mapping.
    For a real system, replace with phonemizer + alignment.
    """
    return _WORD_RE.findall(text.strip())


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def softsign(x: float) -> float:
    return x / (1.0 + abs(x))


# ----------------------------
# Data model
# ----------------------------

@dataclass
class Actuation:
    """
    A single "speech frame" control packet.
    You can map these to:
      - a TTS vocoder control interface
      - a robot/animatronic vocal tract simulator
      - a game audio middleware parameter set
    """
    t_start: float                # seconds
    t_end: float                  # seconds
    syllable: str                 # unit label
    phoneme_hint: str             # optional
    breath: float                 # 0..1
    pitch_hz: float               # fundamental frequency
    loudness_db: float           # perceived loudness
    duration: float               # seconds
    articulation: float           # 0..1 (consonant intensity proxy)
    vibrato: float               # 0..1
    voice_type: str               # "modal", "breathy", etc. (conceptual)


@dataclass
class SpeechPlan:
    """
    A full actuation plan derived from the LLM's generated text.
    """
    text: str
    actuation_frames: List[Actuation]
    meta: Dict[str, float]


# ----------------------------
# Core Concept: LLM -> Vocal Actuation Planner
# ----------------------------

class LLMVocalActuationPlanner:
    """
    Concept module:
    - Takes text produced by an LLM (or any generator)
    - Produces a "vocal actuation plan" that encodes prosody and articulation
    - Uses lightweight heuristics for a controllable, game-friendly prototype.

    In production:
    - Replace heuristics with phoneme alignment + learned prosody model
    - Optionally condition on emotional state, character voice, and context
    """

    def __init__(
        self,
        *,
        base_pitch_hz: float = 150.0,
        pitch_range_hz: float = 110.0,
        base_loudness_db: float = -10.0,
        loudness_range_db: float = 18.0,
        wpm: float = 155.0,               # words per minute
        fps: float = 60.0,                # how many control frames to emit per second
        seed: Optional[int] = None
    ):
        self.base_pitch_hz = base_pitch_hz
        self.pitch_range_hz = pitch_range_hz
        self.base_loudness_db = base_loudness_db
        self.loudness_range_db = loudness_range_db
        self.wpm = wpm
        self.fps = fps
        self.rng = random.Random(seed)

    # ---- Prosody heuristics (placeholder for a learned model) ----

    def _infer_emphasis(self, token: str) -> float:
        """
        Returns a rough emphasis score in [0,1].
        Higher for punctuation, capitalization, longer tokens.
        """
        if token in {".", "!", "?"}:
            return 1.0
        if token in {",", ";", ":"}:
            return 0.6
        if token.isupper() and any(c.isalpha() for c in token):
            return 0.85
        if len(token) >= 7:
            return 0.7
        if len(token) <= 2 and token.isalpha():
            return 0.3
        return 0.5

    def _infer_voice_quality(self, token: str, global_tension: float) -> Tuple[str, float]:
        """
        Decide "voice type" and vibrato/breathiness proxy.
        """
        # Very rough, but tunable for game feel.
        breathiness = clamp(0.2 + 0.6 * global_tension + 0.2 * (token.endswith("...") if token else 0), 0, 1)

        # If heavy punctuation: slightly more "breathy" or "pressed"
        if token in {",", ";", ":"}:
            breathiness = clamp(breathiness + 0.15, 0, 1)
        if token in {".", "!", "?"}:
            breathiness = clamp(breathiness - 0.05, 0, 1)

        # Choose a conceptual voice type.
        if breathiness > 0.65:
            voice_type = "breathy"
        elif breathiness < 0.35:
            voice_type = "modal_strong"
        else:
            voice_type = "modal"
        return voice_type, breathiness

    def _estimate_tempo_seconds(self, text: str) -> float:
        words = [w for w in tokenize_for_speech(text) if w.isalnum() or (w[:-1].isalnum() if w else False)]
        word_count = max(1, len(words))
        minutes = word_count / max(10.0, self.wpm)
        return minutes * 60.0

    def _token_to_syllable_units(self, tokens: List[str]) -> List[str]:
        """
        Converts tokens into smaller "syllable-like" units for actuation frames.
        This is NOT real phonemization; it’s a control-friendly proxy.
        """
        units: List[str] = []
        for tok in tokens:
            if tok.strip() == "":
                continue
            if tok in {".", "!", "?", ",", ";", ":"}:
                # punctuation becomes a short unit
                units.append(tok)
                continue

            # Proxy syllable splitting by vowel groups
            # (simple and not linguistically perfect; good for demonstration)
            vowels = "aeiouAEIOU"
            groups = re.findall(rf"[{vowels}]+", tok)
            if not groups:
                # fallback: 1 unit per token
                units.append(tok)
            else:
                # number of "syllables" ~ number of vowel groups
                k = len(groups)
                # split roughly
                if k == 1:
                    units.append(tok)
                else:
                    # chunk token into k parts
                    chunk_size = max(1, math.ceil(len(tok) / k))
                    for i in range(0, len(tok), chunk_size):
                        units.append(tok[i:i+chunk_size])
        return units

    # ---- Public API ----

    def plan(self, text: str, *, global_tension: float = 0.35) -> SpeechPlan:
        """
        Create a vocal actuation plan from generated text.
        """
        tokens = tokenize_for_speech(text)
        syll_units = self._token_to_syllable_units(tokens)

        total_seconds = self._estimate_tempo_seconds(text)
        if total_seconds < 0.25:
            total_seconds = 0.25

        frames_count = max(5, int(total_seconds * self.fps))
        dt = total_seconds / frames_count

        # Distribute syllable units across frames.
        # Each syllable gets ~equal frame slices, but we also add emphasis where needed.
        emphasis_per_unit = [self._infer_emphasis(u) for u in syll_units]

        # Map unit indices to frame indices.
        # We'll progress through units as time advances.
        unit_cursor = 0
        unit_count = max(1, len(syll_units))

        actuation_frames: List[Actuation] = []

        # Simple global motion: slight pitch drift to mimic natural variance.
        pitch_drift = self.rng.uniform(-0.25, 0.25) * self.pitch_range_hz

        for fi in range(frames_count):
            t0 = fi * dt
            t1 = (fi + 1) * dt

            # Which unit are we currently in?
            # This is a proxy mapping; a real system would do alignment.
            frac = fi / max(1, frames_count - 1)
            unit_cursor = min(unit_count - 1, int(frac * unit_count))
            unit = syll_units[unit_cursor]
            emph = emphasis_per_unit[unit_cursor]

            # Prosody targets
            # Pitch: emphasize -> higher contour
            pitch = self.base_pitch_hz + pitch_drift * math.sin(2 * math.pi * frac) + self.pitch_range_hz * (0.15 + 0.85 * emph)
            pitch = clamp(pitch, 70.0, 330.0)

            # Loudness: punctuation and emphasis -> louder
            loud = self.base_loudness_db + self.loudness_range_db * (0.10 + 0.90 * emph)
            loud = clamp(loud, -45.0, 0.0)

            # Breath: tension controls air; emphasis gates
            voice_type, breathiness = self._infer_voice_quality(unit, global_tension)
            breath = clamp(0.15 + 0.75 * breathiness + 0.10 * (emph - 0.5), 0, 1)

            # Articulation: consonant-ish units -> more articulation
            # Proxy: higher for short units and punctuation
            articulation = clamp(0.25 + 0.55 * (0.6 if unit in {",", ".", "!", "?"} else 0.0) + 0.25 * (1.0 / (1.0 + len(unit))), 0, 1)

            # Vibrato: more natural near stressed/emphatic points, less at low tension
            vibrato = clamp(0.05 + 0.65 * softsign(global_tension - 0.2) + 0.30 * emph, 0, 1)

            # Duration: dt (could be varied in advanced planner)
            duration = dt

            # phoneme hint: conceptual
            phoneme_hint = "?" if unit in {".", "!", "?", ",", ";", ":"} else ("open" if any(v in unit.lower() for v in "aeiou") else "close")

            actuation_frames.append(
                Actuation(
                    t_start=t0,
                    t_end=t1,
                    syllable=unit,
                    phoneme_hint=phoneme_hint,
                    breath=breath,
                    pitch_hz=pitch,
                    loudness_db=loud,
                    duration=duration,
                    articulation=articulation,
                    vibrato=vibrato,
                    voice_type=voice_type,
                )
            )

        meta = {
            "total_seconds": total_seconds,
            "frames_count": float(frames_count),
            "global_tension": global_tension,
        }
        return SpeechPlan(text=text, actuation_frames=actuation_frames, meta=meta)


# ----------------------------
# Optional: Actuation "Driver"
# ----------------------------

class ActuationDriver:
    """
    A conceptual runtime that consumes SpeechPlan frames.
    In a real integration:
      - send frames to a vocoder / TTS control API
      - update robot actuators
      - drive animation blendshapes/audio middleware
    """

    def __init__(self, realtime: bool = False):
        self.realtime = realtime

    def play(self, plan: SpeechPlan) -> List[Dict]:
        """
        "Executes" the plan and returns a log of control packets.
        """
        log: List[Dict] = []
        start_wall = time.time()

        for i, frame in enumerate(plan.actuation_frames):
            packet = {
                "i": i,
                "t_start": frame.t_start,
                "t_end": frame.t_end,
                "syllable": frame.syllable,
                "phoneme_hint": frame.phoneme_hint,
                "breath": frame.breath,
                "pitch_hz": frame.pitch_hz,
                "loudness_db": frame.loudness_db,
                "articulation": frame.articulation,
                "vibrato": frame.vibrato,
                "voice_type": frame.voice_type,
            }
            log.append(packet)

            if self.realtime:
                target = start_wall + frame.t_end
                now = time.time()
                sleep_for = max(0.0, target - now)
                if sleep_for > 0:
                    time.sleep(sleep_for)

        return log


# ----------------------------
# Example usage
# ----------------------------

def demo():
    text = "Hello, traveler. Your voice will shape the air into meaning!"
    planner = LLMVocalActuationPlanner(fps=48, wpm=165, seed=7)
    plan = planner.plan(text, global_tension=0.42)

    driver = ActuationDriver(realtime=False)
    log = driver.play(plan)

    # Print a small excerpt
    print("TEXT:", plan.text)
    print("META:", plan.meta)
    print("\nFirst 8 actuation packets:")
    for pkt in log[:8]:
        print({k: pkt[k] for k in ["i", "t_start", "t_end", "syllable", "pitch_hz", "loudness_db", "breath", "articulation", "vibrato"]})


if __name__ == "__main__":
    demo()
