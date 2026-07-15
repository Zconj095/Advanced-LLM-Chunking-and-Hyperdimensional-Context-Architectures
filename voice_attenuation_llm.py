"""
voice_attenuation_llm.py

Concept: an LLM “speaks” with *vocal attenuation*—i.e., it controls how much
its output is “softened” along the time/frequency axis (or a proxy of it)
based on a controllable attenuation policy.

This is a simulation/concept file for game/interaction design:
- Produces text via a toy LLM-like generator
- Plans an attenuation envelope over frames (time)
- Applies that envelope to a synthetic “audio amplitude” signal
- Outputs debug artifacts (text + attenuation curves + waveform plot)

No external audio model is used; this is an engineering-friendly scaffold.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, List, Tuple, Optional

try:
    import numpy as np
    import matplotlib.pyplot as plt
except Exception:
    np = None
    plt = None


# ----------------------------
# Data structures
# ----------------------------

@dataclass
class Utterance:
    text: str
    duration_s: float               # total speaking time (simulated)
    sample_rate: int               # Hz
    frame_hz: int = 50             # frames per second for envelope planning


@dataclass
class AttenuationParams:
    # Base (0..1): how strong attenuation is. 0 => no attenuation.
    strength: float = 0.35

    # Shape controls:
    # - "soft" means gentle decay
    # - "sharp" means sudden dip at beginnings/ends
    # - "breathy" means periodic micro-dips
    style: str = "soft"

    # Optional: target spectral tilt proxy (conceptual)
    # Higher -> more attenuation for higher-frequency components (proxy).
    spectral_tilt: float = 0.25

    # Optional: reduce loudness near punctuation boundaries
    # (proxy for speaking style control).
    punctuation_sensitivity: float = 0.4


# ----------------------------
# Toy LLM (conceptual)
# ----------------------------

class ToyLLM:
    """
    Minimal “LLM-like” text generator to keep this file self-contained.
    Replace with your real model later.
    """
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def generate(self, prompt: str, max_tokens: int = 64) -> str:
        bank = [
            "I hear the room.",
            "Let it soften, just a little.",
            "We can be clear without being sharp.",
            "Breathe between the words.",
            "Your voice carries intent.",
            "Keep the edges rounded.",
            "Speak with care; attenuate the force.",
            "Now, let the sentence settle."
        ]
        # Heuristic: prompt length influences variety
        k = min(len(bank), max(1, len(prompt) % len(bank)))
        chosen = [bank[self.rng.randrange(len(bank))] for _ in range(k)]
        tail = " " + bank[self.rng.randrange(len(bank))]
        out = (prompt.strip() + " ").split()  # not used; purely conceptual
        return " ".join(chosen) + tail


# ----------------------------
# Attenuation policy
# ----------------------------

def _token_punctuation_weights(text: str) -> List[float]:
    """
    Create a per-character proxy of punctuation density.
    Higher near punctuation -> stronger attenuation dips.
    """
    punct = set(".,;:!?")
    weights = []
    for ch in text:
        if ch in punct:
            weights.append(1.0)
        else:
            weights.append(0.0)
    # Smooth a little via local averaging (conceptual)
    if np is not None:
        a = np.array(weights, dtype=float)
        kernel = np.ones(9) / 9.0
        b = np.convolve(a, kernel, mode="same")
        # Normalize to [0,1]
        if b.max() > 1e-9:
            b = b / b.max()
        return b.tolist()
    # Fallback (no numpy)
    return weights


def attenuation_envelope(
    utt: Utterance,
    params: AttenuationParams,
    text: str,
) -> Tuple[List[float], List[float]]:
    """
    Returns:
      (times, amp_envelope) where envelope is a multiplicative loudness factor [0..1].

    Concept:
    - An envelope that starts slightly down, may dip at punctuation, then relaxes.
    - “strength” controls how deep the dips are.
    - “style” selects different parametric shapes.
    """
    n_frames = max(2, int(utt.duration_s * utt.frame_hz))
    times = [i / utt.frame_hz for i in range(n_frames)]

    punct_w = _token_punctuation_weights(text)
    # Map punctuation weights onto time frames by proportional length
    # (proxy: characters -> time)
    char_count = max(1, len(text))
    def punct_at_frame(i: int) -> float:
        char_idx = int((i / max(1, n_frames - 1)) * (char_count - 1))
        return punct_w[min(char_idx, len(punct_w) - 1)]

    amp = []
    for i, t in enumerate(times):
        # Base attenuation shape over time
        # Use smooth curves without harsh audio DSP complexity.
        if params.style == "soft":
            # Gentle "soften" toward mid, slightly less near end.
            base = 0.85 - 0.15 * math.cos(math.pi * (t / max(1e-9, utt.duration_s)))
        elif params.style == "sharp":
            # Dips near start/end
            x = t / max(1e-9, utt.duration_s)
            base = 0.9 - 0.25 * (math.exp(-((x - 0.0) / 0.12) ** 2) + math.exp(-((x - 1.0) / 0.12) ** 2))
        elif params.style == "breathy":
            # Periodic micro-dips (breathiness)
            x = t / max(1e-9, utt.duration_s)
            micro = 0.08 * math.sin(2 * math.pi * 4.0 * x) + 0.06 * math.sin(2 * math.pi * 7.0 * x)
            base = 0.86 + micro
        else:
            base = 0.88

        # Punctuation-driven dips
        p = punct_at_frame(i)  # 0..1
        punct_dip = params.punctuation_sensitivity * p

        # Strength converts dips into final multiplicative attenuation factor.
        # Final envelope should remain within [0.05..1.0]
        env = 1.0 - params.strength * (1.0 - base) - params.strength * punct_dip
        env = max(0.05, min(1.0, env))

        amp.append(env)

    return times, amp


# ----------------------------
# Audio signal simulation
# ----------------------------

def simulate_vocal_attenuated_audio(
    utt: Utterance,
    params: AttenuationParams,
    text: str,
    carrier_hz: float = 180.0,
    vowel_hz_mod: float = 4.0,
    noise_floor: float = 0.01,
) -> Tuple["np.ndarray", "np.ndarray"]:
    """
    Produces a synthetic waveform:
      raw: base amplitude * (carrier + mild modulation) + noise
      att: same waveform scaled by attenuation envelope over time

    This is a concept scaffold for “LLM vocal attenuation”.
    """
    if np is None:
        raise RuntimeError("numpy/matplotlib not available. Install numpy for waveform simulation.")

    n = int(utt.duration_s * utt.sample_rate)
    t = np.arange(n) / utt.sample_rate

    # Base amplitude envelope (speech-ish): slightly decaying energy
    base_amp = np.exp(-t / max(utt.duration_s * 1.2, 1e-9)) * 0.9 + 0.1

    # Mild periodic modulation (proxy for prosody)
    mod = 0.6 * np.sin(2 * np.pi * vowel_hz_mod * t) + 0.4
    carrier = np.sin(2 * np.pi * carrier_hz * t) + 0.25 * np.sin(2 * np.pi * (carrier_hz * 2.01) * t)

    raw = base_amp * mod * carrier + noise_floor * np.random.randn(n)

    # Build attenuation envelope at sample resolution by interpolating frame envelope
    _, frame_env = attenuation_envelope(utt, params, text)
    frame_times = np.linspace(0.0, utt.duration_s, len(frame_env))
    sample_env = np.interp(t, frame_times, np.array(frame_env, dtype=float))

    # Spectral tilt is conceptual here; we approximate with a slight extra attenuation
    # of higher-frequency components by making it a proxy: reduce envelope a bit more
    # when modulation suggests "brighter" moments.
    # (This keeps it simple while still reflecting "vocal attenuation" intent.)
    if params.spectral_tilt > 1e-6:
        brightness_proxy = np.clip((np.abs(np.sin(2 * np.pi * 6.0 * t)) ** 1.2), 0, 1)
        sample_env = sample_env * (1.0 - params.spectral_tilt * 0.15 * brightness_proxy)

    att = raw * sample_env
    return raw, att


# ----------------------------
# Orchestrator
# ----------------------------

def speak_with_attenuation(
    prompt: str,
    llm: Optional[ToyLLM] = None,
    attenuation: AttenuationParams = AttenuationParams(),
    duration_s: float = 3.0,
    sample_rate: int = 22050,
    seed: int = 0,
    plot: bool = True
) -> dict:
    """
    Returns a dict with:
      - text
      - utterance spec
      - attenuation envelope
      - waveforms (raw/attenuated) if numpy available
    """
    llm = llm or ToyLLM(seed=seed)
    text = llm.generate(prompt, max_tokens=64)

    utt = Utterance(text=text, duration_s=duration_s, sample_rate=sample_rate)
    times, env = attenuation_envelope(utt, attenuation, text)

    out = {
        "prompt": prompt,
        "text": text,
        "utterance": utt,
        "envelope": {"times_s": times, "amplitude_factor": env},
        "params": attenuation,
    }

    if np is not None:
        raw, att = simulate_vocal_attenuated_audio(utt, attenuation, text)
        out["waveforms"] = {"raw": raw, "attenuated": att}

        if plot and plt is not None:
            plt.figure(figsize=(10, 4))
            plt.plot(times, env, label="attenuation envelope", color="crimson")
            plt.ylim(0, 1.05)
            plt.xlabel("Time (s)")
            plt.ylabel("Amplitude factor")
            plt.title("Vocal Attenuation Envelope (Concept)")
            plt.legend()
            plt.tight_layout()

            # Short waveform glimpse
            k = min(len(att), int(0.25 * sample_rate))
            plt.figure(figsize=(10, 3.5))
            plt.plot(np.arange(k) / sample_rate, att[:k], label="attenuated waveform", color="navy")
            plt.xlabel("Time (s)")
            plt.ylabel("Amplitude")
            plt.title("Attenuated Audio (first 0.25s, synthetic)")
            plt.legend()
            plt.tight_layout()

            plt.show()
    else:
        out["waveforms"] = None
        if plot:
            print("numpy/matplotlib not available; skipping plots.")

    return out


# ----------------------------
# Example run
# ----------------------------

if __name__ == "__main__":
    result = speak_with_attenuation(
        prompt="Say this gently and let punctuation fade, not cut.",
        attenuation=AttenuationParams(strength=0.45, style="soft", spectral_tilt=0.3, punctuation_sensitivity=0.6),
        duration_s=3.5,
        seed=7,
        plot=True
    )

    print("\n--- Generated Text ---")
    print(result["text"])
    print("\n--- Envelope Sample ---")
    env = result["envelope"]["amplitude_factor"]
    print(f"min={min(env):.3f}, max={max(env):.3f}, frames={len(env)}")
