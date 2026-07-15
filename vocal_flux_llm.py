"""
vocal_flux_llm.py

Conceptual model (game/AI-design friendly) of an LLM "using vocal flux"
and how it differs from "vocal intermittence".

This file is intentionally *framework-like*: it models the *control logic*
and *signal processing intuition* behind two different vocalization regimes.

- Vocal Flux: continuous, state-dependent, spectrally-smoothed emission.
  Think: the "voice" follows an evolving latent control signal, with
  momentum and uncertainty shaping the formants/timing continuously.

- Vocal Intermittence: bursty, threshold-triggered emissions.
  Think: voice turns on/off according to discrete decisions (gates),
  producing staccato output with less spectral/temporal smoothing.

No magical feel: everything is built as signal + state-space + gating logic.

Usage:
  python vocal_flux_llm.py

Outputs:
  - Example "vocal traces" for flux vs intermittence
  - Simple quantitative comparisons (smoothness, duty cycle, entropy proxy)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Dict, Tuple


# -----------------------------
# Utilities
# -----------------------------

def clamp(x: float, lo: float = 0.0, hi: float = 1.0) -> float:
    return max(lo, min(hi, x))


def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def smoothstep(t: float) -> float:
    # 0..1 -> smooth 0..1
    t = clamp(t)
    return t * t * (3.0 - 2.0 * t)


def gaussian(x: float, mu: float, sigma: float) -> float:
    if sigma <= 1e-12:
        return 1.0 if abs(x - mu) < 1e-12 else 0.0
    z = (x - mu) / sigma
    return math.exp(-0.5 * z * z)


# -----------------------------
# Core concept models
# -----------------------------

@dataclass
class VocalTrace:
    """Represents a time series of vocal emission power and pitch proxy."""
    t: List[float]
    power: List[float]   # emission intensity (0..1)
    pitch: List[float]   # pitch proxy (Hz normalized around 1.0)
    tokens: List[str]    # symbolic "spoken" events (for intuition)


def latent_control(t: float, seed: int = 0) -> float:
    """
    A latent control signal (0..1) that changes smoothly over time.
    This plays the role of "LLM -> vocal controller" without implementing a real LLM.
    """
    # deterministic pseudo-latent for reproducibility
    # mixture of sines -> smooth flux-like controller
    base = (
        0.55
        + 0.20 * math.sin(2 * math.pi * (0.07 * t + 0.01 * seed))
        + 0.15 * math.sin(2 * math.pi * (0.19 * t + 0.03 * seed))
        + 0.10 * math.sin(2 * math.pi * (0.31 * t + 0.02 * seed))
    )
    # clamp to [0,1]
    return clamp(base, 0.0, 1.0)


def spectral_smooth(x: float, prev: float, alpha: float = 0.85) -> float:
    """
    Simple exponential smoothing: flux favors continuity.
    alpha close to 1 => slow changes.
    """
    return alpha * prev + (1.0 - alpha) * x


def sample_token(power: float, pitch: float, rng: random.Random) -> str:
    """
    Toy token mapping: higher power => more likely to emit.
    pitch affects which token class is chosen.
    """
    # token classes
    if power < 0.08:
        return "<silence>"

    # pitch categories (normalized)
    if pitch < 0.92:
        return "uh"  # low
    elif pitch < 1.05:
        return "mm"  # mid
    elif pitch < 1.18:
        return "ah"  # high
    else:
        return "ee"  # very high


# -----------------------------
# Vocal Flux vs Vocal Intermittence
# -----------------------------

class VocalFluxLLM:
    """
    Vocal Flux: continuous emission driven by a smooth latent controller,
    with temporal continuity via spectral/temporal smoothing (momentum).

    Model ingredients:
      - latent z(t) in [0,1]
      - emission power p(t) ~ smooth(z(t)) + soft noise
      - pitch h(t) ~ smooth affine function of z(t) with mild coupling
      - no hard on/off gate; instead emission decays continuously.
    """

    def __init__(
        self,
        seed: int = 0,
        dt: float = 0.02,
        duration: float = 2.0,
        smoothing_alpha: float = 0.88,
        noise_level: float = 0.03,
    ):
        self.seed = seed
        self.dt = dt
        self.duration = duration
        self.smoothing_alpha = smoothing_alpha
        self.noise_level = noise_level
        self.rng = random.Random(seed)

    def generate_trace(self) -> VocalTrace:
        steps = int(self.duration / self.dt) + 1
        t = [i * self.dt for i in range(steps)]

        power: List[float] = []
        pitch: List[float] = []
        tokens: List[str] = []

        prev_p = 0.0
        prev_h = 1.0

        # "vocal flux" emission: continuous mapping
        for ti in t:
            z = latent_control(ti, seed=self.seed)  # latent in [0,1]

            # soft emission with continuous gating: higher z => higher duty,
            # but never fully "hard off"; it can approach 0 continuously.
            # Use smoothstep for nonlinearity but keep differentiability-ish.
            target_p = 0.02 + 0.98 * smoothstep(z)

            # add small noise, then apply temporal smoothing (momentum)
            noise = (self.rng.random() - 0.5) * 2.0 * self.noise_level
            raw_p = clamp(target_p + noise, 0.0, 1.0)

            p = spectral_smooth(raw_p, prev_p, alpha=self.smoothing_alpha)
            prev_p = p

            # pitch proxy: coupled to z with saturation
            # (think: formant/pitch controller tracking latent)
            target_h = 0.82 + 0.45 * z  # in ~[0.82,1.27]
            raw_h = clamp(target_h + noise * 0.4, 0.7, 1.35)

            h = spectral_smooth(raw_h, prev_h, alpha=self.smoothing_alpha * 0.92)
            prev_h = h

            power.append(p)
            pitch.append(h)
            tokens.append(sample_token(p, h, self.rng))

        return VocalTrace(t=t, power=power, pitch=pitch, tokens=tokens)


class VocalIntermittenceLLM:
    """
    Vocal Intermittence: bursty emission based on discrete gating decisions.

    Model ingredients:
      - latent z(t) still exists, but we apply a threshold gate with hysteresis
      - when gate is ON: emission rises quickly
      - when gate is OFF: emission decays quickly to 0
      - additional stochastic trigger probability around the threshold
    """

    def __init__(
        self,
        seed: int = 0,
        dt: float = 0.02,
        duration: float = 2.0,
        threshold: float = 0.60,
        hysteresis: float = 0.06,
        attack: float = 0.35,   # how fast power rises when gated
        release: float = 0.55,  # how fast power falls when ungated
        noise_level: float = 0.02,
    ):
        self.seed = seed
        self.dt = dt
        self.duration = duration
        self.threshold = threshold
        self.hysteresis = hysteresis
        self.attack = attack
        self.release = release
        self.noise_level = noise_level
        self.rng = random.Random(seed)

    def generate_trace(self) -> VocalTrace:
        steps = int(self.duration / self.dt) + 1
        t = [i * self.dt for i in range(steps)]

        power: List[float] = []
        pitch: List[float] = []
        tokens: List[str] = []

        gated = False
        p = 0.0
        h = 1.0

        for ti in t:
            z = latent_control(ti, seed=self.seed + 123)  # different latent offset
            noise = (self.rng.random() - 0.5) * 2.0 * self.noise_level

            # Hysteresis gate:
            # - turn ON when z > threshold
            # - stay ON until z < threshold - hysteresis
            if not gated:
                # stochastic trigger near threshold to mimic intermittent "decisions"
                trigger_prob = sigmoid(16.0 * (z - self.threshold))
                if self.rng.random() < trigger_prob:
                    gated = True
            else:
                if z < (self.threshold - self.hysteresis):
                    gated = False

            # Burst shaping: attack/release are discontinuous dynamics compared to flux
            if gated:
                # quick rise towards a target dependent on z
                target_p = 0.25 + 0.75 * smoothstep(z)
                p = p + self.attack * (clamp(target_p + noise, 0.0, 1.0) - p)
            else:
                # quick decay towards ~0
                p = p + self.release * (0.0 - p)

            # pitch is only "meaningful" when gated
            if gated:
                target_h = 0.85 + 0.40 * z + 0.10 * (self.rng.random() - 0.5)
                h = 0.90 * h + 0.10 * clamp(target_h, 0.7, 1.35)
            else:
                # drift down to neutral
                h = 0.85 * h + 0.15 * 1.0

            power.append(clamp(p, 0.0, 1.0))
            pitch.append(clamp(h, 0.7, 1.35))
            tokens.append(sample_token(p, h, self.rng))

        return VocalTrace(t=t, power=power, pitch=pitch, tokens=tokens)


# -----------------------------
# Metrics / comparison helpers
# -----------------------------

def mean_abs_derivative(power: List[float], dt: float) -> float:
    # average rate of change; flux should typically have lower spikes in derivative
    if len(power) < 2:
        return 0.0
    s = 0.0
    for i in range(1, len(power)):
        s += abs(power[i] - power[i - 1]) / max(dt, 1e-12)
    return s / (len(power) - 1)


def duty_cycle(power: List[float], thresh: float = 0.12) -> float:
    # fraction of time steps where emission is "on"
    if not power:
        return 0.0
    return sum(1 for p in power if p > thresh) / len(power)


def entropy_proxy(power: List[float], eps: float = 1e-12) -> float:
    """
    Convert power into a categorical-ish distribution via histogram.
    This is a simple proxy for variability/uncertainty.
    """
    if not power:
        return 0.0
    bins = [0.0] * 10
    for p in power:
        idx = min(int(clamp(p) * 10), 9)
        bins[idx] += 1.0
    total = sum(bins)
    if total <= eps:
        return 0.0
    ent = 0.0
    for c in bins:
        q = c / total
        ent -= q * math.log(q + eps)
    return ent


# -----------------------------
# Demonstration
# -----------------------------

def run_demo() -> Dict[str, object]:
    dt = 0.02
    duration = 2.0
    seed = 7

    flux = VocalFluxLLM(seed=seed, dt=dt, duration=duration).generate_trace()
    inter = VocalIntermittenceLLM(seed=seed, dt=dt, duration=duration).generate_trace()

    metrics = {
        "flux_mean_abs_derivative": mean_abs_derivative(flux.power, dt),
        "intermittence_mean_abs_derivative": mean_abs_derivative(inter.power, dt),
        "flux_duty_cycle": duty_cycle(flux.power),
        "intermittence_duty_cycle": duty_cycle(inter.power),
        "flux_entropy_proxy": entropy_proxy(flux.power),
        "intermittence_entropy_proxy": entropy_proxy(inter.power),
        "flux_tokens_sample": flux.tokens[::max(1, int(len(flux.tokens) / 16))],
        "intermittence_tokens_sample": inter.tokens[::max(1, int(len(inter.tokens) / 16))],
    }

    return {"flux": flux, "intermittence": inter, "metrics": metrics}


def pretty_print(metrics: Dict[str, object]) -> None:
    print("=== Vocal Flux vs Vocal Intermittence (conceptual metrics) ===")
    for k, v in metrics.items():
        if isinstance(v, list):
            print(f"{k}: {v}")
        else:
            print(f"{k}: {v:.6f}" if isinstance(v, float) else f"{k}: {v}")


if __name__ == "__main__":
    result = run_demo()
    pretty_print(result["metrics"])
