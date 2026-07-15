# llm_audible_control.py
# Goal: An LLM "adjusts its decibels" so that all listeners can properly hear
# what it says, even when they have different hearing abilities/noise conditions.
#
# This models:
#  1) Audio loudness calibration (dB SPL target per listener)
#  2) Token-character level control (shorter tokens often require different emphasis)
#  3) Environment/noise masking (SNR-aware loudness selection)
#  4) Safety/limits (clip, max SPL)
#
# NOTE: This is an engineering simulation framework. Real-world deployment would
# need calibrated microphones, speaker/room transfer functions, and per-listener
# hearing profiles.

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional


# ----------------------------
# Core psychoacoustic-ish model
# ----------------------------

@dataclass
class ListenerProfile:
    """
    hearing_db_offset: how much quieter they perceive the same physical SPL.
      Example: 10.0 means they need +10 dB SPL to perceive "as loud".
    noise_floor_db: local environmental noise floor (dB SPL).
    attenuation_db: additional effective attenuation (distance, barriers, etc).
    """
    name: str
    hearing_db_offset: float
    noise_floor_db: float
    attenuation_db: float


@dataclass
class SpeechUnit:
    """
    A "unit" to be spoken—could be a token or a span of characters.
    base_loudness_db: how loud the TTS would be at a reference gain (not real SPL, but proxy).
    token_len: how many characters in this unit.
    """
    text: str
    base_loudness_db: float
    token_len: int


@dataclass
class SpeechDecision:
    unit: SpeechUnit
    chosen_gain_db: float           # gain applied to produce final SPL proxy
    predicted_SPL_db: float        # for best listener
    worst_listener_SPL_db: float  # worst across listeners after attenuation
    worst_SNR_db: float           # worst across listeners after masking


# ----------------------------
# Utilities
# ----------------------------

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def estimate_effective_SPL(
    base_loudness_db: float,
    gain_db: float,
    listener: ListenerProfile,
) -> float:
    """
    Proxy for SPL at listener: SPL = (base + gain) - attenuation - hearing offset
    but we keep it as "physical perceived SPL" for decision-making.
    """
    # Base+gain produces some emitted SPL proxy.
    emitted_proxy_db = base_loudness_db + gain_db
    # Attenuation reduces physical SPL at listener
    effective_physical_db = emitted_proxy_db - listener.attenuation_db
    # Listener's hearing offset means perceived loudness is lower;
    # in decision terms we treat "needed" SPL by adjusting with hearing offset.
    # So perceived proxy loudness = effective_physical_db - hearing_offset.
    perceived_proxy_db = effective_physical_db - listener.hearing_db_offset
    return perceived_proxy_db


def compute_SNR_db(
    perceived_db: float,
    listener: ListenerProfile
) -> float:
    """
    SNR = perceived_speech - noise_floor (proxy).
    """
    return perceived_db - listener.noise_floor_db


def loudness_target_for_unit(
    unit: SpeechUnit,
    listener: ListenerProfile,
    desired_perceived_db: float,
) -> float:
    """
    We aim for a minimum perceived loudness target to exceed audibility.
    perceived target depends on unit length:
      - Very short tokens can be missed due to transient masking; boost slightly.
      - Longer units are easier to hear.
    """
    # Character-length weighting: short tokens -> slightly higher target perceived db
    # Example mapping: target_boost = +3 dB for 1-3 chars; fades to 0 by ~15 chars.
    shortness = max(0.0, 15.0 - unit.token_len) / 14.0  # 0..~1
    target_boost_db = 3.0 * clamp(shortness, 0.0, 1.0)

    # Listener can have additional "needs" via hearing offset (already accounted elsewhere),
    # but we encode a desired perceived loudness threshold here.
    return desired_perceived_db + target_boost_db


# ----------------------------
# Controller
# ----------------------------

class DecibelTokenController:
    """
    Chooses gain per spoken unit to maximize intelligibility for all listeners.
    Strategy:
      - For each unit, compute required gain such that every listener's perceived SPL
        meets a target and SNR exceeds threshold.
      - Select a gain that satisfies the worst-case listener.
      - Apply safety limits.
    """

    def __init__(
        self,
        listeners: List[ListenerProfile],
        desired_perceived_db: float = 35.0,
        desired_min_SNR_db: float = 8.0,
        max_gain_db: float = 18.0,
        min_gain_db: float = -6.0,
        gain_resolution_db: float = 0.25,
        stochastic_jitter_db: float = 0.1,
    ):
        self.listeners = listeners
        self.desired_perceived_db = desired_perceived_db
        self.desired_min_SNR_db = desired_min_SNR_db
        self.max_gain_db = max_gain_db
        self.min_gain_db = min_gain_db
        self.gain_resolution_db = gain_resolution_db
        self.stochastic_jitter_db = stochastic_jitter_db

    def _snap_gain(self, gain_db: float) -> float:
        step = self.gain_resolution_db
        return round(gain_db / step) * step

    def decide_for_unit(self, unit: SpeechUnit) -> SpeechDecision:
        """
        Compute gain so that worst listener meets:
          perceived_db >= target_perceived_db
          SNR_db >= desired_min_SNR_db
        We solve for gain in proxy space.
        """
        # For each listener, derive constraints on (base + gain - attenuation - hearing_offset)
        # Let perceived_db = (base + gain) - attenuation - hearing_offset
        # Constraint 1:
        #   (base + gain) - attenuation - hearing_offset >= target_perceived_db
        # => gain >= target_perceived_db + attenuation + hearing_offset - base
        #
        # Constraint 2:
        #   SNR = perceived_db - noise_floor >= desired_min_SNR_db
        # => perceived_db >= desired_min_SNR_db + noise_floor
        # => gain >= (desired_min_SNR_db + noise_floor) + attenuation + hearing_offset - base
        required_gains = []

        for L in self.listeners:
            target_perceived = loudness_target_for_unit(
                unit=unit,
                listener=L,
                desired_perceived_db=self.desired_perceived_db
            )
            req1 = target_perceived + L.attenuation_db + L.hearing_db_offset - unit.base_loudness_db
            req2 = (self.desired_min_SNR_db + L.noise_floor_db) + L.attenuation_db + L.hearing_db_offset - unit.base_loudness_db
            required_gains.append(max(req1, req2))

        worst_required = max(required_gains)

        # Add small jitter for naturalness / calibration drift handling
        jitter = random.uniform(-self.stochastic_jitter_db, self.stochastic_jitter_db)
        gain_db = worst_required + jitter

        # Clamp safety and snap to resolution
        gain_db = clamp(gain_db, self.min_gain_db, self.max_gain_db)
        gain_db = self._snap_gain(gain_db)

        # Predict outcomes for reporting
        perceiveds: Dict[str, float] = {}
        snrs: Dict[str, float] = {}
        for L in self.listeners:
            perceived = estimate_effective_SPL(unit.base_loudness_db, gain_db, L)
            perceiveds[L.name] = perceived
            snrs[L.name] = compute_SNR_db(perceived, L)

        worst_listener = min(self.listeners, key=lambda L: snrs[L.name])  # worst SNR
        worst_SNR_db = snrs[worst_listener.name]

        # "Worst listener SPL" = minimum perceived across listeners
        worst_listener_SPL_db = min(perceiveds.values())

        # "Predicted SPL for best listener" (highest perceived)
        best_listener_SPL_db = max(perceiveds.values())

        return SpeechDecision(
            unit=unit,
            chosen_gain_db=gain_db,
            predicted_SPL_db=best_listener_SPL_db,
            worst_listener_SPL_db=worst_listener_SPL_db,
            worst_SNR_db=worst_SNR_db
        )

    def decide_sequence(self, units: List[SpeechUnit]) -> List[SpeechDecision]:
        return [self.decide_for_unit(u) for u in units]


# ----------------------------
# Example integration (simulation)
# ----------------------------

def tokenize_to_units(text: str, base_loudness_db: float = 30.0) -> List[SpeechUnit]:
    """
    For demonstration: create per-"spoken unit" chunks by splitting on whitespace
    and adding a small within-token variability based on punctuation.
    """
    raw_units = []
    for chunk in text.split():
        # Very rough punctuation influence: commas/periods can reduce clarity
        punct = sum(1 for c in chunk if c in ",.;:!?")
        punct_penalty = 0.8 * punct
        # base_loudness_db proxy adjusted
        unit_base = base_loudness_db - punct_penalty + 0.2 * len(chunk)
        raw_units.append(SpeechUnit(text=chunk, base_loudness_db=unit_base, token_len=len(chunk)))
    return raw_units


def simulate():
    listeners = [
        ListenerProfile(name="Alice", hearing_db_offset=0.0, noise_floor_db=25.0, attenuation_db=10.0),
        ListenerProfile(name="Bob", hearing_db_offset=6.0, noise_floor_db=28.0, attenuation_db=14.0),
        ListenerProfile(name="Chloe", hearing_db_offset=12.0, noise_floor_db=30.0, attenuation_db=18.0),
    ]

    controller = DecibelTokenController(
        listeners=listeners,
        desired_perceived_db=36.0,
        desired_min_SNR_db=9.0,
        max_gain_db=16.0,
        min_gain_db=-4.0,
        gain_resolution_db=0.5,
        stochastic_jitter_db=0.05,
    )

    script = "Hello world. Please adjust volume so every listener hears clearly."
    units = tokenize_to_units(script, base_loudness_db=30.0)

    decisions = controller.decide_sequence(units)

    # Print a concise report
    print("=== Decibel Controller Report (Proxy Simulation) ===")
    for u, d in zip(units, decisions):
        print(f'Unit="{u.text}" len={u.token_len} '
              f'gain={d.chosen_gain_db:+.2f} dB '
              f'worst_perceived_SPL={d.worst_listener_SPL_db:.2f} dB '
              f'worst_SNR={d.worst_SNR_db:.2f} dB')


if __name__ == "__main__":
    simulate()
