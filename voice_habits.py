"""
voice_habits.py

Concept: "Speaking Habits for Just the Voice"
- This module models speaking style behaviors using a quantum-inspired
  latent-state system (no body/other-part mentions—voice only).
- It can generate, adapt, and analyze speaking habit patterns.

Run:
    python voice_habits.py

Dependencies: only Python standard library
"""

from __future__ import annotations

import math
import random
import json
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional


# ---------------------------
# Quantum-inspired primitives
# ---------------------------

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def softmax(logits: List[float], temperature: float = 1.0) -> List[float]:
    t = max(1e-9, temperature)
    exps = [math.exp(l / t) for l in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def sample_categorical(probs: List[float], rng: random.Random) -> int:
    r = rng.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if r <= acc:
            return i
    return len(probs) - 1


def normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


# -----------------------------------------
# Voice habits: latent states + transitions
# -----------------------------------------

@dataclass
class VoiceFeatures:
    """
    Voice-only speaking descriptors.

    All fields are abstract "habit dimensions" intended for game/AI tuning:
    - pace: perceived speed of delivery
    - clarity: articulation crispness proxy
    - tone: warmth/brightness proxy (not body-related)
    - emphasis: how strongly meaning is highlighted
    - variation: rhythmic pitch/energy variance proxy
    """
    pace: float        # ~[0,1]
    clarity: float     # ~[0,1]
    tone: float        # ~[0,1]
    emphasis: float   # ~[0,1]
    variation: float  # ~[0,1]


@dataclass
class VoiceHabitState:
    """
    Latent habit state. Think: a "style mode" within the voice.
    """
    name: str
    features: VoiceFeatures
    # Each state has a weight in the habit superposition amplitude vector.
    amplitude: float = 0.0


class QuantumVoiceHabitModel:
    """
    Quantum-inspired habit model:
    - Maintains a superposition of latent voice states.
    - Updates state amplitudes based on "observations" (target features).
    - Samples next habit state to generate a speaking profile.

    This is intended as a game-ready abstraction:
    "Speaking habits for just the voice" (no body, no other systems).
    """

    def __init__(
        self,
        states: List[VoiceHabitState],
        seed: Optional[int] = None
    ):
        self.states = states
        self.rng = random.Random(seed)

        # Initialize amplitude vector (normalized).
        # If amplitudes are all zeros, set uniform amplitude.
        amps = [s.amplitude for s in self.states]
        if all(abs(a) < 1e-12 for a in amps):
            for s in self.states:
                s.amplitude = 1.0
            amps = [s.amplitude for s in self.states]

        vec = normalize(amps)
        for s, a in zip(self.states, vec):
            s.amplitude = a

        # Hyperparameters for "habit dynamics"
        self.temperature = 0.8       # exploration vs stability
        self.learning_rate = 0.35   # how quickly habit updates

        # Transition biases (voice-state dynamics)
        self.transition_bias: Dict[Tuple[str, str], float] = {}

    # ---------------------------
    # Habit observation & update
    # ---------------------------

    def _distance(self, a: VoiceFeatures, b: VoiceFeatures) -> float:
        # Weighted L2 distance over voice feature space (tunable).
        w = {
            "pace": 1.2,
            "clarity": 1.5,
            "tone": 1.0,
            "emphasis": 1.3,
            "variation": 1.1,
        }
        d2 = 0.0
        d2 += w["pace"] * (a.pace - b.pace) ** 2
        d2 += w["clarity"] * (a.clarity - b.clarity) ** 2
        d2 += w["tone"] * (a.tone - b.tone) ** 2
        d2 += w["emphasis"] * (a.emphasis - b.emphasis) ** 2
        d2 += w["variation"] * (a.variation - b.variation) ** 2
        return math.sqrt(d2)

    def _logit_match(self, state: VoiceHabitState, target: VoiceFeatures) -> float:
        # Similarity via distance → logit. Lower distance => higher logit.
        d = self._distance(state.features, target)
        # scale controls sensitivity
        scale = 6.0
        return -scale * d

    def _apply_amplitude_update(self, target: VoiceFeatures) -> None:
        """
        Update rule (quantum-ish):
        - Compute measurement likelihood for each latent state.
        - Rotate amplitudes toward states that better match the target.
        """
        # Likelihood/probability logits from target match.
        logits = [self._logit_match(s, target) for s in self.states]

        # Convert to measurement probabilities via softmax.
        probs = softmax(logits, temperature=self.temperature)

        # Amplitude update: new_amp_i = normalize( (1-lr)*amp_i + lr*sqrt(prob_i) )
        # sqrt(prob_i) acts like "Born-rule amplitude pull".
        lr = self.learning_rate
        new_vec = []
        for s, p in zip(self.states, probs):
            pulled = math.sqrt(max(0.0, p))
            amp = (1.0 - lr) * s.amplitude + lr * pulled
            new_vec.append(amp)

        new_vec = normalize(new_vec)
        for s, a in zip(self.states, new_vec):
            s.amplitude = a

    def _biased_transition(self, from_state: str, to_state: str) -> float:
        # Optional bias term to encourage/cut certain voice transitions.
        return self.transition_bias.get((from_state, to_state), 0.0)

    # ---------------------------
    # Generate speaking profile
    # ---------------------------

    def measure_next_state(self, target: Optional[VoiceFeatures] = None) -> VoiceHabitState:
        """
        "Measurement" collapses the superposition by sampling a state.
        If target is provided, first update amplitudes toward it.
        """
        if target is not None:
            self._apply_amplitude_update(target)

        amps = [s.amplitude for s in self.states]
        # Convert amplitudes to probabilities via Born rule: p_i = amp_i^2
        probs = [a * a for a in amps]
        s = sum(probs) or 1.0
        probs = [p / s for p in probs]

        idx = sample_categorical(probs, self.rng)
        return self.states[idx]

    def next_voice_profile(
        self,
        target: Optional[VoiceFeatures] = None,
        micro_jitter: float = 0.06
    ) -> VoiceFeatures:
        """
        Returns a generated voice profile in feature space.
        micro_jitter adds subtle variation (habit micro-tremor).
        """
        state = self.measure_next_state(target=target)
        f = state.features

        # Jitter around selected state's features (bounded).
        def jitter(x: float) -> float:
            x2 = x + self.rng.uniform(-micro_jitter, micro_jitter)
            return min(1.0, max(0.0, x2))

        return VoiceFeatures(
            pace=jitter(f.pace),
            clarity=jitter(f.clarity),
            tone=jitter(f.tone),
            emphasis=jitter(f.emphasis),
            variation=jitter(f.variation),
        )

    # ---------------------------
    # Habit introspection / export
    # ---------------------------

    def amplitude_snapshot(self) -> Dict[str, float]:
        return {s.name: s.amplitude for s in self.states}

    def to_json(self) -> str:
        payload = {
            "states": [
                {
                    "name": s.name,
                    "features": asdict(s.features),
                    "amplitude": s.amplitude,
                }
                for s in self.states
            ],
            "temperature": self.temperature,
            "learning_rate": self.learning_rate,
        }
        return json.dumps(payload, indent=2)

    # ---------------------------
    # Optional: fit to a series
    # ---------------------------

    def adapt_to_observations(
        self,
        observations: List[VoiceFeatures],
        steps_per_obs: int = 1
    ) -> List[VoiceFeatures]:
        """
        Given a list of "desired voice observations" (targets),
        iteratively update and generate voice profiles.
        """
        outputs: List[VoiceFeatures] = []
        for obs in observations:
            for _ in range(steps_per_obs):
                self._apply_amplitude_update(obs)
                profile = self.next_voice_profile(target=None)
                outputs.append(profile)
        return outputs


# ---------------------------
# Demo / example usage
# ---------------------------

def default_states() -> List[VoiceHabitState]:
    """
    Provide a few example voice habit modes.
    These are abstract and tunable for gameplay.
    """
    return [
        VoiceHabitState("calm_clear", VoiceFeatures(pace=0.35, clarity=0.85, tone=0.55, emphasis=0.25, variation=0.25)),
        VoiceHabitState("fast_animated", VoiceFeatures(pace=0.80, clarity=0.65, tone=0.65, emphasis=0.55, variation=0.70)),
        VoiceHabitState("measured_focus", VoiceFeatures(pace=0.50, clarity=0.78, tone=0.45, emphasis=0.40, variation=0.35)),
        VoiceHabitState("soft_warm", VoiceFeatures(pace=0.42, clarity=0.72, tone=0.80, emphasis=0.30, variation=0.30)),
        VoiceHabitState("punchy_terse", VoiceFeatures(pace=0.55, clarity=0.60, tone=0.40, emphasis=0.85, variation=0.20)),
    ]


def main():
    model = QuantumVoiceHabitModel(default_states(), seed=7)

    print("Initial amplitudes (habit superposition):")
    print(model.amplitude_snapshot())
    print()

    # Target: a desired "voice profile" for a scene
    target = VoiceFeatures(pace=0.48, clarity=0.82, tone=0.58, emphasis=0.42, variation=0.33)

    print("Generating profiles while aligning to a target voice habit...\n")
    for step in range(10):
        profile = model.next_voice_profile(target=target)
        print(f"Step {step+1:02d} -> {profile}")
        print("  amplitudes:", model.amplitude_snapshot())

    print("\nModel state export (JSON):")
    print(model.to_json())


if __name__ == "__main__":
    main()
