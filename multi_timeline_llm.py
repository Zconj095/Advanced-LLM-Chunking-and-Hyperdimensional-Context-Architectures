"""
multi_timeline_llm.py

Conceptual simulation: an LLM that processes *the same* conversation across
multiple vocalized timelines/events simultaneously, producing a coherent
"best-fit" response per timeline and an aggregated answer.

This is a *game-design / quantum-cognition flavored* model:
- Each timeline is a "worldline" with its own latent state.
- "Events/time-frames" are discrete indices where new vocalized segments arrive.
- We maintain a quantum-like superposition over timelines via complex amplitudes.
- We "transpile/assemble" responses by projecting onto constraints.
- Outputs can be per-timeline and/or an interference-merged aggregate.

NOTE: This is an abstract toy model (no real LLM inference). It demonstrates
the *architecture* in Python you can wire into a real model later.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import math
import cmath
import random


# ---------------------------
# Types / Data Structures
# ---------------------------

@dataclass
class TimelineConfig:
    """Configuration for a single vocalized timeline/worldline."""
    timeline_id: str
    bias: float  # semantic/style bias for that timeline
    noise: float  # how much the timeline drifts


@dataclass
class EventFrame:
    """A time-frame (vocalized segment) that arrives into the system."""
    frame_id: str
    utterance: str
    speaker: str = "user"


@dataclass
class TimelineState:
    """Latent state for a timeline at a given step."""
    t_index: int
    latent: List[complex]
    last_token: Optional[str] = None


@dataclass
class TimelineResult:
    timeline_id: str
    amplitude: complex
    projected_response: str
    coherence_score: float


# ---------------------------
# Small helpers
# ---------------------------

def softmax(x: List[float], temperature: float = 1.0) -> List[float]:
    m = max(x) if x else 0.0
    exps = [math.exp((xi - m) / max(1e-9, temperature)) for xi in x]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def hash01(s: str) -> float:
    """Deterministic pseudo-random in [0,1) from a string."""
    h = 2166136261
    for ch in s:
        h ^= ord(ch)
        h *= 16777619
        h &= 0xFFFFFFFF
    return (h % 10_000) / 10_000.0


def token_stream(utterance: str) -> List[str]:
    """Toy tokenization."""
    return [t for t in utterance.strip().split(" ") if t]


# ---------------------------
# Quantum-ish Timeline Engine
# ---------------------------

class MultiTimelineLLM:
    """
    A conceptual engine that:
      1) Maintains amplitudes over timelines (superposition).
      2) Evolves a latent state per timeline across frames.
      3) Generates per-timeline "draft responses".
      4) Projects drafts onto constraints (coherence/intent).
      5) Interferes and aggregates responses.
    """

    def __init__(
        self,
        timeline_configs: List[TimelineConfig],
        latent_dim: int = 8,
        seed: int = 7,
        interference_strength: float = 1.0,
    ):
        self.rng = random.Random(seed)
        self.timeline_configs = {tc.timeline_id: tc for tc in timeline_configs}
        self.latent_dim = latent_dim
        self.interference_strength = interference_strength

        # Initialize timeline states (latent) and amplitudes (quantum superposition).
        self.timeline_ids = [tc.timeline_id for tc in timeline_configs]
        self.states: Dict[str, TimelineState] = {}
        self.amplitudes: Dict[str, complex] = {}

        self._reset()

    def _reset(self):
        for idx, tid in enumerate(self.timeline_ids):
            cfg = self.timeline_configs[tid]
            # latent vector: complex phases + small drift
            latent = []
            base = hash01(tid + "_latent")
            for k in range(self.latent_dim):
                phase = 2 * math.pi * ((base + k * 0.131) % 1.0)
                mag = 1.0 + cfg.noise * (0.2 + 0.8 * hash01(tid + f"_k{k}"))
                latent.append(mag * cmath.exp(1j * phase))
            self.states[tid] = TimelineState(t_index=0, latent=latent, last_token=None)

        # Amplitudes: start as equal superposition with slight phase offsets.
        for tid in self.timeline_ids:
            b = self.timeline_configs[tid].bias
            phase = 2 * math.pi * ((hash01(tid + "_amp") + b) % 1.0)
            # normalize magnitudes to 1
            self.amplitudes[tid] = (1 / math.sqrt(len(self.timeline_ids))) * cmath.exp(1j * phase)

    # ---------------------------
    # Core evolution / "quantum programming"
    # ---------------------------

    def _evolve_latent(self, tid: str, frame: EventFrame) -> None:
        """
        Evolve latent vector with a deterministic, toy "unitary-like" step:
          latent <- U(latent, frame) where U is phase-rotations gated by bias.
        """
        cfg = self.timeline_configs[tid]
        st = self.states[tid]
        tokens = token_stream(frame.utterance)
        t = st.t_index

        gate_seed = hash01(tid + "|" + frame.frame_id + "|" + frame.speaker)
        # Build a small "unitary-like" rotation via token hashes.
        for k in range(self.latent_dim):
            u_phase = 2 * math.pi * (
                (gate_seed + 0.07 * k + 0.11 * t + cfg.bias * 0.03) % 1.0
            )
            # Drift: bias-dependent phase shift
            drift = (cfg.noise * (hash01(frame.utterance + f"|k{k}") - 0.5)) * 0.25
            rot = cmath.exp(1j * (u_phase + drift))

            # Inject token-dependent phase imprint (like phase kickback).
            imprint = 0j
            if tokens:
                # pick a token by index to make it consistent
                tok = tokens[(k + t) % len(tokens)]
                imprint_mag = 0.05 + 0.15 * hash01(tok + tid)
                imprint_phase = 2 * math.pi * hash01(tok + "|" + tid)
                imprint = imprint_mag * cmath.exp(1j * imprint_phase)

            st.latent[k] = st.latent[k] * rot + imprint * (0.3 + 0.7 * cfg.noise)

        st.t_index += 1
        st.last_token = tokens[-1] if tokens else None

    def _update_amplitudes(self, frame: EventFrame) -> None:
        """
        Update amplitudes over timelines using "event likelihood":
        amplitude_phase rotates and magnitude reweights based on constraint scores.
        This emulates interference via complex weights.
        """
        scores = {}
        for tid in self.timeline_ids:
            cfg = self.timeline_configs[tid]
            # Likelihood/constraint: crude scoring from overlap with bias/style.
            # You can replace this with real model scoring later.
            u = frame.utterance.lower()
            style_hint = "yes" if cfg.bias > 0 else "no"
            s = 0.0
            if style_hint in u:
                s += 1.0
            # lexical pseudo-fit:
            s += 0.5 * (1.0 - abs(cfg.bias - (hash01(u + tid) * 2 - 1)))
            # noise makes it less certain:
            s -= cfg.noise * 0.25
            scores[tid] = s

        # Convert scores to positive reweighting factors.
        raw = [scores[tid] for tid in self.timeline_ids]
        probs = softmax(raw, temperature=0.75)

        # Apply complex phase rotations (interference).
        for i, tid in enumerate(self.timeline_ids):
            base = self.amplitudes[tid]
            phase = 2 * math.pi * ((hash01(frame.frame_id + "|" + tid) + 0.03 * i) % 1.0)
            # Rotate phase and reweight magnitude
            new_amp = base * cmath.exp(1j * phase) * math.sqrt(max(1e-12, probs[i]))
            self.amplitudes[tid] = new_amp

        # Renormalize amplitudes to keep total probability ~1.
        norm = math.sqrt(sum(abs(a) ** 2 for a in self.amplitudes.values()) or 1.0)
        for tid in self.timeline_ids:
            self.amplitudes[tid] /= norm

    def _draft_response_for_timeline(self, tid: str, frame: EventFrame) -> Tuple[str, float]:
        """
        Create a toy "draft response" and a coherence score for projection.
        In a real system, you'd call an LLM with a timeline-conditioned prompt.
        """
        cfg = self.timeline_configs[tid]
        st = self.states[tid]

        # Create a pseudo response from last token + bias.
        tokens = token_stream(frame.utterance)
        last = tokens[-1] if tokens else "…"
        amp_mag = abs(self.amplitudes[tid])

        # Coherence score: prefer higher amplitude and stable latent phases.
        phase_balance = 0.0
        for z in st.latent:
            phase_balance += abs(cmath.phase(z))  # just a proxy; replace later
        phase_balance /= max(1, len(st.latent))

        coherence = (
            0.6 * amp_mag
            + 0.3 * (1.0 - phase_balance / math.pi)  # heuristic
            + 0.1 * (0.5 + 0.5 * cfg.bias)
        )

        # Assemble "transpiled" response (template assembly).
        # (This mimics a projection step: draft -> structured answer.)
        mood = "gentle" if cfg.bias > 0 else "precise"
        verb = "aligns" if cfg.bias > 0 else "constrains"
        response = (
            f"[{tid}] In this vocalized timeline, the signal '{last}' {verb} with a {mood} intent. "
            f"I interpret the next step as: (1) confirm the target, (2) propose an action, (3) verify."
        )

        # small deterministic variation per timeline
        tweak = hash01(tid + "|" + frame.frame_id + "|" + frame.utterance)
        if tweak > 0.7:
            response += " Additionally, I hedge with a minimal uncertainty clause."
        return response, coherence

    def _project_onto_constraints(self, tid: str, draft: str, coherence: float, frame: EventFrame) -> str:
        """
        Projection operator (toy):
        - Enforces compactness
        - Adds a constraint marker based on punctuation cues
        """
        # Compact "projection": keep first sentence or truncate.
        sents = [s.strip() for s in draft.split(".") if s.strip()]
        projected = sents[0] + "." if sents else draft[:120]

        wants_action = "?" in frame.utterance or "next" in frame.utterance.lower()
        marker = ">>ACTION" if wants_action else ">>REFLECT"

        # Tiny assembly step: append marker if coherence is high enough.
        if coherence > 0.45:
            projected = projected.replace(":", f": {marker} ")
        return projected

    # ---------------------------
    # Public API
    # ---------------------------

    def process_conversation(
        self,
        frames: List[EventFrame],
        aggregate: bool = True,
        top_k: int = 2,
    ) -> Dict[str, object]:
        """
        Process multiple frames (events/time-frames) sequentially, while maintaining
        a multi-timeline superposition at each step.

        Returns:
          {
            "per_timeline": {timeline_id: [results over frames]},
            "aggregate": {"final": ..., "timeline_weights": ...},
          }
        """
        per_timeline: Dict[str, List[TimelineResult]] = {tid: [] for tid in self.timeline_ids}
        last_frame_results: Dict[str, TimelineResult] = {}

        for frame in frames:
            # evolve each timeline's latent
            for tid in self.timeline_ids:
                self._evolve_latent(tid, frame)

            # update superposition weights based on event likelihood/constraints
            self._update_amplitudes(frame)

            # draft, project, score
            for tid in self.timeline_ids:
                draft, coherence = self._draft_response_for_timeline(tid, frame)
                projected = self._project_onto_constraints(tid, draft, coherence, frame)
                amp = self.amplitudes[tid]
                res = TimelineResult(
                    timeline_id=tid,
                    amplitude=amp,
                    projected_response=projected,
                    coherence_score=coherence,
                )
                per_timeline[tid].append(res)
                last_frame_results[tid] = res

        if not aggregate:
            return {"per_timeline": per_timeline, "aggregate": None}

        # Aggregate: interference-weighted selection of top_k coherent timelines.
        # amplitude phase affects "interference merge" through complex-to-real projection.
        scored = []
        for tid, res in last_frame_results.items():
            scored.append((tid, res.coherence_score, abs(res.amplitude)))
        # sort by coherence then amplitude
        scored.sort(key=lambda x: (x[1], x[2]), reverse=True)
        chosen = scored[: max(1, min(top_k, len(scored)))]

        # Build weights using complex projection: real part of amp * phase-aligned factor
        weights = {}
        weight_sum = 0.0
        for tid, coh, amp_mag in chosen:
            amp = self.amplitudes[tid]
            phase_alignment = math.cos(cmath.phase(amp))  # toy interference proxy
            w = max(0.0, coh * (amp_mag + 1e-9) * (0.6 + 0.4 * phase_alignment))
            weights[tid] = w
            weight_sum += w

        if weight_sum <= 0:
            weight_sum = 1.0

        # Normalize weights
        for tid in weights:
            weights[tid] /= weight_sum

        # Merge responses: weighted concatenation + soft "suture"
        merged_parts = []
        for tid, w in sorted(weights.items(), key=lambda kv: kv[1], reverse=True):
            rr = last_frame_results[tid].projected_response
            merged_parts.append(f"({w:.2f}) {rr}")

        final = "SUTURED-ANSWER: " + " ".join(merged_parts)
        return {
            "per_timeline": per_timeline,
            "aggregate": {
                "final": final,
                "timeline_weights": weights,
                "top_k": [tid for tid, _, _ in chosen],
            },
        }


# ---------------------------
# Example usage (toy)
# ---------------------------

def _demo():
    timelines = [
        TimelineConfig(timeline_id="W0", bias=+0.35, noise=0.18),
        TimelineConfig(timeline_id="W1", bias=-0.10, noise=0.22),
        TimelineConfig(timeline_id="W2", bias=+0.05, noise=0.10),
        TimelineConfig(timeline_id="W3", bias=-0.30, noise=0.25),
    ]

    frames = [
        EventFrame(frame_id="t0", utterance="Can you help me with the next step?", speaker="user"),
        EventFrame(frame_id="t1", utterance="I want it to feel coherent across variations.", speaker="user"),
        EventFrame(frame_id="t2", utterance="Propose a method that merges outcomes, but stays consistent.", speaker="user"),
    ]

    engine = MultiTimelineLLM(timelines, latent_dim=10, interference_strength=1.0, seed=3)
    out = engine.process_conversation(frames, aggregate=True, top_k=2)

    print(out["aggregate"]["final"])
    print("\nWeights:", out["aggregate"]["timeline_weights"])


if __name__ == "__main__":
    _demo()
