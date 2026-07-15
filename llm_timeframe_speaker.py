# llm_timeframe_speaker.py
# Concept: An LLM wrapper that schedules *when* to speak and *how* to speak*
# using a speaking timeframe (turn-taking cadence) and a style/behavior profile.
#
# Game-design / quantum-cognition flavor: we treat “speaking decisions” as
# a probabilistic policy over discrete timesteps, with a compact “amplitude”
# vector that updates after each turn.
#
# NOTE: This file is self-contained and uses placeholder model logic.
# Replace `dummy_llm_generate()` with your real LLM call.

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple


# ----------------------------
# Utilities
# ----------------------------

def softmax(x: List[float], temperature: float = 1.0) -> List[float]:
    """Numerically stable softmax."""
    if not x:
        return []
    t = max(1e-9, temperature)
    m = max(x)
    exps = [math.exp((xi - m) / t) for xi in x]
    s = sum(exps)
    return [e / s for e in exps]


def clamp(v: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, v))


def choice_weighted(items: List[str], weights: List[float]) -> str:
    r = random.random()
    acc = 0.0
    for it, w in zip(items, weights):
        acc += w
        if r <= acc:
            return it
    return items[-1]


# ----------------------------
# Speaking timeframe / policy
# ----------------------------

@dataclass
class SpeakingState:
    """
    State carries:
      - time index within a "timeframe" window
      - how the last turn ended (feedback signals)
      - style vector / preference profile (learned or configured)
    """
    t: int
    window: int
    last_satisfaction: float = 0.5  # 0..1
    last_overlap: float = 0.0       # 0..1 (simulated)
    speaking_energy: float = 0.5     # 0..1, governs impulse to speak


@dataclass
class StyleProfile:
    """
    “How to speak” knobs.
    You can expand these to map into real model params (temperature, top_p,
    formatting constraints, etc.).
    """
    verbosity: float = 0.55         # 0..1 (short <-> detailed)
    formality: float = 0.65         # 0..1
    warmth: float = 0.55            # 0..1
    cadence: float = 0.6            # 0..1 (short bursts <-> long sentences)
    punctuation: float = 0.6        # 0..1 (quiet <-> expressive)


@dataclass
class SpeakDecision:
    """
    The output of the scheduler:
      - should_speak: whether the model emits a message at this timestep
      - speak_style: a compact style label or dict
    """
    should_speak: bool
    utterance_style: Dict[str, object]
    delay_seconds: float


# ----------------------------
# Hyperdimensional-ish scheduler (compact)
# ----------------------------

class TimeframeSpeaker:
    """
    A speaking scheduler that chooses:
      1) when to speak (timing / turn cadence)
      2) how to speak (style parameters)

    We implement a discrete timestep policy:
      - At each t in [0, window-1], it computes logits for "SPEAK" vs "WAIT".
      - Logits depend on:
          * window position (avoid babble; speak near appropriate moments)
          * speaking_energy
          * last_satisfaction and last_overlap
      - Then it samples a decision.
    """

    def __init__(
        self,
        timeframe_window: int = 6,
        base_delay_seconds: float = 0.15,
        max_delay_seconds: float = 0.9,
        policy_temperature: float = 0.9,
        seed: Optional[int] = None,
    ):
        self.window = timeframe_window
        self.base_delay = base_delay_seconds
        self.max_delay = max_delay_seconds
        self.policy_temperature = policy_temperature
        if seed is not None:
            random.seed(seed)

        # "Amplitude-like" preference vector (small, compact).
        # Index meaning:
        #   0: speak early
        #   1: speak mid
        #   2: speak late
        #   3: wait (silence)
        self.amp = [0.22, 0.38, 0.25, 0.15]

    # --- Core: decision policy ---

    def decide(self, state: SpeakingState, style: StyleProfile) -> SpeakDecision:
        pos = state.t / max(1, state.window - 1)  # 0..1
        # Position-based preference: early/moderate/late speaking rhythms.
        early = 1.0 - pos
        late = pos
        mid = 1.0 - abs(pos - 0.5) * 2.0
        mid = clamp(mid, 0.0, 1.0)

        # Update amplitude preference from feedback (subtle, stable).
        # More satisfaction => allow speaking more; high overlap => suppress.
        sat = clamp(state.last_satisfaction, 0.0, 1.0)
        overlap = clamp(state.last_overlap, 0.0, 1.0)
        energy = clamp(state.speaking_energy, 0.0, 1.0)

        # logits for speak options
        log_speak_early = math.log(max(1e-6, self.amp[0])) + 1.2 * early + 0.8 * sat - 1.0 * overlap + 0.3 * energy
        log_speak_mid   = math.log(max(1e-6, self.amp[1])) + 1.2 * mid   + 0.8 * sat - 1.0 * overlap + 0.3 * energy
        log_speak_late  = math.log(max(1e-6, self.amp[2])) + 1.2 * late  + 0.6 * sat - 1.1 * overlap + 0.2 * energy

        # logits for wait
        log_wait = math.log(max(1e-6, self.amp[3])) + 1.0 * (1.0 - mid) + 1.2 * overlap + 0.2 * (1.0 - sat) + 0.2 * (1.0 - energy)

        # Convert to a distribution over {early, mid, late, wait}
        logits = [log_speak_early, log_speak_mid, log_speak_late, log_wait]
        probs = softmax(logits, temperature=self.policy_temperature)

        choice = choice_weighted(["SPEAK_EARLY", "SPEAK_MID", "SPEAK_LATE", "WAIT"], probs)
        should_speak = choice != "WAIT"

        # Delay is shorter if we're "early" or "mid", longer if "late", plus energy.
        if should_speak:
            if choice == "SPEAK_EARLY":
                delay = self.base_delay * (1.0 + 0.2 * (1.0 - energy))
            elif choice == "SPEAK_MID":
                delay = self.base_delay * (1.2 + 0.25 * (1.0 - energy))
            else:  # late
                delay = self.base_delay * (1.5 + 0.35 * (1.0 - energy))
        else:
            # When waiting: prefer smaller delay for responsiveness, but damped by overlap.
            delay = self.base_delay * 0.8 + self.base_delay * 0.6 * overlap

        delay = clamp(delay, 0.0, self.max_delay)

        # "How to speak": compact style dict derived from style profile & position.
        # Cadence: early -> more structured short phrases; late -> longer wrap-up.
        cadence_burst = clamp(style.cadence + (0.2 if choice == "SPEAK_EARLY" else -0.05 if choice == "SPEAK_LATE" else 0.05), 0.0, 1.0)
        verbosity = clamp(style.verbosity + (0.08 if choice == "SPEAK_LATE" else -0.05), 0.0, 1.0)

        # Map to real-ish parameters that you can pass to an LLM.
        temperature = clamp(0.35 + 0.75 * (1.0 - style.formality) + 0.4 * (1.0 - sat) + 0.2 * (energy), 0.2, 1.2)
        max_tokens = int(32 + 220 * verbosity)

        # Punctuation expressiveness
        stop_style = "tight" if style.punctuation < 0.5 else "expressive"

        utterance_style = {
            "verbosity": verbosity,
            "formality": style.formality,
            "warmth": style.warmth,
            "cadence_burst": cadence_burst,
            "punctuation_mode": stop_style,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "timestep_position": pos,
            "speak_mode": choice if should_speak else "silence",
        }

        return SpeakDecision(should_speak=should_speak, utterance_style=utterance_style, delay_seconds=delay)

    # --- “Policy learning” (optional, simulated) ---

    def update_after_turn(self, state: SpeakingState, satisfaction: float, overlap: float) -> None:
        """
        Update the amplitude vector slightly to reflect outcomes.
        satisfaction: how good the last response was (0..1)
        overlap: how overlapping / conflicting with user context (0..1)
        """
        sat = clamp(satisfaction, 0.0, 1.0)
        ov = clamp(overlap, 0.0, 1.0)

        # If good satisfaction and low overlap -> trust speaking (reduce wait amp).
        # Else -> increase wait.
        drift = 0.08 * (sat - ov)

        self.amp[0] = clamp(self.amp[0] + drift * 0.5, 0.05, 0.7)
        self.amp[1] = clamp(self.amp[1] + drift * 0.7, 0.05, 0.7)
        self.amp[2] = clamp(self.amp[2] + drift * 0.4, 0.05, 0.7)
        self.amp[3] = clamp(self.amp[3] - drift * 0.9, 0.05, 0.7)

        # Normalize
        s = sum(self.amp)
        self.amp = [a / s for a in self.amp]


# ----------------------------
# LLM interface (placeholder)
# ----------------------------

def dummy_llm_generate(prompt: str, utterance_style: Dict[str, object]) -> str:
    """
    Placeholder LLM generator.
    Replace this with your real LLM call.
    """
    verbosity = float(utterance_style["verbosity"])
    cadence_burst = float(utterance_style["cadence_burst"])
    formality = float(utterance_style["formality"])
    warmth = float(utterance_style["warmth"])
    punctuation_mode = utterance_style["punctuation_mode"]

    # Simple templating behavior
    opener = "Sure." if warmth > 0.5 and formality < 0.7 else "Certainly."
    if verbosity < 0.33:
        body = "Here’s the next step: clarify goal and constraints."
    elif verbosity < 0.66:
        body = "Next, I’ll propose a plan, then iterate based on your feedback."
    else:
        body = "I’ll propose a plan with assumptions, show decision points, and adjust to your feedback loops."

    if cadence_burst > 0.62:
        # Short bursts
        body = body.replace(".", ".\n").replace("plan,", "plan,").strip()
    if punctuation_mode == "expressive":
        body = body + " ✨"

    return f"{opener} {body}"


# ----------------------------
# High-level agent loop
# ----------------------------

class TimeframeLLMAgent:
    """
    An agent that:
      - accepts a conversation context
      - decides whether to speak at each timestep
      - decides how to speak (style)
      - generates a response if speaking is triggered
    """

    def __init__(
        self,
        speaker: Optional[TimeframeSpeaker] = None,
        style: Optional[StyleProfile] = None,
        model_generate: Optional[Callable[[str, Dict[str, object]], str]] = None,
    ):
        self.speaker = speaker or TimeframeSpeaker()
        self.style = style or StyleProfile()
        self.model_generate = model_generate or dummy_llm_generate

    def run_turn(
        self,
        user_message: str,
        conversation: Optional[List[Tuple[str, str]]] = None,
        satisfaction_hint: float = 0.55,
        overlap_hint: float = 0.10,
        sleep: bool = False,
    ) -> Dict[str, object]:
        """
        Returns:
          {
            "spoken": bool,
            "decision": SpeakDecision,
            "response": str | None,
            "timesteps": [...]
          }
        """
        conversation = conversation or []
        state = SpeakingState(t=0, window=self.speaker.window,
                              last_satisfaction=satisfaction_hint,
                              last_overlap=overlap_hint,
                              speaking_energy=0.55)

        timesteps_log = []
        response_text = None
        spoken = False
        decision_used: Optional[SpeakDecision] = None

        for t in range(self.speaker.window):
            state.t = t
            decision = self.speaker.decide(state, self.style)
            timesteps_log.append({
                "t": t,
                "should_speak": decision.should_speak,
                "delay_seconds": decision.delay_seconds,
                "style": decision.utterance_style,
            })

            if decision.should_speak:
                # Simulate "waiting time"
                if sleep and decision.delay_seconds > 0:
                    time.sleep(decision.delay_seconds)

                prompt = self._build_prompt(conversation, user_message, decision.utterance_style)
                response_text = self.model_generate(prompt, decision.utterance_style)
                spoken = True
                decision_used = decision
                break

            if sleep and decision.delay_seconds > 0:
                time.sleep(min(0.05, decision.delay_seconds))  # keep it light

        # Optional policy update (simulate outcome using hints)
        if decision_used is not None:
            # If we spoke, we pretend the user response quality changes based on hints.
            # Replace with real metrics/feedback in production.
            satisfaction = clamp(satisfaction_hint + (0.05 if spoken else -0.1), 0.0, 1.0)
            overlap = clamp(overlap_hint + (0.05 if spoken else -0.02), 0.0, 1.0)
            self.speaker.update_after_turn(state, satisfaction=satisfaction, overlap=overlap)

        return {
            "spoken": spoken,
            "decision": decision_used,
            "response": response_text,
            "timesteps": timesteps_log,
        }

    def _build_prompt(
        self,
        conversation: List[Tuple[str, str]],
        user_message: str,
        style: Dict[str, object],
    ) -> str:
        # Minimal context formatting; map "how to speak" into instruction.
        # In a real system, you’d pass these params to the model rather than in text.
        history = "\n".join([f"{role}: {msg}" for role, msg in conversation[-6:]])
        speak_mode = style.get("speak_mode", "SPEAK")

        style_instruction = (
            f"[SpeakMode={speak_mode}] "
            f"[verbosity={style['verbosity']:.2f}] "
            f"[formality={style['formality']:.2f}] "
            f"[warmth={style['warmth']:.2f}] "
            f"[cadence_burst={style['cadence_burst']:.2f}] "
            f"[punctuation_mode={style['punctuation_mode']}]"
        )

        return f"{style_instruction}\n{history}\nUser: {user_message}\nAssistant:"


# ----------------------------
# Quick demo
# ----------------------------

if __name__ == "__main__":
    agent = TimeframeLLMAgent()
    result = agent.run_turn(
        user_message="Explain how speaking timing could affect conversational clarity.",
        conversation=[("User", "Hi"), ("Assistant", "Hello—what would you like to explore?")],
        satisfaction_hint=0.6,
        overlap_hint=0.12,
        sleep=False,
    )

    print("SPOKEN:", result["spoken"])
    print("RESPONSE:", result["response"])
    print("\nTIMESTEPS (compact):")
    for row in result["timesteps"]:
        print(f"  t={row['t']} speak={row['should_speak']} delay={row['delay_seconds']:.2f} mode={row['style']['speak_mode']}")
