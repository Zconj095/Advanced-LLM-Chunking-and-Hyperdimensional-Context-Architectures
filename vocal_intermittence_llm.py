#!/usr/bin/env python3
"""
vocal_intermittence_llm.py

A toy simulation of a "LLM using vocal intermittence":
- The model generates text in segments.
- Each segment may be emitted in short "vocal bursts".
- Between bursts, the "vocal channel" is intermittently silent (rest / hesitation / compression).
- We model this with a simple stochastic gating process driven by:
    (a) token uncertainty (entropy proxy)
    (b) a rhythm policy (tempo)
    (c) a refractory mechanism (prevents rapid chatter)
    (d) "attention cost" for emitting too frequently

This is NOT a real LLM—it's an architecture-level concept prototype suitable for game/dev.
"""

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import List, Optional, Tuple


# -----------------------------
# Utilities
# -----------------------------

def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def softmax(xs: List[float], temperature: float = 1.0) -> List[float]:
    t = max(temperature, 1e-9)
    m = max(xs)
    exps = [math.exp((x - m) / t) for x in xs]
    s = sum(exps)
    if s <= 0:
        return [1.0 / len(xs)] * len(xs)
    return [e / s for e in exps]


def entropy_from_probs(probs: List[float]) -> float:
    # Shannon entropy (nats)
    eps = 1e-12
    return -sum(p * math.log(p + eps) for p in probs if p > 0)


# -----------------------------
# "LLM-like" text proposer
# -----------------------------

class ToyLLM:
    """
    Very small "LLM-like" token proposer.
    Produces next-token candidates from a mixture of:
    - a deterministic continuation,
    - a style sampler,
    - and randomness.

    We keep it deterministic-ish via a seedable PRNG.
    """

    def __init__(self, seed: int = 42):
        self.rng = random.Random(seed)

    def propose_next_logits(
        self,
        context: List[str],
        vocabulary: List[str],
        step: int
    ) -> List[float]:
        """
        Returns "logits" over the vocabulary.
        The logits are constructed to create uncertainty variability.
        """
        # A crude "topic" signal from the last few tokens:
        tail = " ".join(context[-3:]).lower()
        bias = 0.0

        if any(w in tail for w in ["quantum", "hyper", "voice", "silence"]):
            bias = 0.35
        elif any(w in tail for w in ["love", "soft", "yin", "heart"]):
            bias = 0.25

        # Create logits as: base + style + noise + a step-wise waviness
        logits = []
        phase = 0.7 * math.sin(step * 0.35) + 0.3 * math.cos(step * 0.21)
        for i, tok in enumerate(vocabulary):
            # deterministic-ish score for certain tokens
            score = (0.08 * (i % 7)) + (0.12 * ((i + step) % 11) / 11.0)
            # style: encourage punctuation sometimes
            punct_boost = 0.25 if tok in [".", ",", "…", "—"] else 0.0
            # uncertainty modulation
            # (Make the distribution sharper or flatter depending on "phase")
            sharpness = 0.9 + bias + 0.5 * phase  # could go negative; clamp later
            sharpness = clamp(sharpness, 0.25, 2.5)

            # noise
            noise = self.rng.gauss(0, 1.0)

            # overall logit
            # Using sharpness-like scaling: higher sharpness => higher contrast => lower entropy
            logit = sharpness * (score + punct_boost + 0.05 * noise)

            logits.append(logit)
        return logits

    def generate_tokens(
        self,
        prompt: str,
        vocabulary: List[str],
        max_new_tokens: int = 120
    ) -> List[str]:
        # Tokenization: split by spaces but keep punctuation tokens if they exist in vocab.
        # For a toy, we just split and filter.
        context = [t for t in prompt.split(" ") if t.strip()]
        step = 0
        while len(context) < max_new_tokens:
            logits = self.propose_next_logits(context, vocabulary, step)
            # Temperature increases entropy slightly
            probs = softmax(logits, temperature=0.95)
            # Sample next token
            r = self.rng.random()
            cum = 0.0
            next_tok = vocabulary[-1]
            for tok, p in zip(vocabulary, probs):
                cum += p
                if r <= cum:
                    next_tok = tok
                    break
            context.append(next_tok)
            step += 1
        return context


# -----------------------------
# Vocal intermittence gating
# -----------------------------

@dataclass
class VocalIntermittenceConfig:
    # Base probability to speak at any "time slice"
    base_speak: float = 0.45

    # How strongly uncertainty increases speaking probability (or triggers pause)
    # We'll interpret: higher uncertainty => more hesitations (less speech)
    # so speak probability decreases with entropy.
    entropy_to_silence_gain: float = 0.60

    # Rhythm/tempo: influences a periodic tendency
    tempo_hz: float = 2.2  # approximate "burst frequency"
    jitter: float = 0.18

    # Refractory: after speaking, there is a cool-down window
    refractory_tokens: int = 2

    # Attention cost: emitting too frequently reduces future probability
    emit_cost: float = 0.12

    # Optional cap on how long silence can last before forcing a burst
    max_silence_tokens: int = 8


class VocalIntermittenceGate:
    """
    Decides whether to "emit" the next token vocally.
    We simulate time slices as tokens.
    """

    def __init__(self, cfg: VocalIntermittenceConfig, seed: int = 7):
        self.cfg = cfg
        self.rng = random.Random(seed)
        self.last_spoke_at = -9999
        self.silence_run = 0
        self.emit_rate_penalty = 0.0

    def should_emit(
        self,
        step: int,
        entropy_proxy: float
    ) -> bool:
        # Refractory logic
        in_refractory = (step - self.last_spoke_at) <= self.cfg.refractory_tokens

        # Rhythm: periodic burst tendency
        rhythm = math.sin(2 * math.pi * self.cfg.tempo_hz * (step / 10.0))
        rhythm = 0.5 * (rhythm + 1.0)  # map to [0,1]
        rhythm += self.rng.uniform(-self.cfg.jitter, self.cfg.jitter)
        rhythm = clamp(rhythm, 0.0, 1.0)

        # Entropy => silence: higher uncertainty => hesitate => lower speak prob
        # entropy_proxy typically ~ [0..log(|V|)]
        entropy_norm = entropy_proxy  # already "nats" from a proxy; keep as-is
        # Convert to a bounded penalty
        silence_penalty = 1.0 - math.exp(-self.cfg.entropy_to_silence_gain * entropy_norm)
        silence_penalty = clamp(silence_penalty, 0.0, 1.0)

        # Emit rate penalty: if we spoke recently, increase penalty
        emit_penalty = clamp(self.emit_rate_penalty, 0.0, 0.95)

        # Base speech probability adjusted by rhythm and penalties
        p_speak = self.cfg.base_speak
        p_speak *= (0.35 + 0.65 * rhythm)
        p_speak *= (1.0 - 0.75 * silence_penalty)
        p_speak *= (1.0 - emit_penalty)

        if in_refractory:
            p_speak *= 0.25

        # Force emission after long silence
        if self.silence_run >= self.cfg.max_silence_tokens:
            p_speak = max(p_speak, 0.85)

        p_speak = clamp(p_speak, 0.0, 1.0)
        decision = self.rng.random() < p_speak

        # Update state
        if decision:
            self.last_spoke_at = step
            self.silence_run = 0
            # Speaking increases future emit cost
            self.emit_rate_penalty = clamp(self.emit_rate_penalty + self.cfg.emit_cost, 0.0, 0.95)
        else:
            self.silence_run += 1
            # Silence reduces penalty gradually
            self.emit_rate_penalty = clamp(self.emit_rate_penalty * 0.65, 0.0, 0.95)

        return decision


# -----------------------------
# End-to-end simulation
# -----------------------------

def build_vocab() -> List[str]:
    # Minimal vocabulary with some punctuation.
    # In real LLMs this would be tokenizer vocab.
    return [
        # "content"
        "quantum", "hyperdimensional", "state", "space", "amplitude", "interference",
        "voice", "silence", "attention", "entropy", "gate", "token", "burst", "rhythm",
        "learning", "pattern", "memory", "attention", "echo", "signal", "uncertainty",
        "consequence", "prompt", "response", "latent", "phase", "coherence",
        "yin", "heart", "soft", "truth", "dream", "fate", "will", "breathe",
        # punctuation / formatting
        ".", ",", "—", "…"
    ]


def format_vocal_output(tokens: List[str], emits: List[bool]) -> str:
    # Represent silence as "[…]" but keep it lightweight.
    # If emitted token is punctuation, attach with no leading space.
    out = []
    for tok, e in zip(tokens, emits):
        if not e:
            # only insert silence marker occasionally for readability
            if len(out) == 0 or out[-1] != "[silence]":
                out.append("[silence]")
            continue

        # If punctuation token, attach directly.
        if tok in [".", ",", "—", "…"]:
            if out and out[-1] == "[silence]":
                out.pop()
            if out:
                out[-1] = out[-1] + tok
            else:
                out.append(tok)
        else:
            if not out or out[-1] in ["[silence]"]:
                out.append(tok)
            else:
                out.append(" " + tok if out[-1] != "" else tok)

    # Join while respecting concatenation marks
    # out contains some elements with leading spaces; just concatenate.
    s = "".join(out).replace("  ", " ")
    return s.strip()


def simulate(
    prompt: str,
    max_new_tokens: int = 60,
    seed: int = 1,
    cfg: Optional[VocalIntermittenceConfig] = None
) -> Tuple[str, List[str], List[bool]]:
    vocab = build_vocab()
    cfg = cfg or VocalIntermittenceConfig()

    llm = ToyLLM(seed=seed)
    gate = VocalIntermittenceGate(cfg, seed=seed + 10)

    # Generate token stream
    tokens = llm.generate_tokens(prompt=prompt, vocabulary=vocab, max_new_tokens=max_new_tokens)

    # For entropy proxy, we recompute logits/probs for each step
    emits: List[bool] = []
    context: List[str] = []

    # Rebuild context for alignment with token positions
    context = []
    step = 0
    for tok in tokens:
        # Update entropy proxy using current context (before emitting tok)
        # If we included tok in context, it would shift one step;
        # for a toy, we approximate with current context logits.
        logits = llm.propose_next_logits(context, vocab, step)
        probs = softmax(logits, temperature=0.95)
        ent = entropy_from_probs(probs) / math.log(len(vocab) + 1e-12)  # normalize to [0..~1]

        emit = gate.should_emit(step, entropy_proxy=ent)
        emits.append(emit)

        # "Advance time" by consuming tok into context
        context.append(tok)
        step += 1

    vocal_text = format_vocal_output(tokens, emits)
    return vocal_text, tokens, emits


# -----------------------------
# CLI
# -----------------------------

if __name__ == "__main__":
    prompt = "quantum voice gate prompt"
    cfg = VocalIntermittenceConfig(
        base_speak=0.46,
        entropy_to_silence_gain=0.90,
        tempo_hz=2.0,
        jitter=0.20,
        refractory_tokens=2,
        emit_cost=0.10,
        max_silence_tokens=7
    )

    text, tokens, emits = simulate(prompt, max_new_tokens=80, seed=3, cfg=cfg)

    print("=== Vocal Intermittence LLM (Toy) ===")
    print("Prompt:", prompt)
    print("\nOutput:\n", text)
    print("\nEmitted tokens:", sum(emits), "/", len(emits))
