"""
llm_speech_frequency.py

Concept: Treat an LLM as a system that “samples” an internal latent speech
frequency representation, then renders it into text tokens.

This file is a *game-design / quantum-cognition inspired* toy model:
- We define a "speech-frequency field" as a latent vector.
- We map that field into token logits via a frequency-to-token projector.
- We optionally condition on an input waveform (a simple audio-like vector).
- We generate text with temperature + top-k sampling.

Note: This is NOT a real LLM; it is a self-contained simulation
demonstrating the idea "LLM using a speech frequency".
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import List, Optional, Tuple


# ----------------------------
# Utilities
# ----------------------------

def softmax(x: List[float], temperature: float = 1.0) -> List[float]:
    t = max(1e-9, temperature)
    m = max(x)
    exps = [math.exp((xi - m) / t) for xi in x]
    s = sum(exps)
    return [e / s for e in exps]


def top_k(probs: List[float], k: int) -> Tuple[List[int], List[float]]:
    idx = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
    idx = idx[:max(1, min(k, len(probs)))]
    p = [probs[i] for i in idx]
    ps = sum(p)
    if ps <= 0:
        # fallback uniform
        p = [1.0 / len(idx) for _ in idx]
        return idx, p
    p = [pi / ps for pi in p]
    return idx, p


def sample_from_probs(probs: List[float]) -> int:
    r = random.random()
    acc = 0.0
    for i, p in enumerate(probs):
        acc += p
        if r <= acc:
            return i
    return len(probs) - 1


# ----------------------------
# Core Concept: Speech Frequency LLM Toy
# ----------------------------

@dataclass
class SpeechFrequencyLLMConfig:
    vocab: List[str]
    embed_dim: int = 64            # latent "frequency field" dimension
    num_bands: int = 8            # number of frequency bands
    temperature: float = 0.9
    top_k: int = 30
    seed: int = 42


class SpeechFrequencyLLM:
    """
    Toy model:
    - Create a latent "speech frequency" vector from either:
        (a) a provided waveform, or
        (b) internally sampled parameters
    - Project latent into token logits.
    - Autoregressively generate tokens (very small toy loop).

    Hyperdimensional-ish flavor:
    - Frequency field is mixed with random "phase" carriers.
    - We incorporate a simple coherence term to mimic resonance.
    """

    def __init__(self, config: SpeechFrequencyLLMConfig):
        self.cfg = config
        random.seed(config.seed)

        self.vocab = config.vocab
        self.V = len(self.vocab)
        self.D = config.embed_dim
        self.B = config.num_bands

        # Random phase carriers for hyperdimensional mixing
        self.phase = [self._randn() for _ in range(self.D)]
        self.carrier = [[self._randn() for _ in range(self.D)] for _ in range(self.B)]

        # Frequency-to-token projector
        # logits[t] = dot(W[t], latent) + b[t]
        self.W = [[self._randn() for _ in range(self.D)] for _ in range(self.V)]
        self.b = [self._randn() * 0.1 for _ in range(self.V)]

    def _randn(self) -> float:
        # simple Gaussian-ish using sum of uniforms
        return (sum(random.random() for _ in range(6)) - 3.0)

    def _normalize(self, v: List[float], eps: float = 1e-9) -> List[float]:
        s = math.sqrt(sum(x * x for x in v)) + eps
        return [x / s for x in v]

    def _waveform_to_bands(self, waveform: List[float]) -> List[float]:
        """
        Convert a 1D "audio-like" waveform into B band magnitudes.
        This is a simple band energy sampler (not a real FFT).
        """
        if not waveform:
            return [0.0] * self.B

        n = len(waveform)
        band_vals = []
        for bi in range(self.B):
            # choose segment boundaries across waveform
            a = int(bi * n / self.B)
            b = int((bi + 1) * n / self.B)
            seg = waveform[a:b] if b > a else [waveform[a]]
            energy = sum(x * x for x in seg) / max(1, len(seg))
            # compress to avoid huge magnitude
            band_vals.append(math.log1p(energy))
        return band_vals

    def _band_to_latent(self, band_mags: List[float]) -> List[float]:
        """
        Make latent vector from band magnitudes using carriers + coherence.
        latent[d] = sum_b carrier[b][d] * f(b) + phase[d]*coherence
        """
        # Map band magnitudes to gating strengths
        # using a soft "resonance" nonlinearity
        strengths = []
        total = sum(abs(x) for x in band_mags) + 1e-9
        for x in band_mags:
            strengths.append((x / total) ** 0.5)

        # Coherence term mimics resonance across bands
        coherence = 0.0
        for i in range(self.B):
            for j in range(self.B):
                coherence += strengths[i] * strengths[j] * math.cos((i - j) * 0.7)
        coherence *= 0.1

        latent = [0.0] * self.D
        for b in range(self.B):
            g = strengths[b]
            for d in range(self.D):
                latent[d] += self.carrier[b][d] * g

        # Add phase modulation + coherence
        latent = [latent[d] + self.phase[d] * coherence for d in range(self.D)]
        return self._normalize(latent)

    def _latent_to_logits(self, latent: List[float]) -> List[float]:
        logits = [0.0] * self.V
        for t in range(self.V):
            # dot(W[t], latent)
            s = 0.0
            Wt = self.W[t]
            for d in range(self.D):
                s += Wt[d] * latent[d]
            logits[t] = s + self.b[t]
        return logits

    def generate(
        self,
        prompt: str = "",
        waveform: Optional[List[float]] = None,
        steps: int = 80,
        seed_latent: bool = True,
    ) -> str:
        """
        Generate text tokens.
        - prompt: not directly used as embeddings (toy), but could affect waveform prior.
        - waveform: optional list of floats; if provided we map it to frequency bands.
        """
        # 1) Build a "speech frequency field" latent
        if waveform is not None:
            band_mags = self._waveform_to_bands(waveform)
            latent = self._band_to_latent(band_mags)
        else:
            # internal sampling: create pseudo-band profile from prompt length / hash-ish
            L = max(1, len(prompt))
            band_mags = [math.log1p((i + 1) * (L % (i + 3) + 1)) for i in range(self.B)]
            latent = self._band_to_latent(band_mags)

            if not seed_latent:
                # soften randomness by mixing with uniform
                latent = self._normalize([x * 0.5 for x in latent])

        # 2) Autoregressive toy loop:
        # In a real LLM, the next token depends on previous tokens.
        # Here, we update latent slightly with each chosen token to mimic coupling.
        generated_tokens = []

        # a simple "state" update constant
        state = latent[:]
        for step in range(steps):
            logits = self._latent_to_logits(state)

            probs = softmax(logits, temperature=self.cfg.temperature)
            idxs, kprobs = top_k(probs, self.cfg.top_k)
            chosen_local = sample_from_probs(kprobs)
            chosen = idxs[chosen_local]

            token = self.vocab[chosen]
            generated_tokens.append(token)

            # update latent with chosen token's embedding direction
            # state = normalize(state + alpha * W[token])
            alpha = 0.08 * (1.0 - step / max(1, steps))
            # approximate "token direction" by using W[chosen]
            Wt = self.W[chosen]
            state = [state[d] + alpha * Wt[d] for d in range(self.D)]
            state = self._normalize(state)

        return "".join(generated_tokens)


# ----------------------------
# Demo
# ----------------------------

def _default_vocab() -> List[str]:
    # Tiny "subword-ish" toy vocab (single characters / common pieces)
    # Keep it simple and deterministic for the demo.
    base = [
        " ", "the", "and", "to", "of", "a", "in", "is", "that", "it",
        "you", "I", "we", "are", "for", "with", "on", "as", "at", "be",
        "this", "llm", "voice", "tone", ".", ",", "?", "!",
        "0","1","2","3","4","5","6","7","8","9",
        "a","b","c","d","e","f","g","h","i","j","k","l","m","n","o","p","q","r","s","t","u","v","w","x","y","z",
    ]
    # ensure uniqueness
    seen = set()
    vocab = []
    for t in base:
        if t not in seen:
            vocab.append(t)
            seen.add(t)
    return vocab


def main():
    vocab = _default_vocab()
    cfg = SpeechFrequencyLLMConfig(vocab=vocab, embed_dim=48, num_bands=8, temperature=0.95, top_k=20, seed=7)
    model = SpeechFrequencyLLM(cfg)

    # Example "speech-like" waveform (toy):
    # mixture of sinusoids -> band energies (no real FFT)
    sr = 16000
    t = [i / sr for i in range(0, 800)]  # 0.05s
    waveform = [0.6 * math.sin(2 * math.pi * 180 * ti) + 0.3 * math.sin(2 * math.pi * 420 * ti) for ti in t]

    text = model.generate(prompt="hello", waveform=waveform, steps=60)
    print(text)


if __name__ == "__main__":
    main()
