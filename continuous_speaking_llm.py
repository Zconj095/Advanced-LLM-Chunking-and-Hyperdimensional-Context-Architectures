# continuous_speaking_llm.py
"""
Concept: An LLM with a Continuous Speaking Regimen (CSR) that maintains
a persistent "speaking state" across multiple spoken-word styles, correlates
across forms of words (prosody, cadence, register, emphasis), and produces
a coordinated response trajectory.

This file is a *game/design-forward prototype*:
- It defines a CSR state machine
- It fuses style-conditioned "speech embeddings" with semantic embeddings
- It runs an iterative "continuous regimen" loop
- It performs cross-style correlation using a lightweight alignment loss
  and memory bank.

No magical feel; think: persistent latent state + correlation across modalities.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np
import math
import hashlib
import time


# -----------------------------
# Utilities (tiny + deterministic)
# -----------------------------

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)

def l2_normalize(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(v)
    return v / (n + eps)

def stable_hash(text: str) -> int:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(h[:16], 16)

def rng_from_text(text: str) -> np.random.Generator:
    seed = stable_hash(text) % (2**32 - 1)
    return np.random.default_rng(seed)


# -----------------------------
# "Quantum-ish" latent toolkit (hyperdimensional style)
# -----------------------------

def holographic_bind(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    Binding operator: elementwise sign-consistent "ring" multiplication.
    Keeps vectors in a high-dimensional space for correlation.
    """
    return np.tanh(a * b)

def holographic_bundle(xs: List[np.ndarray]) -> np.ndarray:
    """Superposition/bundling in HD space."""
    if not xs:
        raise ValueError("Bundle requires at least one vector.")
    s = np.sum(xs, axis=0)
    return l2_normalize(s)

def circular_convolve(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    HD convolution-like correlation proxy.
    """
    fa = np.fft.rfft(a)
    fb = np.fft.rfft(b)
    out = np.fft.irfft(fa * fb, n=a.shape[0])
    return l2_normalize(out)

def corr_align(query: np.ndarray, keys: np.ndarray, temperature: float = 0.07) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute attention over keys using cosine similarity.
    Returns (weights, attended_vector).
    keys: [N, D]
    """
    q = l2_normalize(query)
    k = keys / (np.linalg.norm(keys, axis=1, keepdims=True) + 1e-12)
    sims = (k @ q)  # [N]
    w = softmax(sims / temperature, axis=0)
    attended = (w[:, None] * keys).sum(axis=0)
    return w, l2_normalize(attended)


# -----------------------------
# Speech style encoder (prototype)
# -----------------------------

@dataclass
class SpeechStyle:
    """
    Style parameters that affect correlation across multiple spoken-word forms.
    In real systems, these would come from audio/prosody models.
    Here they're numeric style knobs to drive deterministic embeddings.
    """
    register: float = 0.5  # 0..1: casual <-> formal
    cadence: float = 0.5   # 0..1: slow <-> fast
    emphasis: float = 0.5  # 0..1: soft <-> strong
    breathiness: float = 0.5  # 0..1
    timbre: float = 0.5    # 0..1

    def vector(self) -> np.ndarray:
        v = np.array([
            self.register,
            self.cadence,
            self.emphasis,
            self.breathiness,
            self.timbre,
            (self.register * self.cadence),
            (1.0 - self.breathiness),
            math.sin(2*math.pi*self.emphasis),
            math.cos(2*math.pi*self.cadence),
            (self.register + self.emphasis) / 2.0
        ], dtype=np.float32)
        return v


# -----------------------------
# CSR Memory / Correlation Bank
# -----------------------------

@dataclass
class CSRMemoryBank:
    """
    Stores style-tagged latent states to correlate across speaking regimens.
    """
    capacity: int = 64
    dim: int = 256
    bank: List[Dict] = field(default_factory=list)

    def add(self, item: Dict) -> None:
        self.bank.append(item)
        if len(self.bank) > self.capacity:
            self.bank.pop(0)

    def keys_matrix(self) -> np.ndarray:
        if not self.bank:
            return np.zeros((0, self.dim), dtype=np.float32)
        return np.stack([it["hd_state"] for it in self.bank], axis=0).astype(np.float32)

    def get_all(self) -> List[Dict]:
        return list(self.bank)


# -----------------------------
# Core CSR LLM (prototype)
# -----------------------------

@dataclass
class CSRConfig:
    dim: int = 256              # HD latent dimensionality
    semantic_dim: int = 256     # semantic embedding size
    regimen_steps: int = 6     # continuous speaking iterations
    correlation_tau: float = 0.07
    memory_capacity: int = 64
    blend_alpha: float = 0.65   # semantic vs speaking-state fusion
    style_strength: float = 0.35


class ContinuousSpeakingRegimenLLM:
    """
    Prototype of an LLM pipeline with:
    - continuous speaking loop (regimen_steps)
    - style-conditioned latent state
    - cross-style correlation via memory bank alignment
    - deterministic "generator" stub

    Replace stubs with real embeddings/LLM calls as needed.
    """

    def __init__(self, config: CSRConfig):
        self.cfg = config
        self.memory = CSRMemoryBank(capacity=config.memory_capacity, dim=config.dim)

    # ---- Embedding stubs ----

    def semantic_embed(self, text: str) -> np.ndarray:
        rng = rng_from_text("sem|" + text)
        v = rng.normal(0, 1, size=(self.cfg.semantic_dim,)).astype(np.float32)
        # Make "word-count" and "length" subtly influence the embedding deterministically
        length = max(len(text), 1)
        v *= (1.0 + (math.log1p(length) / 10.0))
        return l2_normalize(v)

    def style_embed(self, style: SpeechStyle, text_hint: str) -> np.ndarray:
        rng = rng_from_text("style|" + text_hint + "|" + str(style.vector().tolist()))
        v = rng.normal(0, 1, size=(self.cfg.dim,)).astype(np.float32)
        v = l2_normalize(v)

        # Modulate embedding with style vector (expanded to dim via projection)
        s = style.vector().astype(np.float32)
        proj = rng.normal(0, 1, size=(self.cfg.dim, s.shape[0])).astype(np.float32)
        v2 = (proj @ s)
        v2 = l2_normalize(v2)
        return l2_normalize(v * (1.0 - self.cfg.style_strength) + v2 * self.cfg.style_strength)

    def hd_state_init(self, text: str, style: SpeechStyle) -> np.ndarray:
        sem = self.semantic_embed(text)
        sty = self.style_embed(style, text_hint=text)
        # Fuse semantic and style into a high-dimensional speaking state.
        sem_proj = self.proj_sem_to_hd(sem)
        # "Continuous speaking state" start = bind + bundle
        state = holographic_bind(sem_proj, sty)
        return l2_normalize(state)

    def proj_sem_to_hd(self, sem: np.ndarray) -> np.ndarray:
        # Deterministic projection from semantic_dim -> dim
        rng = np.random.default_rng(12345)
        W = rng.normal(0, 1, size=(self.cfg.dim, self.cfg.semantic_dim)).astype(np.float32)
        out = W @ sem
        return l2_normalize(out)

    # ---- CSR core logic ----

    def regimen_step(
        self,
        prev_speaking_state: np.ndarray,
        semantic: np.ndarray,
        style: SpeechStyle,
        spoken_variant: str
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        One continuous speaking step:
        - Updates speaking state with variant-conditioned style embedding
        - Correlates with memory bank across previous styles
        - Fuses semantic drive with speaking state
        Returns:
          new_state, correlation_weights, attended_memory_vector
        """
        style_var = self.style_embed(style, text_hint=spoken_variant)
        # Bind previous state with new variant style signal
        bound = holographic_bind(prev_speaking_state, style_var)

        # Memory correlation: align current state to stored HD states
        keys = self.memory.keys_matrix()
        if keys.shape[0] > 0:
            w, attended = corr_align(bound, keys, temperature=self.cfg.correlation_tau)
        else:
            w = np.zeros((0,), dtype=np.float32)
            attended = np.zeros((self.cfg.dim,), dtype=np.float32)

        # Semantic drive (semantic->HD)
        sem_hd = self.proj_sem_to_hd(semantic)

        # Hyper fusion: blend between semantic HD and speaking HD+memory
        fused = self.cfg.blend_alpha * holographic_bind(sem_hd, bound) + (1.0 - self.cfg.blend_alpha) * (bound + attended)
        # Slight nonlinearity to mimic "continuous speaking coherence"
        fused = l2_normalize(np.tanh(fused))
        return fused, w, attended

    def generate_stub(
        self,
        speaking_state: np.ndarray,
        semantic: np.ndarray,
        style: SpeechStyle,
        target_style_name: str
    ) -> str:
        """
        Generator stub: maps latent state to a "utterance" string.
        Replace with a real tokenizer/LLM call; this is a prototype.
        """
        # Determine "tone" from style knobs
        tone = "formal" if style.register > 0.65 else "casual" if style.register < 0.35 else "balanced"
        speed = "quick" if style.cadence > 0.65 else "slow" if style.cadence < 0.35 else "steady"
        force = "emphatic" if style.emphasis > 0.65 else "gentle" if style.emphasis < 0.35 else "neutral"

        # Deterministic "content selector"
        score = float(np.dot(speaking_state, semantic))
        bucket = int(abs(score) * 1000) % 5

        templates = [
            "I keep speaking through variations—{t}, {s}, {f}—until the idea locks in.",
            "Follow the cadence and the meaning converges: {t}, {s}, {f}.",
            "Same intent, different vocal skin—{t}, {s}, {f}; the pattern remains consistent.",
            "We correlate across styles so the next phrase remains coherent: {t}, {s}, {f}.",
            "Continuous regimen engaged—{t}, {s}, {f}. The output stays aligned."
        ]
        text = templates[bucket].format(t=tone, s=speed, f=force)

        return f"[{target_style_name}] {text}"

    # ---- Public API ----

    def run(
        self,
        prompt_text: str,
        style_trajectories: List[Tuple[str, SpeechStyle]],
        spoken_variants_per_style: int = 3,
        verbose: bool = False
    ) -> Dict[str, object]:
        """
        prompt_text: base semantic intent
        style_trajectories: list of (style_name, SpeechStyle) representing
                              different spoken-word styles over time.

        Returns a dict containing the final utterance and debug traces.
        """
        semantic = self.semantic_embed(prompt_text)
        speaking_state = self.hd_state_init(prompt_text, style_trajectories[0][1])

        trace = {
            "prompt": prompt_text,
            "steps": [],
            "final_style": None,
            "final_utterance": None
        }

        for step_idx, (style_name, style) in enumerate(style_trajectories):
            # Simulate continuous speaking regimen by iteratively rewriting small variants
            # of the "spoken variant" (audio-prosody like micro-changes).
            for k in range(self.cfg.regimen_steps):
                spoken_variant = f"{prompt_text}::{style_name}::variant{k}::v{k%spoken_variants_per_style}"

                speaking_state, w, attended = self.regimen_step(
                    prev_speaking_state=speaking_state,
                    semantic=semantic,
                    style=style,
                    spoken_variant=spoken_variant
                )

                # Update memory bank with current style state for future correlation
                self.memory.add({
                    "style_name": style_name,
                    "style_vec": style.vector(),
                    "variant": spoken_variant,
                    "hd_state": speaking_state.copy(),
                    "timestamp": time.time(),
                })

                if verbose:
                    trace["steps"].append({
                        "outer_step": step_idx,
                        "regimen_step": k,
                        "style_name": style_name,
                        "speaking_state_norm": float(np.linalg.norm(speaking_state)),
                        "memory_size": len(self.memory.bank),
                        "corr_peaks": None if w.size == 0 else (float(w.max()), int(w.argmax()))
                    })

        # Produce final utterance in the last style
        final_style_name, final_style = style_trajectories[-1]
        utterance = self.generate_stub(speaking_state, semantic, final_style, final_style_name)

        trace["final_style"] = final_style_name
        trace["final_utterance"] = utterance
        return trace


# -----------------------------
# Example usage
# -----------------------------

def _example():
    cfg = CSRConfig(dim=256, semantic_dim=256, regimen_steps=4)
    model = ContinuousSpeakingRegimenLLM(cfg)

    trajectories = [
        ("whisper-soft", SpeechStyle(register=0.35, cadence=0.30, emphasis=0.20, breathiness=0.80, timbre=0.55)),
        ("confident-normal", SpeechStyle(register=0.55, cadence=0.55, emphasis=0.55, breathiness=0.45, timbre=0.50)),
        ("urgent-direct", SpeechStyle(register=0.65, cadence=0.80, emphasis=0.80, breathiness=0.25, timbre=0.60)),
    ]

    out = model.run(
        prompt_text="Explain how continuous speaking preserves meaning across styles.",
        style_trajectories=trajectories,
        spoken_variants_per_style=3,
        verbose=True
    )
    print(out["final_utterance"])
    # print(out)  # uncomment for debug traces


if __name__ == "__main__":
    _example()
