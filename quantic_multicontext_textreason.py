"""
quantic_multicontext_textreason.py

Concept:
Multi-contextual reasoning across different forms of text (prompt/code/notes/email/poetry),
modeled as a quantum-hyperdimensional pipeline where each text segment becomes a
“state”, then is fused via interference-like attention and collapsed into structured
outputs.

Design goals (game-design / quantum-program translation vibe):
- Transpile: convert heterogeneous text into a shared latent “symbol tensor”.
- Assemble: fuse multiple contexts into a single hyperdimensional state.
- Query: generate reasoning artifacts (plans, answers, diffs, summaries) as “measurement outcomes”.
- Maintain context: preserve per-form metadata while allowing cross-form interference.

Dependencies:
  pip install numpy

Note:
  This is a conceptual simulator (not a physical quantum computer). It uses
  amplitudes + unitary-like transforms to emulate quantum interference dynamics.
"""

from __future__ import annotations
import hashlib
import math
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Iterable, Optional

import numpy as np


# -----------------------------
# Utilities: hashing/tokenizing
# -----------------------------
def _stable_hash(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest(), 16) % (2**31 - 1)


def normalize_text(s: str) -> str:
    s = s.replace("\r\n", "\n").strip()
    s = re.sub(r"\s+", " ", s)
    return s


def simple_tokenize(s: str) -> List[str]:
    # Minimal, robust tokenization for mixed forms.
    # Keeps punctuation as separate-ish tokens.
    s = normalize_text(s)
    # Split on word boundaries + keep punctuation
    tokens = re.findall(r"[A-Za-z0-9_]+|[^\sA-Za-z0-9_]", s)
    return tokens if tokens else ["<EMPTY>"]


# --------------------------------------
# Core: Quantum-Hyperdimensional Embeds
# --------------------------------------
@dataclass
class FormSpec:
    """Represents the “form” of text (code, email, poetry, math, etc)."""
    name: str
    style_vec: np.ndarray  # deterministic style signature
    weight: float = 1.0


class QuantumHyperVectorizer:
    """
    Turns text into a normalized complex amplitude vector.
    Each token becomes a projection; forms modulate the state.
    """
    def __init__(self, dim: int = 1024, seed: int = 1337):
        self.dim = dim
        self.rng = np.random.default_rng(seed)

        # A global complex unit "basis" used for deterministic amplitude construction.
        # We keep it deterministic by deriving from stable hashing, not random generation.
        # (But we still allow a tiny random drift if desired.)
        self._basis = np.ones(self.dim, dtype=np.complex128)

    def token_amplitude(self, token: str, context_nonce: str) -> np.complex128:
        """
        Deterministic complex scalar derived from hashing token + nonce.
        """
        h = _stable_hash(f"{context_nonce}|{token}")
        # Map hash to angle on unit circle + small magnitude modulation.
        angle = (h % 10_000) / 10_000 * 2 * math.pi
        mag = 1.0 + ((h >> 8) % 97) / 1000.0  # mild magnitude variation
        return (mag * np.exp(1j * angle)).astype(np.complex128)

    def form_signature(self, form: FormSpec, text_nonce: str) -> np.ndarray:
        """
        The “form style” rotates the state within the same hyperdim space.
        """
        # Deterministic rotation per form + text id.
        h = _stable_hash(f"{form.name}|{text_nonce}")
        angles = (np.arange(self.dim) + (h % 9973)) % 360
        phases = np.exp(1j * (angles / 180.0 * math.pi)).astype(np.complex128)

        # Weight + multiply by provided style vector.
        style_vec = form.style_vec.astype(np.complex128)
        return (phases * style_vec) * float(form.weight)

    def encode(self, text: str, form: FormSpec, context_nonce: str) -> np.ndarray:
        """
        Produce a complex amplitude vector representing the whole text.
        """
        text = normalize_text(text)
        tokens = simple_tokenize(text)

        # Initialize with zeros
        state = np.zeros(self.dim, dtype=np.complex128)

        # Build state by superposition of token projections.
        # We distribute token influence across dimensions deterministically.
        for i, tok in enumerate(tokens):
            amp = self.token_amplitude(tok, context_nonce=context_nonce)
            idx = _stable_hash(f"{context_nonce}|{tok}|{i}") % self.dim
            # Add a phase-flipped projection to spread interference
            state[idx] += amp

            # Secondary spread (like a little entanglement across nearby dims)
            idx2 = (idx * 13 + 7) % self.dim
            state[idx2] += amp * np.exp(1j * (i / max(1, len(tokens)) * math.pi))

        # Apply form modulation (style rotations)
        signature = self.form_signature(form=form, text_nonce=context_nonce)
        state = state * signature

        # Normalize (unitary-like constraint)
        norm = np.linalg.norm(state)
        if norm > 0:
            state = state / norm

        return state


# -----------------------------
# Quantum Interference Fusion
# -----------------------------
def unitary_like_transform(dim: int, key: str) -> np.ndarray:
    """
    Create a deterministic unitary-ish matrix via diagonal phase + low-rank mixing.
    This is not a perfect Haar unitary, but it produces interference-like behavior.
    """
    h = _stable_hash(key)
    phases = np.exp(1j * 2 * math.pi * ((np.arange(dim) + (h % 7919)) / dim)).astype(np.complex128)
    D = np.diag(phases)

    # Low-rank mixing via two deterministic vectors
    u1 = np.zeros(dim, dtype=np.complex128)
    u2 = np.zeros(dim, dtype=np.complex128)
    for k in range(32):
        u1[_stable_hash(f"{key}|u1|{k}") % dim] += (k + 1)
        u2[_stable_hash(f"{key}|u2|{k}") % dim] += (k + 2)
    # Orthogonalize-ish
    u1 = u1 / (np.linalg.norm(u1) + 1e-12)
    u2 = u2 - u1 * np.vdot(u1, u2)
    u2 = u2 / (np.linalg.norm(u2) + 1e-12)

    # Construct mixing matrix: I + alpha*(u1u2^H - u2u1^H)
    alpha = ((h % 1000) / 1000.0) * 0.35
    M = np.eye(dim, dtype=np.complex128) + alpha * (np.outer(u1, np.conjugate(u2)) - np.outer(u2, np.conjugate(u1)))

    # Combine
    U = M @ D

    # Renormalize to avoid blow-up
    # (We won't enforce exact unitarity; keep it stable.)
    return U


class ContextFusionEngine:
    """
    Fuses multiple “form states” into a single reasoning state.
    """
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def fuse(self, states: List[np.ndarray], key: str = "fusion") -> np.ndarray:
        if not states:
            return np.zeros(self.dim, dtype=np.complex128)

        # Apply different unitary-like transforms per incoming state,
        # then interfere via coherent sum.
        fused = np.zeros(self.dim, dtype=np.complex128)
        for i, st in enumerate(states):
            U = unitary_like_transform(self.dim, f"{key}|s{i}")
            rotated = U @ st
            fused += rotated

        # Normalize
        norm = np.linalg.norm(fused)
        if norm > 0:
            fused = fused / norm
        return fused

    def measure(self, state: np.ndarray, k: int = 6, key: str = "measure") -> List[int]:
        """
        “Collapse” into k indices based on amplitude magnitude (Born-ish rule).
        """
        if k <= 0:
            return []
        probs = np.abs(state) ** 2
        probs = probs / (probs.sum() + 1e-12)

        # Deterministic sampling via hash-ranked draws
        # (So runs are reproducible without external RNG.)
        idxs = np.arange(len(probs))
        scores = []
        for j in idxs:
            r = ( _stable_hash(f"{key}|{j}") % 1_000_000 ) / 1_000_000.0
            # roulette-like score
            scores.append((probs[j] * (1 - r), j))
        scores.sort(reverse=True)
        return [j for _, j in scores[:k]]


# -----------------------------
# Transpilation + Assembly of Outputs
# -----------------------------
@dataclass
class ReasoningArtifact:
    kind: str
    payload: Dict[str, object]


class Reasoner:
    """
    Produces structured “artifacts” from the measured indices.
    Think of it as the post-measurement decoder.
    """
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def decode_indices(self, indices: List[int], raw_texts: List[str]) -> ReasoningArtifact:
        # Convert indices into a compact deterministic symbolic payload.
        # This is intentionally game-design-like: indices map to behaviors.
        # You can swap this decoder with an LLM later.
        idx_sum = sum(indices)
        idx_max = max(indices) if indices else 0
        idx_min = min(indices) if indices else 0

        # A tiny "strategy selection" based on index geometry.
        strategy_id = idx_sum % 7
        strategy_map = {
            0: "plan_then_execute",
            1: "extract_constraints",
            2: "compare_contrasts",
            3: "summarize_then_expand",
            4: "synthesize_hypotheses",
            5: "draft_diff_or_patch",
            6: "risk_assessment_then_rewrite",
        }
        strategy = strategy_map.get(strategy_id, "synthesize_hypotheses")

        # Heuristic signals from inputs
        joined = "\n".join(raw_texts).lower()
        has_code = any(x in joined for x in ["def ", "class ", "import ", "{", "}", "=>", ";"])
        has_math = any(ch in joined for ch in ["=", "∑", "∫", "ℏ", "->"])
        has_questions = "?" in joined

        payload = {
            "strategy": strategy,
            "indices": indices,
            "signature": {
                "sum": idx_sum,
                "min": idx_min,
                "max": idx_max,
            },
            "detected_formals": {
                "has_code_like": bool(has_code),
                "has_math_like": bool(has_math),
                "has_questions": bool(has_questions),
            },
            "notes": "Decoder is a deterministic symbolic mapper. Replace with a real model if needed.",
        }
        kind = "multicontext_reasoning"
        return ReasoningArtifact(kind=kind, payload=payload)


# -----------------------------
# High-level pipeline
# -----------------------------
class MultiContextQuantumTextReasoner:
    def __init__(self, dim: int = 1024, seed: int = 1337):
        self.dim = dim
        self.vectorizer = QuantumHyperVectorizer(dim=dim, seed=seed)
        self.fuser = ContextFusionEngine(dim=dim)
        self.reasoner = Reasoner(dim=dim)

        # Default form signatures (style vectors). Deterministic via hashing.
        self.forms = self._init_default_forms(seed=seed)

    def _style_vec_from_key(self, key: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.complex128)
        for i in range(self.dim):
            # sparse-ish style distribution
            h = _stable_hash(f"{key}|{i}")
            if h % 31 == 0:
                phase = np.exp(1j * 2 * math.pi * (h % 10000) / 10000)
                v[i] = phase * (1 + (h % 97) / 100.0)
        # fallback if too sparse
        if np.linalg.norm(v) == 0:
            for i in range(64):
                idx = _stable_hash(f"{key}|i|{i}") % self.dim
                v[idx] = np.exp(1j * 2 * math.pi * i / 64)
        # Normalize
        v = v / (np.linalg.norm(v) + 1e-12)
        return v

    def _init_default_forms(self, seed: int) -> Dict[str, FormSpec]:
        def make(name: str, weight: float) -> FormSpec:
            vec = self._style_vec_from_key(f"form|{name}|seed{seed}")
            return FormSpec(name=name, style_vec=vec, weight=weight)

        return {
            "plain": make("plain", 1.0),
            "code": make("code", 1.2),
            "math": make("math", 1.1),
            "email": make("email", 0.9),
            "poetry": make("poetry", 0.95),
            "system": make("system", 1.05),
            "notes": make("notes", 0.98),
        }

    def detect_form(self, text: str) -> str:
        t = text.lower()
        if any(x in t for x in ["import ", "def ", "class ", "```", "=>", ";", "{", "}"]):
            return "code"
        if any(x in t for x in ["∑", "∫", "ℏ", "->", "=", "∂"]):
            return "math"
        if any(x in t for x in ["dear ", "regards", "subject:", "from:", "to:"]):
            return "email"
        if any(x in t for x in ["*", "—", "…", "\n"]):
            # still ambiguous; bias toward poetry only if it feels line-broken
            if "\n" in text and len(text.splitlines()) >= 3:
                return "poetry"
        return "plain"

    def run(
        self,
        contexts: List[Tuple[str, Optional[str]]],
        fusion_key: str = "rin-leon-fusion",
        measure_k: int = 6,
    ) -> ReasoningArtifact:
        """
        contexts: list of (text, optional_form_name)
          If form_name is None, we detect form heuristically.
        """
        raw_texts = [t for t, _ in contexts if t is not None]
        if not raw_texts:
            return ReasoningArtifact(kind="multicontext_reasoning", payload={"error": "No text provided."})

        states = []
        for i, (text, form_name) in enumerate(contexts):
            text = text or ""
            form_name = form_name or self.detect_form(text)
            if form_name not in self.forms:
                form_name = "plain"

            form = self.forms[form_name]
            nonce = f"ctx{i}|{_stable_hash(text)}|{form.name}"
            st = self.vectorizer.encode(text=text, form=form, context_nonce=nonce)
            states.append(st)

        fused = self.fuser.fuse(states=states, key=f"{fusion_key}|{len(states)}")
        indices = self.fuser.measure(fused, k=measure_k, key=f"{fusion_key}|m|{len(raw_texts)}")
        artifact = self.reasoner.decode_indices(indices, raw_texts=raw_texts)
        return artifact


# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    engine = MultiContextQuantumTextReasoner(dim=1024, seed=1337)

    contexts = [
        ("Explain how multi-context reasoning works across prompt, code, and notes.", None),
        ("def fuse(a, b):\n    return a + b  # placeholder\n", "code"),
        ("We want: interference(f1,f2) -> unified_state, then measure -> plan.", "math"),
        ("Subject: Project Update\nRegards, Rin", "email"),
    ]

    artifact = engine.run(contexts, measure_k=7)
    print(artifact.kind)
    print(artifact.payload)
