"""
syntactic_quantum_grammar_fabric.py

Concept: “that happening across syntactical/grammatical data from a document
that only contains text” — implemented as a quantum-inspired, hyperdimensional
pipeline that turns raw text into:
  1) token/syntax features (purely linguistic)
  2) “quantum grammar states” across adjacency/structure
  3) hyperdimensional binding/superposition to assemble a compact “event fabric”
  4) an “event signature” you can compare across documents/segments

No external quantum hardware required: this is simulation + structured math.
Run:
  python syntactic_quantum_grammar_fabric.py your_document.txt
"""

from __future__ import annotations

import re
import sys
import math
import hashlib
from dataclasses import dataclass
from typing import List, Dict, Tuple, Iterable

import numpy as np


# -----------------------------
# Utility: hashing -> stable random vectors
# -----------------------------
def _stable_hash(text: str) -> int:
    h = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little", signed=False)

def unit_vector_from_key(key: str, dim: int, seed_salt: str = "hd") -> np.ndarray:
    """
    Deterministic "random" unit vector from a key.
    Acts like a basis/prototype in hyperdimensional computing.
    """
    seed = _stable_hash(seed_salt + "|" + key) % (2**32 - 1)
    rng = np.random.default_rng(seed)
    v = rng.normal(size=(dim,))
    v /= (np.linalg.norm(v) + 1e-12)
    return v


# -----------------------------
# Quantum-inspired superposition + interference
# -----------------------------
def softsign(x: np.ndarray) -> np.ndarray:
    return x / (1.0 + np.abs(x))

def normalize_complex(a: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.sqrt(np.sum(np.abs(a) ** 2) + eps)
    return a / n

def interference(amps: np.ndarray) -> np.ndarray:
    """
    amplitudes -> probability-like intensities with interference terms.
    """
    # |sum_k a_k|^2 structure is implicit; we use pairwise interference approximation
    # for game-design “event salience”.
    intens = np.abs(amps) ** 2
    # Add mild global coherent term:
    coherent = np.abs(np.sum(amps)) ** 2
    return intens / (np.mean(intens) + 1e-12) * (1.0 + 0.05 * coherent / (np.mean(intens) + 1e-12))


# -----------------------------
# Linguistic extraction (purely text)
# -----------------------------
WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+(?:\.[0-9]+)?|[^\s]")

def tokenize(text: str) -> List[str]:
    return WORD_RE.findall(text)

def sentence_split(text: str) -> List[str]:
    # lightweight segmentation for pure text
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p for p in parts if p]

def ngrams(seq: List[str], n: int) -> List[Tuple[str, ...]]:
    return [tuple(seq[i:i+n]) for i in range(0, max(0, len(seq)-n+1))]

def grammatical_surface_tags(token: str) -> str:
    """
    “Grammatical data” without external parsers:
    lightweight surface tags based on morphology + character patterns.
    This keeps it purely syntactic/grammatical from raw text.
    """
    if token.isdigit():
        return "NUM"
    if re.fullmatch(r"[A-Za-z]+", token):
        if token[0].isupper():
            return "CAPWORD"
        return "WORD"
    if "'" in token:
        return "CONTR"
    # punctuation
    if token in {".", ",", "!", "?", ";", ":", "—", "-", "(", ")", "[", "]"}:
        return "PUNCT"
    return "SYM"

def local_syntax_features(tokens: List[str], i: int) -> Dict[str, str]:
    """
    Features around position i:
      - adjacency tokens
      - surface tags
      - simple prefix/suffix markers
    """
    t = tokens[i]
    left = tokens[i-1] if i-1 >= 0 else "<BOS>"
    right = tokens[i+1] if i+1 < len(tokens) else "<EOS>"

    feat = {
        "t": t,
        "L": left,
        "R": right,
        "tag_t": grammatical_surface_tags(t),
        "tag_L": grammatical_surface_tags(left),
        "tag_R": grammatical_surface_tags(right),
        "pref2": (t[:2].lower() if len(t) >= 2 and t[0].isalpha() else "__"),
        "suf2": (t[-2:].lower() if len(t) >= 2 and t[-1].isalpha() else "__"),
    }
    return feat


# -----------------------------
# Core model: Syntactic Quantum Grammar Fabric
# -----------------------------
@dataclass
class Config:
    dim: int = 1024                 # hypervector dimensionality
    amp_dim: int = 256             # “amplitude” dimension (quantum-ish latent)
    temperature: float = 1.25     # softmax-ish sharpness for aggregation
    ngram_min: int = 1
    ngram_max: int = 3
    window: int = 5                # local adjacency context window
    seed_salt: str = "fabric"


class SyntacticQuantumGrammarFabric:
    def __init__(self, cfg: Config):
        self.cfg = cfg

    def _prototype_key(self, kind: str, payload: str) -> str:
        return f"{kind}::{payload}"

    def _encode_surface_event(self, tokens: List[str], i: int) -> np.ndarray:
        """
        Encode a local “syntactic event” centered at token i into an amplitude vector.
        """
        feat = local_syntax_features(tokens, i)
        # Compose event keys (grammatical/syntactical surface-only)
        keys = [
            self._prototype_key("T", feat["t"]),
            self._prototype_key("L", feat["L"]),
            self._prototype_key("R", feat["R"]),
            self._prototype_key("tag_t", feat["tag_t"]),
            self._prototype_key("tag_L", feat["tag_L"]),
            self._prototype_key("tag_R", feat["tag_R"]),
            self._prototype_key("pref2", feat["pref2"]),
            self._prototype_key("suf2", feat["suf2"]),
        ]

        # Amplitude vector = coherent sum of prototype vectors (complex-like using sin/cos)
        # We represent amplitudes as real vectors with phase modulation via hashing.
        amps = np.zeros((self.cfg.amp_dim,), dtype=np.float64)
        for k in keys:
            seed = _stable_hash(self.cfg.seed_salt + "|" + k) % (2**32 - 1)
            phase = (seed % 10_000) / 10_000.0 * 2.0 * math.pi
            v = unit_vector_from_key(k, self.cfg.amp_dim, seed_salt=self.cfg.seed_salt)
            amps += math.cos(phase) * v  # coherent component
            amps += math.sin(phase) * (0.5 * v)  # secondary quadrature component

        return normalize_complex(amps)

    def _hd_bind(self, h: np.ndarray, x: np.ndarray) -> np.ndarray:
        """
        Hyperdimensional binding operator.
        Use elementwise multiplication + nonlinearity (a common HRR-ish trick).
        """
        y = h * x
        y = softsign(y)
        return y / (np.linalg.norm(y) + 1e-12)

    def _role_vector(self, rel: int) -> np.ndarray:
        """
        Relative position roles in a local window.
        rel in [-window, window].
        """
        key = f"ROLE::{rel}"
        return unit_vector_from_key(key, self.cfg.dim, seed_salt=self.cfg.seed_salt)

    def _compose_window_event(self, tokens: List[str], center: int) -> np.ndarray:
        """
        Hyperdimensional assembly across grammatical neighborhood.
        “Superposition” over positions and local tags.
        """
        hd = np.ones((self.cfg.dim,), dtype=np.float64)
        hd = hd / np.linalg.norm(hd)

        # amplitude event for center
        amps = self._encode_surface_event(tokens, center)

        # Convert amplitudes -> an HD update vector via random projection
        proj_seed = _stable_hash(self.cfg.seed_salt + "|proj|" + str(center)) % (2**32 - 1)
        rng = np.random.default_rng(proj_seed)
        P = rng.normal(size=(self.cfg.dim, self.cfg.amp_dim))
        P = P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-12)

        hd_update = P @ amps
        hd_update = softsign(hd_update)
        hd_update = hd_update / (np.linalg.norm(hd_update) + 1e-12)

        # role binding across symmetric window
        for rel in range(-self.cfg.window, self.cfg.window + 1):
            j = center + rel
            if j < 0 or j >= len(tokens):
                continue
            role = self._role_vector(rel)
            # local grammatical tag key
            tag_j = grammatical_surface_tags(tokens[j])
            tag_vec = unit_vector_from_key(
                self._prototype_key("tag", tag_j), self.cfg.dim, seed_salt=self.cfg.seed_salt
            )
            # bind: hd <- hd ⊗ (hd_update ⊗ role ⊗ tag_vec) approximated by multiplication
            step = hd_update * role * tag_vec
            hd = self._hd_bind(hd, step)

        return hd

    def _ngrams_surface(self, tokens: List[str]) -> List[Tuple[str, ...]]:
        out = []
        for n in range(self.cfg.ngram_min, self.cfg.ngram_max + 1):
            out.extend(ngrams(tokens, n))
        return out

    def encode_document(self, text: str) -> Dict[str, np.ndarray]:
        """
        Returns:
          - event_fabric: hypervector summarizing syntactic/grammatical happenings
          - salience: per-sentence salience intensities
          - signature: compact fingerprint (normalized)
        """
        sentences = sentence_split(text)
        # sentence-level encoding, then bind into a document fabric
        doc_hd = np.zeros((self.cfg.dim,), dtype=np.float64)
        doc_hd = doc_hd + 1e-9
        doc_hd = doc_hd / np.linalg.norm(doc_hd)

        saliences = []
        sent_hds = []

        for si, s in enumerate(sentences):
            tokens = tokenize(s)
            if len(tokens) == 0:
                continue

            # Per-token window composition, superpose via coherent aggregation
            token_hds = []
            for i in range(len(tokens)):
                token_hds.append(self._compose_window_event(tokens, i))

            # aggregate with “quantum-ish” interference weights:
            # compute a scalar “coherence” per token using amplitude prototypes again
            token_coh = []
            for i in range(len(tokens)):
                amps = self._encode_surface_event(tokens, i)
                token_coh.append(np.abs(np.sum(amps)) + 1e-9)
            token_coh = np.array(token_coh, dtype=np.float64)

            # temperature-controlled weighting
            w = token_coh / self.cfg.temperature
            w = np.exp(w - np.max(w))
            w = w / (np.sum(w) + 1e-12)

            sent_hd = np.zeros((self.cfg.dim,), dtype=np.float64)
            for i, hv in enumerate(token_hds):
                sent_hd += w[i] * hv
            sent_hd = sent_hd / (np.linalg.norm(sent_hd) + 1e-12)

            # sentence binding with role (order)
            role = unit_vector_from_key(
                f"ROLE_SENT::{si}", self.cfg.dim, seed_salt=self.cfg.seed_salt
            )
            sent_hd = softsign(sent_hd * role)
            sent_hd = sent_hd / (np.linalg.norm(sent_hd) + 1e-12)

            # “salience” as interference intensity proxy
            amps_mix = []
            for i in range(len(tokens)):
                amps_mix.append(self._encode_surface_event(tokens, i))
            amps_mix = np.stack(amps_mix, axis=0)
            intens = np.mean(interference(np.mean(amps_mix, axis=0)))
            saliences.append(float(intens))

            sent_hds.append(sent_hd)

        if len(sent_hds) == 0:
            # empty doc fallback
            signature = unit_vector_from_key("EMPTY_DOC", self.cfg.dim, seed_salt=self.cfg.seed_salt)
            return {
                "event_fabric": signature,
                "salience": np.array([0.0], dtype=np.float64),
                "signature": signature,
            }

        # Bind sentences into doc fabric:
        for si, sent_hd in enumerate(sent_hds):
            doc_hd += sent_hd * unit_vector_from_key(
                f"ROLE_SENT_BIND::{si}", self.cfg.dim, seed_salt=self.cfg.seed_salt
            )
        doc_hd = doc_hd / (np.linalg.norm(doc_hd) + 1e-12)

        # Compact fingerprint signature: normalize + slight nonlinearity
        signature = softsign(doc_hd)
        signature = signature / (np.linalg.norm(signature) + 1e-12)

        return {
            "event_fabric": doc_hd,
            "salience": np.array(saliences, dtype=np.float64),
            "signature": signature,
        }


# -----------------------------
# CLI / Example usage
# -----------------------------
def main():
    if len(sys.argv) < 2:
        print("Usage: python syntactic_quantum_grammar_fabric.py path/to/document.txt")
        sys.exit(1)

    path = sys.argv[1]
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    cfg = Config(dim=1024, amp_dim=256, window=3, ngram_min=1, ngram_max=3)
    model = SyntacticQuantumGrammarFabric(cfg)

    out = model.encode_document(text)

    # Print compact results
    print("=== Syntactic Quantum Grammar Fabric ===")
    print(f"Signature dim: {out['signature'].shape[0]}")
    print(f"Salience (per sentence): {out['salience'][:10]}{'...' if out['salience'].size > 10 else ''}")
    # show a few signature components as a quick check
    sig = out["signature"]
    idx = np.linspace(0, sig.size - 1, num=8, dtype=int)
    print("Signature sample:", np.round(sig[idx], 6).tolist())


if __name__ == "__main__":
    main()
