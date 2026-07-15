# llm_quantum_infinite_embeddings.py
# Concept: an LLM that connects to an "infinitesimal" set of embeddings
# across equal-size and mixed-size shapes, and utilizes them all regardless
# of chunk granularity.
#
# This is an engineering-ready *concept scaffold*: it models
# "infinitesimal embeddings" as a continuous measure over chunk-size/shape,
# then approximates the integral with a dense quadrature of discrete heads.
#
# It also includes a "transpiler" style assembly step that mixes
# variable embedding shapes/sizes via learned projections into a common latent.
#
# NOTE: This is not a drop-in replacement for a production LLM; it is a
# research-grade architecture skeleton you can integrate with your own LLM
# and embedding providers.

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Any
import math
import numpy as np

# -----------------------------
# Utilities
# -----------------------------

def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (np.sum(e, axis=axis, keepdims=True) + 1e-12)

def gelu(x: np.ndarray) -> np.ndarray:
    # Approx GELU
    return 0.5 * x * (1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * np.power(x, 3))))

# -----------------------------
# "Infinite / infinitesimal embedding" model
# -----------------------------

@dataclass
class EmbeddingSpec:
    """
    Defines a family of embeddings for different "shapes/sizes".
    - embed_dim: native dimension of each embedding tensor for that family
    - shape_tag: identifies a "shape" (e.g., [tokens, d], [patches, d], [d], etc.)
    - granularity: governs how dense we sample chunk sizes for that family
    """
    embed_dim: int
    shape_tag: str
    granularity: float = 1.0  # higher => denser sampling over chunk-size space


class LearnedProjection:
    """
    Projects arbitrary embedding vectors/tensors into a shared latent space.
    For variable "shapes", we:
      - flatten if needed
      - or pool token/patch dimension
    Then apply a learned linear map into latent_dim.
    """
    def __init__(self, in_dim: int, latent_dim: int, rng: np.random.Generator):
        self.in_dim = in_dim
        self.latent_dim = latent_dim
        # Xavier-like init
        scale = 1.0 / math.sqrt(max(1, in_dim))
        self.W = rng.normal(0.0, scale, size=(in_dim, latent_dim)).astype(np.float32)
        self.b = np.zeros((latent_dim,), dtype=np.float32)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """
        x can be:
          - shape (in_dim,)
          - shape (n, in_dim)
          - shape (h, w, in_dim) etc. -> we pool across non-feature dims
        Returns: (latent_dim,)
        """
        if x.ndim == 1:
            v = x.astype(np.float32)
        else:
            # Pool across all non-last dims
            v = x.astype(np.float32)
            v = np.mean(v.reshape(-1, v.shape[-1]), axis=0)

        return (v @ self.W) + self.b


class InfinitesimalEmbeddingMeasure:
    """
    Represents the idea: an infinitesimal amount of embeddings across chunk sizes
    is modeled as a continuous measure over "chunk-size" parameter s and "shape family" k.

    We approximate the integral with:
      - multiple quadrature points for chunk-size
      - multiple embedding families (different dims/shapes)
      - multiple heads that behave like "limit embeddings" at higher density

    This yields a mixture weight over projected embeddings.
    """
    def __init__(
        self,
        latent_dim: int,
        specs: List[EmbeddingSpec],
        n_quadrature: int = 16,
        n_heads: int = 8,
        rng_seed: int = 0,
    ):
        self.latent_dim = latent_dim
        self.specs = specs
        self.n_quadrature = n_quadrature
        self.n_heads = n_heads
        self.rng = np.random.default_rng(rng_seed)

        # Learned projections for each spec to latent space
        self.projs: List[LearnedProjection] = [
            LearnedProjection(spec.embed_dim, latent_dim, self.rng) for spec in specs
        ]

        # Head-specific gating parameters (small MLP-like weights)
        # We'll compute attention weights over (spec, quadrature, head) then mix.
        # For simplicity we create parameters for a bilinear form.
        self.gate_Wq = self.rng.normal(0.0, 0.02, size=(latent_dim, latent_dim)).astype(np.float32)
        self.gate_Wk = self.rng.normal(0.0, 0.02, size=(latent_dim, latent_dim)).astype(np.float32)

        # Head embeddings controlling "how chunk-size scale biases the weighting"
        # Each head has a distinct scale sensitivity.
        self.head_scale = self.rng.normal(0.0, 1.0, size=(n_heads,)).astype(np.float32)

        # Pre-sampled quadrature points in chunk-size space
        # s in (0, 1] corresponds to relative chunk size; smaller => more granular
        self.s_points = self._sample_s_points(n_quadrature)

    def _sample_s_points(self, n: int) -> np.ndarray:
        # Dense-ish sampling biased toward smaller chunk sizes
        # s = exp(-t) with t uniform => heavy mass near 0
        t = np.linspace(0.0, 6.0, n, dtype=np.float32)
        s = np.exp(-t)
        # normalize as quadrature weights
        self.q_weights = (1.0 / (n)) * np.ones((n,), dtype=np.float32)
        return s

    def weight_over_measure(
        self,
        query_latent: np.ndarray,
        embedding_latents: np.ndarray,  # shape: (n_specs, n_quadrature, latent_dim)
    ) -> np.ndarray:
        """
        Compute mixture weights for each spec and quadrature point.
        Returns weights with shape (n_heads, n_specs, n_quadrature)
        that sum to 1 over spec+quadrature for each head.
        """
        # query_latent: (latent_dim,)
        q = (query_latent @ self.gate_Wq).astype(np.float32)  # (latent_dim,)
        # embedding_latents: (K, Q, D)
        k = (embedding_latents @ self.gate_Wk).astype(np.float32)  # (K, Q, D)

        # For each head, apply scale sensitivity by multiplying logits with head_scale * f(s)
        # We'll use f(s) = -log(s) (bigger means smaller chunk size).
        eps = 1e-8
        f_s = -np.log(self.s_points + eps).astype(np.float32)  # (Q,)
        # logits: (n_heads, K, Q)
        logits = np.zeros((self.n_heads, embedding_latents.shape[0], embedding_latents.shape[1]), dtype=np.float32)

        for h in range(self.n_heads):
            # bilinear logits ~ <q, k> then modulate by head_scale * f_s
            dot = np.einsum("d,kqd->kq", q, k)  # (K,Q)
            logits[h] = dot + self.head_scale[h] * f_s[None, :]

        # softmax over K,Q
        logits_flat = logits.reshape(self.n_heads, -1)  # (H, KQ)
        w_flat = softmax(logits_flat, axis=-1)          # (H, KQ)
        return w_flat.reshape(self.n_heads, embedding_latents.shape[0], embedding_latents.shape[1])

    def forward(
        self,
        query_embedding_latent: np.ndarray,
        # raw embeddings provided by upstream for each spec/family and each quadrature s-point
        # In a real system, you'd retrieve/build embeddings for chunk sizes corresponding to s_points.
        # Here, we accept them as inputs.
        embeddings_by_spec_and_s: Dict[int, Dict[int, np.ndarray]],
        # embeddings_by_spec_and_s[spec_idx][s_idx] = embedding tensor for that s_idx
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Returns:
          - mixed_latent: (latent_dim,)
          - diagnostics
        """
        n_specs = len(self.specs)
        Q = self.n_quadrature
        D = self.latent_dim

        # Build projected latents tensor: (K, Q, D)
        embedding_latents = np.zeros((n_specs, Q, D), dtype=np.float32)
        for k in range(n_specs):
            for qi in range(Q):
                x = embeddings_by_spec_and_s[k].get(qi, None)
                if x is None:
                    # If upstream doesn't provide an embedding for this s,
                    # we fall back to zeros (or you could approximate from neighbors).
                    embedding_latents[k, qi] = 0.0
                else:
                    embedding_latents[k, qi] = self.projs[k](x)

        weights = self.weight_over_measure(query_embedding_latent, embedding_latents)  # (H,K,Q)

        # Weighted sum over spec and quadrature, per head, then combine heads.
        # head outputs: (H,D)
        head_out = np.zeros((self.n_heads, D), dtype=np.float32)
        for h in range(self.n_heads):
            w = weights[h]  # (K,Q)
            # sum_{k,q} w[k,q] * embedding_latents[k,q,:]
            head_out[h] = np.einsum("kq,kqd->d", w, embedding_latents)

        # Combine heads by a learned-ish pooling rule: attention over heads using query similarity
        # head_scores: (H,)
        # We compute dot between query and head_out.
        head_scores = np.einsum("d,hd->h", query_embedding_latent.astype(np.float32), head_out)
        head_mix = softmax(head_scores, axis=-1)  # (H,)
        mixed_latent = (head_mix[:, None] * head_out).sum(axis=0)  # (D,)

        diagnostics = {
            "s_points": self.s_points,
            "weights_shape": weights.shape,
            "head_mix": head_mix,
        }
        return mixed_latent, diagnostics


# -----------------------------
# Variable-size retrieval / chunker concept
# -----------------------------

def simulate_embeddings_for_demo(
    text: str,
    specs: List[EmbeddingSpec],
    n_quadrature: int,
    seed: int = 0,
) -> Dict[int, Dict[int, np.ndarray]]:
    """
    Demo generator only.
    Creates deterministic pseudo-embeddings of varying dims/shapes for each spec and quadrature s.
    Replace with real embeddings from your embedding model(s).
    """
    rng = np.random.default_rng(abs(hash(text)) + seed)
    Q = n_quadrature
    out: Dict[int, Dict[int, np.ndarray]] = {}

    # We simulate that for smaller s we get "more fine chunks" -> more token/patch structure.
    # But since we only output embeddings, we vary the shape of tensors.
    for k, spec in enumerate(specs):
        out[k] = {}
        for qi in range(Q):
            # Simulate shape variations
            # n_tokens/paches depends on s-index
            s = math.exp(-qi * (6.0 / max(1, Q-1)))
            # more fine => more tokens
            n = int(2 + (1.0 / (s + 1e-6)) * 0.2)
            n = max(2, min(n, 64))

            if spec.shape_tag == "vector":
                x = rng.normal(0, 1, size=(spec.embed_dim,)).astype(np.float32)
            elif spec.shape_tag == "tokensxd":
                # (n_tokens, d)
                x = rng.normal(0, 1, size=(n, spec.embed_dim)).astype(np.float32)
            elif spec.shape_tag == "patchesxd":
                # (h, w, d) -> pooling will handle
                h = int(max(1, math.sqrt(n)))
                w = int(max(1, math.ceil(n / h)))
                x = rng.normal(0, 1, size=(h, w, spec.embed_dim)).astype(np.float32)
            else:
                x = rng.normal(0, 1, size=(spec.embed_dim,)).astype(np.float32)

            out[k][qi] = x
    return out


# -----------------------------
# LLM connector scaffold
# -----------------------------

class DummyLLM:
    """
    Replace this with your real LLM forward pass.
    We only demonstrate how the mixed latent can be fused into prompt/conditioning.
    """
    def __init__(self, latent_dim: int):
        self.latent_dim = latent_dim
        self.rng = np.random.default_rng(42)

    def generate(self, prompt: str, conditioning_latent: np.ndarray, max_tokens: int = 64) -> str:
        # Simple response stub: show that conditioning_latent influences output deterministically.
        z = float(np.tanh(np.mean(conditioning_latent)) )
        # Create a pseudo "style" based on sign/magnitude
        mood = "warm" if z > 0 else "cool"
        intensity = int(abs(z) * 9) + 1
        return (
            f"[DummyLLM | mood={mood} intensity={intensity}]\n"
            f"Prompt: {prompt}\n"
            f"Conditioned on infinitesimal multi-shape embeddings (latent_dim={self.latent_dim}).\n"
            f"→ (Replace DummyLLM with your actual model.)"
        )


# -----------------------------
# Main module
# -----------------------------

@dataclass
class InfinitesimalEmbeddingLLMConfig:
    latent_dim: int = 256
    n_quadrature: int = 16
    n_heads: int = 8


class InfinitesimalEmbeddingLLM:
    """
    High-level architecture:
      1) Build query latent from the LLM-side embedding of the prompt (or from a query encoder).
      2) Retrieve/build embeddings for many chunk sizes (quadrature points) and many
         embedding families (different shapes/dims).
      3) Project all embeddings into a shared latent via learned projections.
      4) Compute mixture weights (integral-like attention) and combine.
      5) Fuse conditioning into the LLM.
    """
    def __init__(
        self,
        specs: List[EmbeddingSpec],
        cfg: InfinitesimalEmbeddingLLMConfig = InfinitesimalEmbeddingLLMConfig(),
        rng_seed: int = 0,
    ):
        self.specs = specs
        self.cfg = cfg
        self.measure = InfinitesimalEmbeddingMeasure(
            latent_dim=cfg.latent_dim,
            specs=specs,
            n_quadrature=cfg.n_quadrature,
            n_heads=cfg.n_heads,
            rng_seed=rng_seed,
        )
        self.llm = DummyLLM(latent_dim=cfg.latent_dim)

        # Query latent projection (simulate)
        self.query_proj = LearnedProjection(in_dim=cfg.latent_dim, latent_dim=cfg.latent_dim, rng=np.random.default_rng(rng_seed + 1))

    def encode_query_latent(self, prompt: str) -> np.ndarray:
        # Demo query latent. In real use, this comes from a query embedding model.
        rng = np.random.default_rng(abs(hash(prompt)) % (2**32 - 1))
        q = rng.normal(0, 1, size=(self.cfg.latent_dim,)).astype(np.float32)
        # Identity-ish via projection
        return self.query_proj(q)

    def run(
        self,
        prompt: str,
        # Provide real embeddings in production. Here we simulate.
        embeddings_by_spec_and_s: Optional[Dict[int, Dict[int, np.ndarray]]] = None,
    ) -> Tuple[str, Dict[str, Any]]:
        query_latent = self.encode_query_latent(prompt)

        if embeddings_by_spec_and_s is None:
            embeddings_by_spec_and_s = simulate_embeddings_for_demo(
                prompt, self.specs, self.cfg.n_quadrature, seed=0
            )

        mixed_latent, diagnostics = self.measure.forward(
            query_embedding_latent=query_latent,
            embeddings_by_spec_and_s=embeddings_by_spec_and_s,
        )

        # Fuse into LLM prompt conditioning (conceptual)
        out = self.llm.generate(prompt, conditioning_latent=mixed_latent)
        diagnostics["mixed_latent_stats"] = {
            "mean": float(np.mean(mixed_latent)),
            "std": float(np.std(mixed_latent)),
        }
        return out, diagnostics


# -----------------------------
# Example usage
# -----------------------------

if __name__ == "__main__":
    specs = [
        EmbeddingSpec(embed_dim=128, shape_tag="vector", granularity=1.0),
        EmbeddingSpec(embed_dim=192, shape_tag="tokensxd", granularity=1.2),
        EmbeddingSpec(embed_dim=256, shape_tag="patchesxd", granularity=1.0),
    ]

    cfg = InfinitesimalEmbeddingLLMConfig(latent_dim=256, n_quadrature=20, n_heads=6)
    model = InfinitesimalEmbeddingLLM(specs=specs, cfg=cfg, rng_seed=123)

    prompt = "Design an LLM that uses infinitesimal multi-shape embeddings across all chunk sizes."

    text, diag = model.run(prompt)
    print(text)
    print("\nDiagnostics:")
    for k, v in diag.items():
        if k == "s_points":
            print(f"{k}: len={len(v)}")
        else:
            print(f"{k}: {v}")
