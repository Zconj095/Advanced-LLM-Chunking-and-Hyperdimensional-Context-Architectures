"""
contextual_llm_dialogue.py

A compact, game-design-friendly, research-flavored prototype of:
"How an LLM understands contextual meaning across words in spoken dialogue"

No magic: this is a computationally grounded toy model using:
- token embeddings
- a causal context window (like dialogue history)
- attention-style contextual mixing (Transformer-inspired)
- prosody cue embeddings (simple numeric features)
- incremental state for streaming speech

This file is intentionally written as something you could extend into a real
system or use as a blueprint for more advanced experiments.

Usage:
    python contextual_llm_dialogue.py
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
import math
import random


# ----------------------------
# Utility functions
# ----------------------------

def softmax(x: List[float], temperature: float = 1.0) -> List[float]:
    t = temperature if temperature != 0 else 1e-8
    m = max(x)
    exps = [math.exp((v - m) / t) for v in x]
    s = sum(exps) + 1e-12
    return [e / s for e in exps]


def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def add_vec(a: List[float], b: List[float]) -> List[float]:
    return [x + y for x, y in zip(a, b)]


def mul_vec_scalar(a: List[float], s: float) -> List[float]:
    return [x * s for x in a]


def l2norm(a: List[float]) -> float:
    return math.sqrt(sum(x * x for x in a)) + 1e-12


def normalize(a: List[float]) -> List[float]:
    n = l2norm(a)
    return [x / n for x in a]


# ----------------------------
# Toy tokenization + embeddings
# ----------------------------

@dataclass
class Token:
    text: str
    id: int


class Vocab:
    """
    Minimal vocab that assigns ids to tokens as encountered.
    For a real system you'd use a fixed tokenizer.
    """
    def __init__(self):
        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}
        self._next = 0

    def get_id(self, tok: str) -> int:
        if tok not in self.token_to_id:
            i = self._next
            self._next += 1
            self.token_to_id[tok] = i
            self.id_to_token[i] = tok
        return self.token_to_id[tok]

    def encode(self, text: str) -> List[Token]:
        # Super simple spoken-dialogue tokenization:
        # - lowercase
        # - split on whitespace
        toks = [t.strip().lower() for t in text.replace("?", " ?").replace("!", " !").split()]
        return [Token(text=t, id=self.get_id(t)) for t in toks]


class EmbeddingTable:
    """
    Creates random embedding vectors for each token id.
    In a real model these are learned weights; here we synthesize them
    so the demo still behaves plausibly.
    """
    def __init__(self, dim: int = 64, seed: int = 7):
        self.dim = dim
        self.rng = random.Random(seed)
        self.table: Dict[int, List[float]] = {}

    def get(self, token_id: int) -> List[float]:
        if token_id not in self.table:
            v = [self.rng.uniform(-1, 1) for _ in range(self.dim)]
            self.table[token_id] = normalize(v)
        return self.table[token_id]


# ----------------------------
# Prosody cue (toy)
# ----------------------------

@dataclass
class Prosody:
    """
    Spoken dialogue cues that affect contextual meaning.
    In real life this could come from ASR confidence, pitch contour, duration, etc.
    Here it's simplified to scalar features in a fixed range.
    """
    # Values are normalized roughly to [-1, 1] or [0, 1] depending on feature design.
    loudness: float      # e.g., perceived loudness
    pitch: float          # e.g., relative pitch
    tempo: float         # e.g., speaking rate
    emphasis: float      # e.g., where stress lands
    silence_gap: float   # e.g., pause length after previous utterance


class ProsodyProjector:
    """
    Projects prosody features into the same embedding space
    so attention can "see" paralinguistic meaning.
    """
    def __init__(self, dim: int = 64, seed: int = 11):
        self.dim = dim
        self.rng = random.Random(seed)
        # linear weights for 5 features -> dim
        self.W = [[self.rng.uniform(-1, 1) for _ in range(5)] for _ in range(dim)]

    def __call__(self, p: Prosody) -> List[float]:
        feats = [p.loudness, p.pitch, p.tempo, p.emphasis, p.silence_gap]
        out = [dot(self.W[i], feats) for i in range(self.dim)]
        return normalize(out)


# ----------------------------
# Contextual meaning model (toy attention)
# ----------------------------

class ContextualDialogueUnderstanding:
    """
    A toy "LLM-like" contextual meaning engine for dialogue.

    Core idea:
    Each token embedding is contextualized by attending over previous tokens
    in a rolling window, with influence modulated by a dialogue-state vector
    and prosody cues.

    For game design:
    - we output a per-token "meaning" vector
    - we also output a summary embedding representing the utterance's interpreted intent
    - we keep a rolling memory to simulate dialogue continuity
    """

    def __init__(
        self,
        dim: int = 64,
        context_window: int = 18,
        seed: int = 3,
    ):
        self.dim = dim
        self.context_window = context_window

        self.vocab = Vocab()
        self.emb = EmbeddingTable(dim=dim, seed=seed + 1)
        self.proj_prosody = ProsodyProjector(dim=dim, seed=seed + 2)

        # Transformer-ish learned projections (toy fixed random matrices)
        rng = random.Random(seed)
        self.Wq = [[rng.uniform(-1, 1) for _ in range(dim)] for _ in range(dim)]
        self.Wk = [[rng.uniform(-1, 1) for _ in range(dim)] for _ in range(dim)]
        self.Wv = [[rng.uniform(-1, 1) for _ in range(dim)] for _ in range(dim)]

        # Dialogue-state vector influences attention selectivity
        self.dialogue_state = normalize([rng.uniform(-1, 1) for _ in range(dim)])

    def _matvec(self, M: List[List[float]], x: List[float]) -> List[float]:
        return [dot(row, x) for row in M]

    def _attention(
        self,
        q: List[float],
        keys: List[List[float]],
        values: List[List[float]],
        bias: Optional[float] = None,
        temperature: float = 0.7,
    ) -> Tuple[List[float], List[float]]:
        """
        q attends to keys -> weights -> weighted values.
        Returns (context_vector, weights).
        """
        scores = [dot(q, k) for k in keys]
        if bias is not None:
            scores = [s + bias for s in scores]
        weights = softmax(scores, temperature=temperature)
        ctx = [0.0] * self.dim
        for w, v in zip(weights, values):
            ctx = add_vec(ctx, mul_vec_scalar(v, w))
        return normalize(ctx), weights

    def interpret_utterance(
        self,
        utterance_text: str,
        prosody: Prosody,
        memory: Optional[List[Tuple[int, List[float]]]] = None,
    ) -> Dict[str, object]:
        """
        memory: list of (token_id, token_vector) representing prior tokens
                already contextualized (or raw embeddings).
        Returns:
            {
              "tokens": [token strings],
              "meaning_vectors": [per-token meaning vectors],
              "utterance_summary": vector,
              "attention_debug": { "avg_weights_entropy": ..., ...}
            }
        """
        if memory is None:
            memory = []

        tokens = self.vocab.encode(utterance_text)
        token_vecs = [self.emb.get(t.id) for t in tokens]

        # Include prosody into "query" formation
        pros_vec = self.proj_prosody(prosody)

        # Rolling memory: keep last context_window token vectors
        # Memory items: (token_id, vec)
        flat_mem = memory[-self.context_window :] if self.context_window > 0 else memory[:]
        mem_vecs = [vec for _, vec in flat_mem]

        # For each token, contextualize using attention to memory + local previous tokens
        meaning_vecs: List[List[float]] = []
        attention_entropies: List[float] = []

        # local keys/values include: mem_vecs + previous tokens within this utterance
        local_prev: List[List[float]] = []

        for i, tv in enumerate(token_vecs):
            # Build sequence context vectors for attention
            keys_base = mem_vecs + local_prev
            values_base = mem_vecs + local_prev

            # If no context, meaning is just token embedding + prosody
            if not keys_base:
                meaning = normalize(add_vec(tv, pros_vec))
                meaning_vecs.append(meaning)
                local_prev.append(meaning)
                continue

            # Linear projections (toy)
            q = normalize(add_vec(self._matvec(self.Wq, tv), pros_vec))
            keys = [normalize(self._matvec(self.Wk, k)) for k in keys_base]
            values = [normalize(self._matvec(self.Wv, v)) for v in values_base]

            # Dialogue-state bias: encourages "sticky" referents (dialogue continuity)
            # bias is a scalar derived from similarity to dialogue_state
            bias = dot(q, self.dialogue_state) * 0.1

            ctx, weights = self._attention(q=q, keys=keys, values=values, bias=bias)

            # Token meaning = mix of:
            # - its own embedding
            # - attended contextual signal
            meaning = normalize(add_vec(tv, mul_vec_scalar(ctx, 0.85)))
            meaning_vecs.append(meaning)

            # entropy for debug (how focused the attention was)
            eps = 1e-9
            ent = -sum(w * math.log(w + eps) for w in weights)
            attention_entropies.append(ent)

            local_prev.append(meaning)

        # Utterance summary = attention-weighted mean (toy: average)
        utterance_summary = normalize([0.0] * self.dim)
        for mv in meaning_vecs:
            utterance_summary = add_vec(utterance_summary, mv)
        utterance_summary = normalize([x / max(1, len(meaning_vecs)) for x in utterance_summary])

        # Update dialogue state with new summary (rolling intent)
        # This simulates contextual meaning shifting over turns.
        self.dialogue_state = normalize(add_vec(mul_vec_scalar(self.dialogue_state, 0.7), mul_vec_scalar(utterance_summary, 0.3)))

        # Update external memory with new meaning vectors
        # Store as "interpreted token vectors" so future turns get contextual continuity.
        new_memory = flat_mem + [(t.id, mv) for t, mv in zip(tokens, meaning_vecs)]

        avg_entropy = sum(attention_entropies) / max(1, len(attention_entropies))

        return {
            "tokens": [t.text for t in tokens],
            "meaning_vectors": meaning_vecs,
            "utterance_summary": utterance_summary,
            "attention_debug": {
                "avg_attention_entropy": avg_entropy,
                "context_used_tokens": len(flat_mem) + len(tokens) - 1,
            },
            "memory": new_memory,
        }


# ----------------------------
# Demo: disambiguate "you" / referents across dialogue
# ----------------------------

def run_demo():
    model = ContextualDialogueUnderstanding(dim=64, context_window=20)

    # Dialogue 1: establish referent with "the book"
    memory = None
    out1 = model.interpret_utterance(
        "I put the book on the table.",
        prosody=Prosody(loudness=0.2, pitch=0.1, tempo=0.05, emphasis=0.6, silence_gap=0.2),
        memory=memory,
    )
    memory = out1["memory"]

    # Dialogue 2: pronoun "it" should resolve via contextual meaning
    out2 = model.interpret_utterance(
        "Can you move it closer?",
        prosody=Prosody(loudness=0.1, pitch=-0.05, tempo=-0.02, emphasis=0.4, silence_gap=0.25),
        memory=memory,
    )
    memory = out2["memory"]

    # Dialogue 3: a different noun phrase changes context
    out3 = model.interpret_utterance(
        "Actually, the mug is more important.",
        prosody=Prosody(loudness=0.35, pitch=0.15, tempo=0.0, emphasis=0.75, silence_gap=0.3),
        memory=memory,
    )

    # Print concise summary
    def summarize(out: Dict[str, object]):
        toks = out["tokens"]
        ent = out["attention_debug"]["avg_attention_entropy"]
        print(f"Utterance: {' '.join(toks)}")
        print(f"  avg_attention_entropy: {ent:.4f}")
        s = out["utterance_summary"]
        print(f"  summary_vec_norm: {l2norm(s):.4f}")
        print()

    summarize(out1)
    summarize(out2)
    summarize(out3)

    print("Tip: Inspect per-token meaning_vectors to see how 'it' and 'mug' shift.")
    print("This toy model doesn't truly resolve entities like GPT, but it demonstrates")
    print("contextual vector mixing over dialogue history + prosody cues.")


if __name__ == "__main__":
    run_demo()
