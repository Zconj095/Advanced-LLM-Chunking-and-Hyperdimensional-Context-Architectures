# focused_llm.py
"""
A toy "LLM that focuses its attention on the next words" before it speaks.

Goal:
- Before emitting tokens, the model "previews" what to say next by inspecting
  (a) its internal context and
  (b) the words it intends to speak.
- It then correlates upcoming words with prior words using an attention-like
  mechanism and only commits tokens when the correlation score is high.

This is NOT a real transformer implementation. It's a compact, game-design /
systems-style algorithm that demonstrates:
- pre-generation attention,
- next-token correlation gating,
- and an attention memory that links prior lexical units with the planned next phrase.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Dict, Tuple, Optional
import math
import random
import re


def tokenize(text: str) -> List[str]:
    # Simple tokenization suitable for demos.
    # Keeps punctuation as separate tokens.
    return re.findall(r"[A-Za-z']+|[0-9]+|[^\sA-Za-z0-9]", text.strip())


def softmax(xs: List[float], temperature: float = 1.0) -> List[float]:
    if not xs:
        return []
    t = max(temperature, 1e-9)
    m = max(xs)
    exps = [math.exp((x - m) / t) for x in xs]
    s = sum(exps)
    if s == 0:
        return [1.0 / len(xs)] * len(xs)
    return [e / s for e in exps]


def cosine(a: List[float], b: List[float], eps: float = 1e-9) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) + eps
    nb = math.sqrt(sum(y * y for y in b)) + eps
    return dot / (na * nb)


def hash_vec(token: str, dim: int, salt: int = 0) -> List[float]:
    """
    Deterministic pseudo-embedding for a token (no external model).
    """
    # A stable hash -> pseudo-random vector.
    # We avoid Python's randomized hash by using a custom rolling hash.
    h = 2166136261
    for ch in (token + f"|{salt}|{dim}"):
        h ^= ord(ch)
        h *= 16777619
        h &= 0xFFFFFFFF
    # Convert to vector
    v = []
    for i in range(dim):
        # Re-mix deterministically per coordinate
        h2 = (h ^ (i * 0x9E3779B1)) & 0xFFFFFFFF
        # Map to [-1,1]
        val = ((h2 % 2000) / 1000.0) - 1.0
        v.append(val)
    # Normalize-ish
    norm = math.sqrt(sum(x * x for x in v)) + 1e-9
    return [x / norm for x in v]


@dataclass
class AttentionMemory:
    """
    Stores a rolling history of token embeddings for correlation.
    """
    dim: int
    history: List[str]
    embeddings: List[List[float]]

    @classmethod
    def create(cls, dim: int = 32) -> "AttentionMemory":
        return cls(dim=dim, history=[], embeddings=[])

    def push(self, token: str) -> None:
        self.history.append(token)
        self.embeddings.append(hash_vec(token, self.dim))

    def last_k(self, k: int) -> List[Tuple[str, List[float]]]:
        if k <= 0:
            return []
        start = max(0, len(self.history) - k)
        return list(zip(self.history[start:], self.embeddings[start:]))

    def summary_vec(self, k: int) -> List[float]:
        """
        Weighted summary of last-k tokens using a simple recency bias.
        """
        items = self.last_k(k)
        if not items:
            return [0.0] * self.dim
        vec = [0.0] * self.dim
        # Recency weights
        weights = []
        for idx in range(len(items)):
            # older -> smaller weight
            rec = (idx + 1) / len(items)
            weights.append(0.25 + 0.75 * rec)
        s = sum(weights)
        weights = [w / s for w in weights]
        for w, (_, emb) in zip(weights, items):
            for i in range(self.dim):
                vec[i] += w * emb[i]
        # Renormalize
        norm = math.sqrt(sum(x * x for x in vec)) + 1e-9
        return [x / norm for x in vec]


class FocusedAttentionPlanner:
    """
    A planning + attention correlation gate:
    - It proposes a candidate next phrase (sequence of tokens).
    - It computes how well those candidate tokens correlate with
      the memory of past tokens.
    - It only commits if correlation is coherent.

    This mimics "focus the attention on the words it's about to say"
    by scoring candidates *before* emitting them.
    """

    def __init__(
        self,
        dim: int = 32,
        lookback: int = 16,
        candidate_window: int = 3,
        temperature: float = 0.8,
        gate_threshold: float = 0.25,
        rng_seed: int = 7,
    ):
        self.dim = dim
        self.lookback = lookback
        self.candidate_window = candidate_window
        self.temperature = temperature
        self.gate_threshold = gate_threshold
        self.rng = random.Random(rng_seed)

    def correl_score(self, memory: AttentionMemory, planned_tokens: List[str]) -> float:
        """
        Correlate planned tokens with memory.
        We compute an attention-like similarity:
        - Build summary vector of recent memory.
        - For each planned token, compare with summary and average.
        """
        mem_vec = memory.summary_vec(self.lookback)
        if not planned_tokens:
            return 0.0

        sims = []
        for t in planned_tokens:
            tv = hash_vec(t, self.dim)
            sims.append(cosine(tv, mem_vec))
        # Encourage lexical diversity a bit (avoid repeating same token too much)
        unique = len(set(planned_tokens)) / max(1, len(planned_tokens))
        avg_sim = sum(sims) / len(sims)
        score = avg_sim * (0.7 + 0.3 * unique)
        return score

    def propose_candidates(self, prompt_tokens: List[str], next_len: int = 3) -> List[List[str]]:
        """
        Produce toy candidate phrases using:
        - immediate context continuation
        - "mirroring" last tokens
        - a small synonym-ish mapping (hardcoded)
        """
        if not prompt_tokens:
            base = ["Hello", ",", "I", "will", "speak", "clearly", "."]
        else:
            base = prompt_tokens[-min(len(prompt_tokens), self.lookback):]

        # Lightweight "lexical behavior" rules
        last = base[-1] if base else ""
        last2 = base[-2] if len(base) >= 2 else ""

        synonym = {
            "I": ["we", "I"],
            "think": ["plan", "decide", "consider"],
            "want": ["aim", "need", "wish"],
            "about": ["regarding", "concerning"],
            "say": ["state", "speak", "tell"],
        }

        # Build candidate phrases
        cands = []
        for _ in range(12):
            cand = []
            # Start token heuristic
            start_pool = []
            if last in synonym:
                start_pool.extend(synonym[last])
            if last2 in synonym:
                start_pool.extend(synonym[last2])
            if not start_pool:
                start_pool.append(last if last else "I")

            start = self.rng.choice(start_pool)
            cand.append(start)

            # Fill remaining tokens using a continuation pattern
            # Prefer words that appeared recently; otherwise use generic function words.
            recent = [t for t in prompt_tokens[-self.lookback:] if re.match(r"[A-Za-z']+", t or "")]
            generic = ["then", "so", "therefore", "because", "next", "with", "before", "after", "now"]
            while len(cand) < next_len:
                if recent and self.rng.random() < 0.65:
                    cand.append(self.rng.choice(recent))
                else:
                    cand.append(self.rng.choice(generic))
            cands.append(cand)

        # Deduplicate
        uniq = []
        seen = set()
        for c in cands:
            key = tuple(c)
            if key not in seen:
                seen.add(key)
                uniq.append(c)

        # Return top-N candidates by a rough internal preference (fallback)
        # (Actual gating happens in correl_score.)
        return uniq

    def plan_next_tokens(self, memory: AttentionMemory, prompt_tokens: List[str]) -> List[str]:
        """
        Returns a token sequence that is pre-validated via correlation.
        """
        cands = self.propose_candidates(prompt_tokens, next_len=self.candidate_window)

        scored = []
        for cand in cands:
            score = self.correl_score(memory, cand)
            # Add tiny randomness to avoid determinism lock-in
            score += (self.rng.random() - 0.5) * 0.03
            scored.append((score, cand))

        # Softmax over scores -> sample best-ish candidate
        scores = [s for s, _ in scored]
        probs = softmax(scores, temperature=self.temperature)

        # Sort by score but sample among the top ones
        ranked = sorted(zip(scores, cands), key=lambda x: x[0], reverse=True)
        top = ranked[: min(6, len(ranked))]
        top_scores = [s for s, _ in top]
        top_probs = softmax(top_scores, temperature=max(self.temperature, 1e-6))

        # Gate: keep drawing until threshold met or we exhaust attempts
        attempts = 0
        while attempts < 10 and top:
            choice_idx = self.rng.choices(range(len(top)), weights=top_probs, k=1)[0]
            chosen_score, chosen = top[choice_idx]
            if chosen_score >= self.gate_threshold:
                return chosen
            attempts += 1

        # If none pass threshold, return the best candidate anyway (with a lower confidence behavior)
        return ranked[0][1] if ranked else ["I", "will", "say"]


class FocusedLLMDemo:
    """
    End-to-end toy system:
    - Holds attention memory
    - Plans next words first
    - Correlates planned words with history
    - Emits only after the gate accepts the plan
    """

    def __init__(self, planner: Optional[FocusedAttentionPlanner] = None, dim: int = 32):
        self.planner = planner or FocusedAttentionPlanner(dim=dim)
        self.memory = AttentionMemory.create(dim=dim)
        self.committed_tokens: List[str] = []

    def seed(self, prompt: str) -> None:
        toks = tokenize(prompt)
        self.committed_tokens.extend(toks)
        for t in toks:
            self.memory.push(t)

    def next(self, max_steps: int = 20, stop_at_punct: bool = True) -> str:
        """
        Generate until punctuation-ish token or max_steps.
        """
        for _ in range(max_steps):
            prompt_tokens = self.committed_tokens[:]
            planned = self.planner.plan_next_tokens(self.memory, prompt_tokens)

            # "Focus attention on the words it's about to say" -> we print debug of planned tokens correlation
            corr = self.planner.correl_score(self.memory, planned)

            # Commit token-by-token (still based on a plan)
            for i, tok in enumerate(planned):
                self.committed_tokens.append(tok)
                self.memory.push(tok)

                # Stop if we hit punctuation
                if stop_at_punct and tok in [".", "!", "?"]:
                    break

            # Optional early stop if we've just ended a sentence
            if self.committed_tokens and self.committed_tokens[-1] in [".", "!", "?"]:
                break

        # Return only the new part? We'll return full string.
        return " ".join(self.committed_tokens).replace(" ,", ",")

    def run(self, prompt: str, max_steps: int = 20) -> str:
        self.memory = AttentionMemory.create(dim=self.planner.dim)
        self.committed_tokens = []
        self.seed(prompt)
        return self.next(max_steps=max_steps)


if __name__ == "__main__":
    demo = FocusedLLMDemo()
    user_prompt = "I think about attention and correlation"
    out = demo.run(user_prompt, max_steps=10)
    print(out)
