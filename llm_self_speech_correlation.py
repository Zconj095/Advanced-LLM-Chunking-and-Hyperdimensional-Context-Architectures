# llm_self_speech_correlation.py
# Concept: An LLM recognizes its own individual speech patterns and correlates its
# words correctly across multiple spoken intervals while speaking.
#
# This file is a runnable *prototype scaffold*:
# - It defines a self-speech “fingerprint” model (style + timing + lexical markers)
# - It performs streaming token->word alignment across intervals
# - It correlates “expected vs observed” word sequences using a time-aware score
# - It updates its own style fingerprint online while it speaks
#
# NOTE: This is a *game/dev* oriented simulation scaffold. Plug in your real LLM/TTS/STT
# components to replace the stubs.

from __future__ import annotations

import math
import random
import time
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

import numpy as np


# -----------------------------
# Utilities
# -----------------------------

def softmax(x: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    x = x / max(temperature, 1e-9)
    x = x - np.max(x)
    e = np.exp(x)
    return e / (np.sum(e) + 1e-12)


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)


def levenshtein(a: List[str], b: List[str]) -> int:
    """Edit distance for word sequences (simple dynamic programming)."""
    n, m = len(a), len(b)
    dp = list(range(m + 1))
    for i in range(1, n + 1):
        prev = dp[:]
        dp[0] = i
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[j] = min(
                dp[j - 1] + 1,        # insertion
                prev[j] + 1,           # deletion
                prev[j - 1] + cost    # substitution
            )
    return dp[m]


# -----------------------------
# Data structures
# -----------------------------

@dataclass
class IntervalObservation:
    """
    Represents what STT observed in a spoken interval while the model was speaking.
    We store:
    - observed words
    - timestamps per word (relative to interval start)
    - optional confidence per word
    """
    words: List[str]
    t_rel: List[float]               # length matches words
    conf: Optional[List[float]] = None


@dataclass
class IntervalPlan:
    """
    The model's intended utterance plan for an interval.
    """
    planned_words: List[str]
    planned_t: List[float]          # intended times for each planned word


@dataclass
class CorrelationResult:
    """
    Correlation and alignment output.
    """
    best_alignment: List[Tuple[int, int]]  # list of (planned_index, observed_index)
    score: float
    drift_estimate: float                   # how much observed timing deviates
    edit_distance: int


# -----------------------------
# Self Speech Fingerprinting
# -----------------------------

class SelfSpeechFingerprint:
    """
    Stores an evolving embedding of the model's own speech pattern.
    In practice you'd use:
      - style features (prosody, cadence)
      - lexical habits (function words, punctuation)
      - time dynamics (pauses, word duration distribution)
    Here we approximate:
      - lexical centroid in a small feature space
      - timing signature (mean/variance + rhythm histogram)
    """

    def __init__(
        self,
        vocab: Optional[List[str]] = None,
        dim: int = 64,
        smoothing: float = 0.15,
        seed: int = 0
    ):
        self.rng = random.Random(seed)
        self.dim = dim
        self.smoothing = smoothing

        # "Lexical dictionary" for a lightweight embedding.
        self.vocab = vocab or []
        self.vocab_index = {w: i for i, w in enumerate(self.vocab)}

        # Running style stats
        self.lex_centroid = np.zeros(self.dim, dtype=np.float32)
        self.t_mu = 0.0
        self.t_var = 1.0
        self.armed = False

    def _hash_word(self, w: str) -> np.ndarray:
        """
        Deterministic pseudo-embedding for a word.
        Replace with real embeddings in production.
        """
        h = abs(hash(w)) % (10**9)
        # Create a smooth random vector from hash
        self.rng.seed(h)
        v = np.array([self.rng.uniform(-1, 1) for _ in range(self.dim)], dtype=np.float32)
        # Normalize
        v = v / (np.linalg.norm(v) + 1e-12)
        return v

    def update(self, planned_words: List[str], observed_words: List[str], obs_t: List[float]) -> None:
        """
        Update the self fingerprint based on what was planned and what was observed.
        Online update simulates “recognizing its own individual speech patterns”.
        """
        # Lexical style: centroid of word embeddings (intersection encourages self-consistency)
        observed_set = set(observed_words)
        used_words = [w for w in planned_words if w in observed_set] or observed_words

        if not used_words:
            return

        lexical_vecs = np.stack([self._hash_word(w) for w in used_words], axis=0)
        new_centroid = np.mean(lexical_vecs, axis=0)

        # Timing signature
        if obs_t:
            t_mu_new = float(np.mean(obs_t))
            t_var_new = float(np.var(obs_t) + 1e-6)
        else:
            t_mu_new, t_var_new = self.t_mu, self.t_var

        if not self.armed:
            self.lex_centroid = new_centroid
            self.t_mu, self.t_var = t_mu_new, t_var_new
            self.armed = True
        else:
            alpha = self.smoothing
            self.lex_centroid = (1 - alpha) * self.lex_centroid + alpha * new_centroid
            self.t_mu = (1 - alpha) * self.t_mu + alpha * t_mu_new
            self.t_var = (1 - alpha) * self.t_var + alpha * (t_var_new - self.t_var)

    def lexical_match_score(self, planned_words: List[str], observed_words: List[str]) -> float:
        """
        Score how consistent observed words are with planned words under self style.
        We blend:
          - direct overlap
          - embedding similarity of observed lexical centroid
        """
        if not planned_words or not observed_words:
            return 0.0

        overlap = len(set(planned_words) & set(observed_words))
        overlap_norm = overlap / max(1, len(planned_words))

        observed_centroid = np.mean(np.stack([self._hash_word(w) for w in observed_words]), axis=0)
        embed_sim = cosine(self.lex_centroid, observed_centroid)

        # Weighted combination (tunable)
        return float(0.6 * overlap_norm + 0.4 * (embed_sim * 0.5 + 0.5))  # map sim to [0,1] approx

    def timing_match_score(self, planned_t: List[float], observed_t: List[float]) -> Tuple[float, float]:
        """
        Time-aware score:
          - compare observed mean/variance against learned signature
          - also compute drift as mean difference after coarse alignment
        """
        if not observed_t or not planned_t:
            return 0.0, 0.0

        o_mu = float(np.mean(observed_t))
        o_var = float(np.var(observed_t) + 1e-6)

        # Drift: difference in means
        drift = o_mu - float(np.mean(planned_t))

        # Score consistency with learned timing signature:
        # (Negative squared error turned into a smooth score)
        d_mu = (o_mu - self.t_mu)
        d_var = (o_var - self.t_var)

        # scale heuristics
        s = math.exp(-0.5 * ((d_mu**2) / (self.t_var + 1e-6) + (d_var**2) / (self.t_var + 1e-6)))
        return float(s), float(drift)


# -----------------------------
# Streaming Correlation Engine
# -----------------------------

class StreamingSelfCorrelator:
    """
    Core idea:
      - For each spoken interval, correlate planned word positions with observed word positions.
      - Use time-aware lexical scoring + small edit penalties.
      - Maintain continuity across intervals using a “carry state”.
    """

    def __init__(self, fingerprint: SelfSpeechFingerprint, beam: int = 8, word_drop_penalty: float = 0.35):
        self.fp = fingerprint
        self.beam = beam
        self.word_drop_penalty = word_drop_penalty

        # Carry state across intervals:
        self.carry_last_planned: List[str] = []
        self.carry_last_observed: List[str] = []
        self.carry_last_t: List[float] = []
        self.history_scores: List[float] = []

    def _align_with_scoring(
        self,
        planned_words: List[str],
        planned_t: List[float],
        obs: IntervalObservation
    ) -> CorrelationResult:
        """
        Align planned word indices to observed indices.
        We do a simple best-effort monotonic alignment with beam search.
        """
        obs_words = obs.words
        obs_t = obs.t_rel
        conf = obs.conf

        n = len(planned_words)
        m = len(obs_words)

        if n == 0 or m == 0:
            return CorrelationResult(best_alignment=[], score=0.0, drift_estimate=0.0,
                                      edit_distance=levenshtein(planned_words, obs_words))

        # Timing score uses global stats; alignment uses local token agreement.
        global_lex = self.fp.lexical_match_score(planned_words, obs_words)
        global_time_score, drift = self.fp.timing_match_score(planned_t, obs_t)

        # Beam search for monotonic alignment:
        # state: (i, j) next indices to consider, with partial alignment and score
        # We allow skipping planned (drop) and skipping observed (insert).
        BeamState = Tuple[int, int, List[Tuple[int, int]], float]  # i, j, align, score

        start: BeamState = (0, 0, [], 0.0)
        beam: List[BeamState] = [start]

        def word_score(pi: int, oj: int) -> float:
            w_p = planned_words[pi]
            w_o = obs_words[oj]
            # lexical agreement
            lex_eq = 1.0 if w_p == w_o else 0.0
            # timing agreement local (difference in intended vs observed word time)
            dt = planned_t[pi] - obs_t[oj]
            # convert to smooth local match
            time_local = math.exp(-(dt * dt) / (0.5 + (self.fp.t_var + 1e-6)))
            # confidence weighting if available
            c = conf[oj] if conf is not None else 0.9
            return c * (0.65 * lex_eq + 0.35 * time_local)

        for _step in range(n + m):
            new_beam: List[BeamState] = []
            for (i, j, align, sc) in beam:
                # If we've exhausted, keep
                if i >= n and j >= m:
                    new_beam.append((i, j, align, sc))
                    continue

                # Option 1: match planned[i] with observed[j]
                if i < n and j < m:
                    s_add = word_score(i, j)
                    new_beam.append((i + 1, j + 1, align + [(i, j)], sc + s_add))

                # Option 2: skip planned word (drop)
                if i < n:
                    new_beam.append((i + 1, j, align, sc - self.word_drop_penalty))

                # Option 3: skip observed word (insertion / STT artifact)
                if j < m:
                    new_beam.append((i, j + 1, align, sc - 0.25))

            # prune
            new_beam.sort(key=lambda x: x[3], reverse=True)
            beam = new_beam[: self.beam]

            # Early break if top beam is fully consumed
            if beam and beam[0][0] >= n and beam[0][1] >= m:
                break

        best = beam[0]
        _, _, alignment, local_score = best

        # Combine:
        # - local monotonic alignment score normalized
        # - global lexical + timing consistency
        # - edit distance as a penalty
        edit_d = levenshtein(planned_words, obs_words)
        local_norm = local_score / max(1, len(alignment))

        score = (
            0.35 * local_norm +
            0.35 * global_lex +
            0.30 * global_time_score
        )
        score = float(score * math.exp(-0.15 * edit_d))

        return CorrelationResult(
            best_alignment=alignment,
            score=score,
            drift_estimate=float(drift),
            edit_distance=edit_d
        )

    def correlate_interval(self, plan: IntervalPlan, obs: IntervalObservation) -> CorrelationResult:
        """
        Correlate planned vs observed within this interval.
        Update fingerprint after correlation to simulate self-recognition.
        """
        res = self._align_with_scoring(plan.planned_words, plan.planned_t, obs)

        # Update fingerprint online using planned/observed/timing
        self.fp.update(plan.planned_words, obs.words, obs.t_rel)

        # Carry continuity
        self.carry_last_planned = plan.planned_words
        self.carry_last_observed = obs.words
        self.carry_last_t = obs.t_rel

        self.history_scores.append(res.score)
        return res


# -----------------------------
# Simulation (replace with real streaming I/O)
# -----------------------------

def simulate_interval(planned_words: List[str], base_dt: float, t_jitter: float, drop_p: float, insert_p: float) -> IntervalObservation:
    """
    Fake STT-like interval:
      - Planned words may drop
      - Extra insert words may appear
      - Observed timestamps jitter
    """
    obs_words = []
    obs_t = []
    conf = []

    t = 0.0
    for w in planned_words:
        t += base_dt
        if random.random() < drop_p:
            continue
        obs_words.append(w)
        obs_t.append(t + random.uniform(-t_jitter, t_jitter))
        conf.append(random.uniform(0.75, 0.98))

    # Insert spurious words
    if random.random() < insert_p:
        spurious = random.choice(["um", "like", "actually", "right", "so"])
        t_ins = (obs_t[-1] + base_dt) if obs_t else base_dt
        obs_words.append(spurious)
        obs_t.append(t_ins + random.uniform(-t_jitter, t_jitter))
        conf.append(random.uniform(0.55, 0.85))

    # Sort by time for realism
    order = np.argsort(obs_t).tolist()
    obs_words = [obs_words[i] for i in order]
    obs_t = [obs_t[i] for i in order]
    conf = [conf[i] for i in order]

    return IntervalObservation(words=obs_words, t_rel=obs_t, conf=conf)


def demo():
    random.seed(42)
    np.random.seed(42)

    fp = SelfSpeechFingerprint(dim=48, smoothing=0.2, seed=7)
    correlator = StreamingSelfCorrelator(fp, beam=10)

    # Pretend this is what the LLM plans to say across intervals.
    # Each interval is part of one continuous utterance.
    utterance = "I recognize my own phrasing patterns and correlate words across speaking intervals"
    tokens = utterance.split()

    # Split into intervals (streaming)
    intervals = []
    k = 0
    while k < len(tokens):
        step = random.choice([4, 5, 6])
        part = tokens[k:k + step]
        k += step
        # Intended timing: equal spacing
        base_dt = 0.33
        planned_t = [base_dt * (i + 1) for i in range(len(part))]
        intervals.append((IntervalPlan(planned_words=part, planned_t=planned_t), base_dt))

    print("=== Streaming Self-Correlation Demo ===")
    for idx, (plan, base_dt) in enumerate(intervals):
        obs = simulate_interval(
            plan.planned_words,
            base_dt=base_dt,
            t_jitter=0.07,
            drop_p=0.12,
            insert_p=0.25
        )
        res = correlator.correlate_interval(plan, obs)
        print(f"\n[Interval {idx}]")
        print(f"Planned : {' '.join(plan.planned_words)}")
        print(f"Observed: {' '.join(obs.words)}")
        print(f"Score   : {res.score:.4f}")
        print(f"Drift   : {res.drift_estimate:+.4f}")
        print(f"EditDist: {res.edit_distance}")
        print(f"Align   : {res.best_alignment}")

    print("\nHistory scores:", [round(s, 4) for s in correlator.history_scores])


if __name__ == "__main__":
    demo()
