"""
llm_fluency.py

A compact, game-design-friendly Python module that models an LLM as:
  - a token generator
  - optimized for *spoken fluency* (prosody + cadence + repairability)
  - with a lightweight “conversation state” and “self-repair” loop

No external services required. This is a conceptual simulator that you can
wire to a real model later (drop-in adapter class included).
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple


# -----------------------------
# Core data structures
# -----------------------------

@dataclass
class Turn:
    role: str  # "user" | "assistant" | "system"
    text: str


@dataclass
class FluencyProfile:
    # Prosody/cadence targets for spoken delivery
    target_sentence_length: Tuple[int, int] = (8, 16)  # words per sentence
    target_pause_rate: float = 0.12  # expected commas/pauses cadence
    disfluency_budget: float = 0.06   # allowed filler/restarts ratio
    repair_aggressiveness: float = 0.65  # how hard we self-correct

    # Style knobs (game-design levers)
    warmth: float = 0.55  # helpfulness tone
    clarity: float = 0.75 # lexical simplicity
    concision: float = 0.50


@dataclass
class SpokenFluencyState:
    # Hyper-compact conversation state
    turn_index: int = 0
    last_text: str = ""
    # A “semantic memory” placeholder (could be embeddings later)
    semantic_anchor: float = 0.0
    # Repair loop tracking
    repair_count: int = 0


# -----------------------------
# Tokenization (simple)
# -----------------------------

def simple_tokenize(text: str) -> List[str]:
    """
    A deliberately simple tokenizer for simulation.
    Replace with your tokenizer for real usage.
    """
    # Keep punctuation as tokens
    tokens: List[str] = []
    buf = ""
    for ch in text:
        if ch.isalnum() or ch in ["'", "_"]:
            buf += ch
        else:
            if buf:
                tokens.append(buf)
                buf = ""
            if not ch.isspace():
                tokens.append(ch)
    if buf:
        tokens.append(buf)
    return tokens


def detokenize(tokens: List[str]) -> str:
    """
    Simple detokenizer that spacing-aware joins tokens.
    """
    out = []
    no_space_before = {",", ".", "!", "?", ":", ";", ")", "]", "}"}
    no_space_after = {"(", "[", "{", '"'}
    for i, t in enumerate(tokens):
        if i == 0:
            out.append(t)
            continue
        prev = tokens[i - 1]
        if t in no_space_before or prev in no_space_after:
            out.append(t)
        else:
            out.append(" " + t)
    return "".join(out)


# -----------------------------
# Fluency scoring
# -----------------------------

PUNCT_SENT = {".", "!", "?"}
PUNCT_PAUSE = {",", ";", ":"}

FILLERS = {"um", "uh", "like", "you know", "actually"}  # conceptual filler set


def word_count(text: str) -> int:
    return sum(1 for w in text.replace("\n", " ").split() if w.strip())


def sentence_count(text: str) -> int:
    c = 0
    for ch in text:
        if ch in ".!?":
            c += 1
    # If no ending punctuation, treat as 1 sentence (spoken fragment)
    return max(1, c)


def split_sentences(text: str) -> List[str]:
    # Very lightweight split for simulation
    s = text.strip()
    if not s:
        return []
    parts = []
    cur = ""
    for ch in s:
        cur += ch
        if ch in ".!?":
            parts.append(cur.strip())
            cur = ""
    if cur.strip():
        parts.append(cur.strip())
    return parts


def fluency_score(text: str, profile: FluencyProfile, state: SpokenFluencyState) -> float:
    """
    Higher is better. Built from spoken-language heuristics:
      - cadence: target pauses punctuation density
      - sentence length: avoid too short/long runs
      - filler/disfluency budget
      - repair: penalize obvious contradictions / repeated fragments
    """
    tokens = simple_tokenize(text)
    words = [t for t in tokens if t.isalnum() or ("'" in t)]
    wc = max(1, len(words))

    # Cadence / pause rate proxy using punctuation frequency
    pause_punct = sum(1 for t in tokens if t in PUNCT_PAUSE)
    pause_rate = pause_punct / wc

    # Sentence length proxy
    sents = split_sentences(text)
    sent_lens = [max(1, word_count(s)) for s in sents]
    avg_len = sum(sent_lens) / len(sent_lens)

    lo, hi = profile.target_sentence_length
    # Gaussian-ish penalty around [lo, hi]
    if avg_len < lo:
        len_pen = ((lo - avg_len) / max(1.0, lo)) ** 2
    elif avg_len > hi:
        len_pen = ((avg_len - hi) / max(1.0, hi)) ** 2
    else:
        len_pen = 0.0

    # Filler penalty
    filler_hits = 0
    lower = text.lower()
    for f in FILLERS:
        if f in lower:
            filler_hits += 1
    disfluency_ratio = filler_hits / max(1.0, sentence_count(text))

    # Repetition penalty (very rough)
    # If a short fragment repeats, that's often “spoken repair noise”
    reps = 0
    if len(words) >= 10:
        window = words[-5:]
        phrase = " ".join(window[:3]).lower()
        if phrase and phrase in lower:
            reps += 1

    # Repair count: we prefer minimal repair loops
    repair_pen = 0.05 * state.repair_count

    # Score components
    cadence_target = profile.target_pause_rate
    cadence_pen = ((pause_rate - cadence_target) / max(1e-6, cadence_target)) ** 2

    score = 1.0
    score -= 1.2 * cadence_pen
    score -= 1.0 * len_pen
    score -= 1.4 * (disfluency_ratio / max(1e-6, profile.disfluency_budget))
    score -= 0.35 * reps
    score -= repair_pen

    # Make score positive-ish
    return float(score)


# -----------------------------
# A “spoken fluent” generator
# -----------------------------

@dataclass
class GenerationConfig:
    max_tokens: int = 80
    temperature: float = 0.9
    top_k: int = 20
    # Fluency steering strength
    fluency_weight: float = 1.1
    repair_steps: int = 2


class BaseLLMAdapter:
    """
    Adapter interface. Replace this with a real model.
    The simulator uses internal templates.
    """

    def propose_next_tokens(self, prompt: str, context: Dict) -> List[Tuple[str, float]]:
        """
        Return a list of (token, logit_score). The generator will sample.
        """
        raise NotImplementedError


class TemplateFluentAdapter(BaseLLMAdapter):
    """
    A deterministic-ish adapter that produces spoken-like continuations.
    Designed to demonstrate "spoken fluency" without external dependencies.
    """

    def propose_next_tokens(self, prompt: str, context: Dict) -> List[Tuple[str, float]]:
        last_text = context.get("last_text", "").lower()

        # Very small “behavioral policy”
        if "how" in last_text or "what" in last_text:
            candidates = [("I", 1.0), ("So", 0.7), ("First", 0.9), ("Here", 0.8)]
        elif "?" in prompt or prompt.strip().endswith("?"):
            candidates = [("Sure", 1.1), ("Okay", 0.9), ("Right", 0.8), ("Let", 0.6)]
        else:
            candidates = [("Well", 0.9), ("Basically", 0.7), ("So", 0.95), ("Look", 0.6)]

        # Add function words and punctuation
        fillerish = [(",", 0.55), (";", 0.25)]
        connect = [("you", 0.7), ("we", 0.65), ("can", 0.8), ("just", 0.55), ("to", 0.6)]
        tail = [(".", 0.35), ("!", 0.10), ("?", 0.05)]

        # Return a merged candidate set
        out = {}
        for tok, sc in candidates + connect + tail + fillerish:
            out[tok] = out.get(tok, 0) + sc

        scored = sorted(out.items(), key=lambda x: x[1], reverse=True)
        # Provide top-ish tokens with pseudo logits
        return [(t, float(s)) for t, s in scored[:30]]


class SpokenFluencyLLM:
    """
    A conceptual LLM that optimizes for spoken fluency using:
      - sampling
      - fluency scoring
      - small repair loop
    """

    def __init__(self, adapter: BaseLLMAdapter, profile: FluencyProfile | None = None):
        self.adapter = adapter
        self.profile = profile or FluencyProfile()
        self.state = SpokenFluencyState()

    def _sample(self, candidates: List[Tuple[str, float]], cfg: GenerationConfig) -> str:
        # Convert "scores" to probabilities via softmax on logits-like scores
        scored = sorted(candidates, key=lambda x: x[1], reverse=True)
        scored = scored[: cfg.top_k]
        toks = [t for t, _ in scored]
        logits = [s / max(1e-6, cfg.temperature) for _, s in scored]

        # Softmax
        m = max(logits)
        exps = [math.exp(l - m) for l in logits]
        Z = sum(exps)
        probs = [e / Z for e in exps]

        r = random.random()
        acc = 0.0
        for t, p in zip(toks, probs):
            acc += p
            if r <= acc:
                return t
        return toks[-1]

    def generate(self, prompt: str, cfg: GenerationConfig | None = None) -> str:
        cfg = cfg or GenerationConfig()
        self.state.turn_index += 1
        self.state.repair_count = 0

        tokens: List[str] = []
        # Start with a short warm-up anchor
        seed = "Sure" if "?" in prompt else "Okay"
        tokens.extend(simple_tokenize(seed))
        self.state.last_text = detokenize(tokens)

        best_text = self.state.last_text
        best_score = fluency_score(best_text, self.profile, self.state)

        # Main generation
        for _ in range(cfg.max_tokens):
            context = {"last_text": self.state.last_text, "prompt": prompt}
            candidates = self.adapter.propose_next_tokens(prompt, context)
            nxt = self._sample(candidates, cfg)
            tokens.extend(simple_tokenize(nxt))
            text = detokenize(tokens)

            self.state.last_text = text
            sc = fluency_score(text, self.profile, self.state)
            if sc > best_score:
                best_score = sc
                best_text = text

            # Stop if we hit sentence punctuation a few times
            if any(p in tokens for p in [".", "!", "?"]) and len(simple_tokenize(text)) > 20:
                break

        # Repair loop: if fluency is low, slightly "rephrase"
        for _ in range(cfg.repair_steps):
            self.state.repair_count += 1
            # Heuristic repair: add a connective clause or short ending to improve cadence
            text = best_text
            sc = fluency_score(text, self.profile, self.state)
            if sc > 0.6:
                break

            # Perform a minimal spoken repair
            if not text.strip().endswith((".", "!", "?")):
                text = text.strip() + "."
            # Reduce filler if present
            for f in sorted(FILLERS, key=len, reverse=True):
                if f in text.lower():
                    # delete filler occurrences crudely
                    text = text.replace(f, "").replace("  ", " ").replace(" .", ".").strip()

            # Add a cadence-friendly comma if too sparse
            toks = simple_tokenize(text)
            wc = max(1, len([t for t in toks if t.isalnum() or ("'" in t)]))
            pause_punct = sum(1 for t in toks if t in PUNCT_PAUSE)
            if pause_punct / wc < self.profile.target_pause_rate / 2:
                # Insert comma after first clause marker if exists
                if "So" in text:
                    text = text.replace("So", "So,", 1)
                elif "Basically" in text:
                    text = text.replace("Basically", "Basically,", 1)

            new_sc = fluency_score(text, self.profile, self.state)
            if new_sc > best_score:
                best_score = new_sc
                best_text = text

        return best_text


# -----------------------------
# Example usage
# -----------------------------

def run_demo():
    adapter = TemplateFluentAdapter()
    llm = SpokenFluencyLLM(adapter)

    prompts = [
        "How do we improve spoken fluency in AI responses?",
        "What does self-repair mean for dialogue?",
        "Explain your idea in a natural, spoken way."
    ]

    for p in prompts:
        out = llm.generate(p, GenerationConfig(max_tokens=60, temperature=0.9))
        print("\nPROMPT:", p)
        print("OUTPUT:", out)


if __name__ == "__main__":
    run_demo()
