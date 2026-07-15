# spoken_attention_dialogue_llm.py
"""
A small, game-design-friendly simulation of an LLM that supports:
1) Spoken Attention: attention explicitly conditioned on an audio-derived
   "speech embedding" stream (e.g., phonemes/prosody features).
2) Spoken Dialogue: turn-taking with dialogue state, emotion/prosody control,
   and response generation over a token stream.

This is a *software concept* (not a full neural model). It shows the
mechanics you’d wire into a real system:
- build per-turn "audio/speech" embeddings
- compute attention weights over time-aligned speech segments
- generate a response conditioned on both text context and speech embeddings
- track state for dialogue + turn-taking

Run:
  python spoken_attention_dialogue_llm.py
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import math
import random
import time


# -----------------------------
# Utilities
# -----------------------------
def softmax(xs: List[float], temperature: float = 1.0) -> List[float]:
    t = max(1e-8, float(temperature))
    m = max(xs) / t
    exps = [math.exp((x / t) - m) for x in xs]
    s = sum(exps) + 1e-12
    return [e / s for e in exps]


def dot(a: List[float], b: List[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def l2norm(x: List[float]) -> float:
    return math.sqrt(sum(v * v for v in x)) + 1e-12


def cosine_sim(a: List[float], b: List[float]) -> float:
    return dot(a, b) / (l2norm(a) * l2norm(b))


def seeded_noise(seed: int, dim: int) -> List[float]:
    rng = random.Random(seed)
    return [rng.uniform(-1.0, 1.0) for _ in range(dim)]


# -----------------------------
# "Audio" / Speech embedding concept
# -----------------------------
@dataclass
class SpeechSegment:
    """
    Represents a short time window of speech audio, but in this simulation
    we store an embedding vector extracted from speech features.

    In a real system, this might come from:
      - MFCC / prosody features -> learned projection
      - wav2vec / HuBERT / whisper encoder hidden states
      - a multilingual speech embedding model
    """
    t0: float
    t1: float
    label: str  # "phoneme-like" token or prosody tag (conceptual)
    embedding: List[float]


@dataclass
class SpeechStream:
    segments: List[SpeechSegment]

    def window(self, t_start: float, t_end: float) -> "SpeechStream":
        segs = [s for s in self.segments if not (s.t1 < t_start or s.t0 > t_end)]
        return SpeechStream(segs)


# -----------------------------
# Spoken Attention core
# -----------------------------
@dataclass
class SpokenAttention:
    """
    Spoken attention: attention over *speech segments* aligned to the
    current decoding step.

    In a real LLM, "queries" come from the decoder hidden state.
    Here we simulate:
      - query vector from current text context + dialogue state
      - keys/values from speech embeddings
      - attention weights = softmax(score(query, key) + alignment_bias)
      - response conditioning = weighted sum of speech values
    """
    dim: int = 16

    def query_from_context(
        self,
        text_context_embedding: List[float],
        dialogue_state_embedding: List[float],
        decoding_step: int,
    ) -> List[float]:
        # Simple composition of embeddings with a small time-dependent drift.
        drift = seeded_noise(decoding_step + 1337, self.dim)
        q = [
            0.60 * text_context_embedding[i]
            + 0.35 * dialogue_state_embedding[i]
            + 0.05 * drift[i]
            for i in range(self.dim)
        ]
        # Normalize-ish
        n = l2norm(q)
        return [v / n for v in q]

    def attend_to_speech(
        self,
        query: List[float],
        speech_stream: SpeechStream,
        alignment_preference: Optional[Tuple[float, float]] = None,
        temperature: float = 0.75,
    ) -> Tuple[List[float], List[float]]:
        """
        Returns:
          - attention weights over segments
          - aggregated speech context embedding (weighted sum of embeddings)
        """
        if not speech_stream.segments:
            # If no speech, return zeros
            agg = [0.0 for _ in range(self.dim)]
            return [], agg

        # alignment_preference: (t_start, t_end) that biases attention to a time band
        if alignment_preference is None:
            t_start, t_end = (speech_stream.segments[0].t0, speech_stream.segments[-1].t1)
        else:
            t_start, t_end = alignment_preference

        keys = [s.embedding for s in speech_stream.segments]
        # For simplicity, we use embeddings directly as values too.
        values = keys

        scores: List[float] = []
        for idx, k in enumerate(keys):
            base = cosine_sim(query, k)

            # Soft alignment bias: prefer segments inside the band.
            mid = 0.5 * (speech_stream.segments[idx].t0 + speech_stream.segments[idx].t1)
            center = 0.5 * (t_start + t_end)
            band_half = max(1e-6, 0.5 * (t_end - t_start))
            dist = abs(mid - center)
            bias = math.exp(- (dist / band_half) ** 2)  # 0..1

            scores.append(base + 0.75 * (bias - 0.5))

        weights = softmax(scores, temperature=temperature)

        agg = [0.0 for _ in range(self.dim)]
        for w, v in zip(weights, values):
            for i in range(self.dim):
                agg[i] += w * v[i]
        return weights, agg


# -----------------------------
# Spoken dialogue state + generation
# -----------------------------
@dataclass
class DialogueTurn:
    speaker: str  # "user" / "assistant"
    text: str
    # In a real system, speech_audio would be raw audio; here we store segments.
    speech: Optional[SpeechStream] = None
    # Emotion/prosody tags, conceptual
    prosody: Dict[str, float] = field(default_factory=dict)


@dataclass
class DialogueState:
    """
    Dialogue state tracked across turns.
    """
    turns: List[DialogueTurn] = field(default_factory=list)
    # Global "mood" embedding-like scalars (conceptual)
    affect: Dict[str, float] = field(default_factory=lambda: {"warmth": 0.4, "urgency": 0.2, "calm": 0.5})

    def to_embedding(self, dim: int) -> List[float]:
        # Map affect scalars + turn count into a small vector.
        warmth = self.affect.get("warmth", 0.4)
        urgency = self.affect.get("urgency", 0.2)
        calm = self.affect.get("calm", 0.5)
        nturn = len(self.turns)

        # Build a deterministic vector shaped by these scalars.
        v = seeded_noise(nturn + 7, dim)
        out = []
        for i in range(dim):
            out.append(
                0.50 * v[i]
                + 0.25 * math.tanh(2.0 * warmth - 0.6)
                + 0.15 * math.tanh(2.0 * calm - 1.0)
                + 0.10 * math.tanh(2.0 * urgency - 0.5)
            )
        # Normalize-ish
        n = l2norm(out)
        return [x / n for x in out]


# -----------------------------
# Toy token generation (conceptual)
# -----------------------------
@dataclass
class ToyTokenizer:
    """
    Minimal tokenizer concept for a demo. For real LLMs, you'd use the model's tokenizer.
    """
    vocab: List[str] = field(default_factory=lambda: [
        "hello", "hey", "i", "you", "we", "can", "could", "should", "tell", "me",
        "your", "thoughts", "now", "today", "listen", "speak", "softly", "clearly",
        "i'm", "sorry", "sure", "okay", "but", "and", "because", "so", "therefore",
        "the", "answer", "is", "not", "yet", "ready", "calm", "warm", "urgent",
        "let's", "begin", "dialogue", "attention", "spoken", "context", "response",
        ".", "!", "?"
    ])

    def embed_text(self, text: str, dim: int = 16) -> List[float]:
        # Bag-of-words into deterministic embedding vector.
        seed = hash(text) & 0xFFFFFFFF
        base = seeded_noise(seed, dim)
        counts = [0.0] * dim
        words = text.lower().split()
        for w in words:
            idx = abs(hash(w)) % dim
            counts[idx] += 1.0
        v = [base[i] * 0.35 + counts[i] * 0.15 for i in range(dim)]
        n = l2norm(v)
        return [x / n for x in v]

    def detokenize(self, toks: List[str]) -> str:
        s = " ".join(toks)
        # crude punctuation cleanup
        s = s.replace(" .", ".").replace(" !", "!").replace(" ?", "?")
        return s


# -----------------------------
# SpokenDialogueLLM (concept)
# -----------------------------
@dataclass
class SpokenDialogueLLM:
    attention: SpokenAttention
    tokenizer: ToyTokenizer
    dim: int = 16
    max_steps: int = 18

    def _simulate_speech_embedding(self, text: str, num_segments: int, t0: float = 0.0, dt: float = 0.15) -> SpeechStream:
        """
        Convert text into a pseudo speech stream with phoneme/prosody-like segment embeddings.
        """
        labels = ["PHN_A", "PHN_E", "PHN_I", "PHN_O", "PHN_U", "PROS_Calm", "PROS_Urgent", "PROS_Warm", "SIL"]
        rng = random.Random(hash(text) & 0xFFFFFFFF)
        segs = []
        for i in range(num_segments):
            label = rng.choice(labels)
            seg_seed = (hash(text) + i * 9973) & 0xFFFFFFFF
            emb = seeded_noise(seg_seed, self.dim)
            # slight drift based on "text features"
            if "?" in text:
                emb = [x + 0.12 for x in emb]
            segs.append(SpeechSegment(t0=t0 + i * dt, t1=t0 + (i + 1) * dt, label=label, embedding=emb))
        return SpeechStream(segs)

    def _next_response_tokens(
        self,
        decoded_text_context: str,
        state: DialogueState,
        speech_context: List[float],
        step: int,
        temperature: float = 0.9,
    ) -> List[str]:
        """
        Toy "decoder": selects a short continuation based on speech_context + state.
        """
        # Build a lightweight score over a subset of vocab.
        # In a real model, you'd compute logits from hidden states.
        affect = state.affect
        warmth = affect["warmth"]
        urgency = affect["urgency"]
        calm = affect["calm"]

        speech_strength = l2norm(speech_context)
        speech_norm = speech_strength / (abs(speech_strength) + 1e-9)  # ~1

        # Candidate tokens.
        candidates = [
            "listen", "speak", "softly", "clearly", "calm", "warm", "urgent",
            "sure", "okay", "but", "and", "because", "so", "therefore",
            "the", "answer", "is", "not", "yet", "ready", "dialogue", "attention"
        ]
        punctuation = [".", "!", "?"]
        # Bias punctuation based on urgency.
        p_temp = max(0.2, min(1.5, 1.2 - urgency))

        # Convert speech_context into an indexy preference.
        idx_bias = abs(int(10 * speech_norm + 100 * warmth - 70 * urgency + step)) % len(candidates)

        # Generate one token.
        scores = []
        for j, tok in enumerate(candidates):
            base = 0.2 + 0.05 * math.sin(0.7 * step + j)
            tok_bias = 0.0
            if tok == "warm":
                tok_bias = 0.35 * warmth
            elif tok == "calm":
                tok_bias = 0.35 * calm
            elif tok == "urgent":
                tok_bias = 0.40 * urgency
            elif tok in ("softly", "clearly"):
                tok_bias = 0.15 * (calm if tok == "softly" else (1 - calm))
            elif tok == "listen":
                tok_bias = 0.25 * (1 - urgency) + 0.15 * warmth
            elif tok == "speak":
                tok_bias = 0.25 * urgency + 0.10 * (1 - calm)
            # positional bias
            if j == idx_bias:
                tok_bias += 0.35

            scores.append(base + tok_bias + 0.03 * dot(speech_context, seeded_noise(j + step, self.dim)))

        probs = softmax(scores, temperature=temperature)
        tok1 = candidates[probs.index(max(probs))]

        # Add a punctuation token sometimes.
        if step >= self.max_steps - 3 or random.random() < 0.18 + 0.08 * urgency:
            tok2 = random.choice(punctuation)
            return [tok1, tok2]

        return [tok1]

    def respond(self, user_turn: DialogueTurn, state: Optional[DialogueState] = None) -> Tuple[str, DialogueState]:
        """
        One-turn response with spoken attention.
        """
        if state is None:
            state = DialogueState()

        # Update state with user turn.
        state.turns.append(user_turn)

        # Compose text context embedding from last N user/assistant texts.
        recent = state.turns[-4:]
        context_text = " ".join(t.text for t in recent)
        text_ctx_emb = self.tokenizer.embed_text(context_text, dim=self.dim)

        state_emb = state.to_embedding(self.dim)

        # Speech stream: use user speech if provided; else synthesize from text.
        if user_turn.speech is None:
            speech = self._simulate_speech_embedding(user_turn.text, num_segments=10)
        else:
            speech = user_turn.speech

        # Adjust affect heuristically from prosody tags.
        # (In a real system you'd do this from acoustic features.)
        if user_turn.prosody:
            state.affect["warmth"] = float(0.7 * state.affect["warmth"] + 0.3 * user_turn.prosody.get("warmth", state.affect["warmth"]))
            state.affect["urgency"] = float(0.7 * state.affect["urgency"] + 0.3 * user_turn.prosody.get("urgency", state.affect["urgency"]))
            state.affect["calm"] = float(0.7 * state.affect["calm"] + 0.3 * user_turn.prosody.get("calm", state.affect["calm"]))

        # Spoken attention: for each decoding step, attend to a moving time window.
        toks: List[str] = []
        decoded_context = context_text

        for step in range(self.max_steps):
            # Choose a time alignment band that shifts forward through the speech stream.
            if speech.segments:
                t_min = speech.segments[0].t0
                t_max = speech.segments[-1].t1
                span = max(0.02, (t_max - t_min) * 0.40)
                center = t_min + (t_max - t_min) * (step / max(1, self.max_steps - 1))
                band = (center - span / 2, center + span / 2)
            else:
                band = None

            query = self.attention.query_from_context(
                text_context_embedding=text_ctx_emb,
                dialogue_state_embedding=state_emb,
                decoding_step=step,
            )

            weights, speech_ctx = self.attention.attend_to_speech(
                query=query,
                speech_stream=speech,
                alignment_preference=band,
                temperature=0.8,
            )

            # Optionally decay/modify affect based on attention entropy (conceptual).
            if weights:
                entropy = -sum(w * math.log(w + 1e-12) for w in weights)
                # High entropy -> uncertain -> slightly more calm, less urgency.
                state.affect["calm"] = float(0.98 * state.affect["calm"] + 0.02 * min(1.0, entropy / 3.0))
                state.affect["urgency"] = float(0.98 * state.affect["urgency"] + 0.02 * (1.0 - min(1.0, entropy / 3.0)))

            # Generate next token(s).
            next_toks = self._next_response_tokens(
                decoded_text_context=decoded_context,
                state=state,
                speech_context=speech_ctx,
                step=step,
            )

            toks.extend(next_toks)
            decoded_context = decoded_context + " " + " ".join(next_toks)

            # Stop if punctuation ends.
            if any(t in [".", "!", "?"] for t in next_toks):
                break

        response_text = self.tokenizer.detokenize(toks).strip()

        # Add assistant turn.
        state.turns.append(DialogueTurn(speaker="assistant", text=response_text))
        return response_text, state


# -----------------------------
# Demo
# -----------------------------
def demo():
    tokenizer = ToyTokenizer()
    attention = SpokenAttention(dim=16)
    llm = SpokenDialogueLLM(attention=attention, tokenizer=tokenizer, dim=16, max_steps=16)

    user = DialogueTurn(
        speaker="user",
        text="Hey, are you listening to my words or my tone?",
        speech=None,  # let it synthesize speech segments from text
        prosody={"warmth": 0.65, "urgency": 0.25, "calm": 0.55},
    )

    response, state = llm.respond(user)
    print("USER: ", user.text)
    print("ASSISTANT:", response)
    print("\n--- Dialogue turns ---")
    for t in state.turns:
        print(f"{t.speaker.upper()}: {t.text}")


if __name__ == "__main__":
    demo()
