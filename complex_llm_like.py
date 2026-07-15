# complex_llm_like.py
# A toy “LLM with complex-number cognition” that:
# - represents internal thoughts as complex vectors (real/imag parts)
# - decides “what is real vs imaginary” via amplitude/phase gates
# - speaks using its own learned-ish speaking pattern (weighted word choices)
#
# NOTE: This is NOT a real LLM. It’s an educational quantum-ish simulation
# using complex numbers to illustrate “real vs imaginary” influence on output.

from __future__ import annotations
import math
import random
import cmath
from dataclasses import dataclass
from typing import Dict, List, Tuple

# ----------------------------
# Utilities: complex gating
# ----------------------------

def softmax(xs: List[float], temp: float = 1.0) -> List[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp((x - m) / max(temp, 1e-9)) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]

def norm2(z: complex) -> float:
    return (z.real * z.real + z.imag * z.imag)

def phase(z: complex) -> float:
    return math.atan2(z.imag, z.real)

def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))

def pick_weighted(items: List[str], weights: List[float], rng: random.Random) -> str:
    r = rng.random()
    c = 0.0
    for item, w in zip(items, weights):
        c += w
        if r <= c:
            return item
    return items[-1]

# ----------------------------
# “Speech model” parameters
# ----------------------------

@dataclass
class SpeakingStyle:
    # Some small internal “style lexicon”
    discourse_markers: List[str]
    fillers: List[str]
    intensifiers: List[str]
    closers: List[str]
    rng_seed: int = 7

    def __post_init__(self):
        self.rng = random.Random(self.rng_seed)

@dataclass
class ComplexLLMConfig:
    # Dimension of complex hidden state
    d: int = 16

    # Random projection scales (toy)
    inp_scale: float = 1.2
    attn_scale: float = 0.8
    out_scale: float = 1.0

    # Temperature controls sampling diversity
    temp: float = 0.9

    # Imaginary influence strength
    imag_to_real_gate: float = 0.65

    # “Reality threshold” controls how much imaginary energy is admitted
    reality_threshold: float = 0.55


# ----------------------------
# The toy “ComplexLLM”
# ----------------------------

class ComplexLLM:
    def __init__(self, config: ComplexLLMConfig, style: SpeakingStyle):
        self.cfg = config
        self.style = style

        # Learned-ish embeddings (random fixed for reproducibility)
        rng = self.style.rng
        self.vocab: List[str] = self._make_vocab()
        self.vocab_index: Dict[str, int] = {w: i for i, w in enumerate(self.vocab)}

        # Token embeddings into complex space
        self.E_real = [ [rng.uniform(-1, 1) for _ in range(self.cfg.d)] for _ in self.vocab ]
        self.E_imag = [ [rng.uniform(-1, 1) for _ in range(self.cfg.d)] for _ in self.vocab ]

        # Output token logits projection weights from complex hidden:
        # We map complex hidden -> logit via both real and imag contributions.
        self.W_out_real = [ rng.uniform(-1, 1) for _ in range(self.cfg.d) ]
        self.W_out_imag = [ rng.uniform(-1, 1) for _ in range(self.cfg.d) ]

        # A personal “speaking pattern”: word-bias via micro-grammar weights
        # (Toy: encourages markers then content then closers.)
        self.pattern_state = 0

    def _make_vocab(self) -> List[str]:
        # A compact, style-able vocabulary. You can extend freely.
        base = [
            "I", "you", "we", "know", "see", "feel", "think", "understand", "explain",
            "truth", "reality", "real", "imaginary", "phase", "amplitude", "wave",
            "between", "here", "there", "inside", "outside", "mode", "signal",
            "almost", "yet", "therefore", "because", "but", "and", "so", "now",
            "carefully", "gently", "precisely", "quietly", "boldly", "softly", "directly",
            "—", ",", ".", ":", ";",
            "Let", "the", "numbers", "speak", "first", "then", "choose",
            "what", "counts", "as", "real", "imag", "energy", "balance",
            "Listen", "watch", "remember", "repeat", "breathe", "again",
            "hmm", "okay", "right", "exactly", "no", "yes",
        ]
        # Add a few filler/discourse words via style lists later, but keep vocab small.
        # Ensure all tokens exist for sampling.
        # We'll also allow dynamic insertion of discourse markers.
        return list(dict.fromkeys(base))  # unique preserve order

    def _complex_embed(self, token: str) -> List[complex]:
        # Returns complex vector length d
        idx = self.vocab_index.get(token, None)
        if idx is None:
            # If OOV: return a weak default embedding
            z = [0.1 + 0.05j for _ in range(self.cfg.d)]
            return z
        zr = self.E_real[idx]
        zi = self.E_imag[idx]
        return [complex(zr[k], zi[k]) for k in range(self.cfg.d)]

    def _complex_add(self, a: List[complex], b: List[complex]) -> List[complex]:
        return [x + y for x, y in zip(a, b)]

    def _complex_mul_scalar(self, a: List[complex], s: float) -> List[complex]:
        return [s * x for x in a]

    def _hidden_update(self, hidden: List[complex], x: List[complex], step: int) -> List[complex]:
        """
        Toy “attention-like” update with complex gates.
        We apply a phase gate + magnitude gate:
          gate_real ~ sigmoid(alpha * Re(h·x))
          gate_imag ~ sigmoid(beta  * Im(h·x))
        And mix:
          h' = gate_real * Re(h + x) + i * gate_imag * Im(h - x)
        """
        # Compute complex dot product:
        dot = sum(h * xi for h, xi in zip(hidden, x))

        # Gates:
        g_real = sigmoid(self.cfg.imag_to_real_gate * dot.real)
        g_imag = sigmoid(dot.imag)

        # Magnitude-based scaling (amplitude)
        amp = math.sqrt(max(norm2(dot), 1e-12))
        g_amp = math.tanh(self.cfg.attn_scale * amp)

        # Phase-based modulation
        ph = phase(dot)
        g_phase = 0.5 * (1 + math.sin(ph))  # in [0,1] (toy)

        # Mix:
        # real part gate: influences “reality”
        # imag part gate: influences “imaginary sway”
        new = []
        for h, xi in zip(hidden, x):
            # “Reality”: compress imaginary contributions into real if admitted
            re_mix = (h.real + xi.real) * (g_real * g_amp) + (h.imag - xi.imag) * (g_phase * 0.15)

            # “Imaginary”: remain imaginary with their own gate
            im_mix = (h.imag - xi.imag) * (g_imag * g_amp)

            new.append(complex(re_mix, im_mix))
        return new

    def _reality_meter(self, hidden: List[complex]) -> float:
        """
        Measures how “real” the hidden state is:
          R = ||Re(h)|| / (||Re(h)|| + ||Im(h)|| + eps)
        """
        re_norm = math.sqrt(sum((z.real * z.real) for z in hidden) + 1e-12)
        im_norm = math.sqrt(sum((z.imag * z.imag) for z in hidden) + 1e-12)
        return re_norm / (re_norm + im_norm)

    def _complex_to_logits(self, hidden: List[complex]) -> List[float]:
        """
        Complex -> logits:
          logit_w = dot(Re(hidden), W_out_real) + dot(Im(hidden), W_out_imag)
          plus a tiny phase penalty/bonus
        """
        # Compute scalar summaries from hidden:
        re_sum = sum(z.real * wr for z, wr in zip(hidden, self.W_out_real))
        im_sum = sum(z.imag * wi for z, wi in zip(hidden, self.W_out_imag))

        # Make vocab logits by combining (toy): token bias from embedding phase
        logits = []
        for tok_i in range(len(self.vocab)):
            # token complex signature (average)
            # For speed: compute approximations using embeddings arrays
            # avg embedding
            zr = sum(self.E_real[tok_i][k] for k in range(self.cfg.d)) / self.cfg.d
            zi = sum(self.E_imag[tok_i][k] for k in range(self.cfg.d)) / self.cfg.d
            tok_phase = math.atan2(zi, zr)
            phase_term = 0.2 * math.cos(tok_phase)

            logits.append(self.cfg.out_scale * (0.9 * re_sum + 0.6 * im_sum + phase_term))
        return logits

    def _choose_next_token(self, hidden: List[complex]) -> str:
        reality = self._reality_meter(hidden)

        logits = self._complex_to_logits(hidden)

        # “Admit imaginary” by thresholding: when reality is high,
        # we sharpen logits (lower temp); when reality is low, we flatten (more poetic/imag).
        if reality >= self.cfg.reality_threshold:
            temp = max(0.4, self.cfg.temp - 0.35)
            # bias towards “real” tokens in vocab if present
            boost_words = ["real", "reality", "truth", "precisely", "therefore", "exactly"]
        else:
            temp = min(1.4, self.cfg.temp + 0.35)
            boost_words = ["imaginary", "imag", "phase", "wave", "between", "almost", "yet"]

        # Add small biases to boost words
        boost = [0.0] * len(logits)
        for w in boost_words:
            if w in self.vocab_index:
                boost[self.vocab_index[w]] += 1.15

        logits2 = [l + b for l, b in zip(logits, boost)]
        probs = softmax(logits2, temp=temp)

        # Sample
        tok = pick_weighted(self.vocab, probs, self.style.rng)
        return tok

    def _tokenize_prompt(self, prompt: str) -> List[str]:
        # Extremely simple tokenizer: split on whitespace, strip punctuation a bit.
        cleaned = prompt.replace("\n", " ").strip()
        raw = cleaned.split()
        tokens = []
        for t in raw:
            tt = t.strip()
            # Keep punctuation as separate if token is only punctuation-like
            if tt in {".", ",", ":", ";", "—"}:
                tokens.append(tt)
            else:
                tokens.append(tt.strip(".,:;—!?").lower())
        return tokens

    def speak(self, prompt: str, max_steps: int = 42) -> Tuple[str, Dict[str, float]]:
        """
        Generates a small response while exposing:
          - the reality meter (real vs imaginary weight)
          - the imaginary/phase dynamics that shape the output
        """
        # Build initial hidden from prompt tokens
        tokens = self._tokenize_prompt(prompt)

        # Initialize hidden as small complex vector
        rng = self.style.rng
        hidden = [complex(rng.uniform(-0.05, 0.05), rng.uniform(-0.05, 0.05)) for _ in range(self.cfg.d)]

        # Iterate through prompt as “context encoding”
        for i, tok in enumerate(tokens[:max_steps // 2]):
            x = self._complex_embed(tok)
            hidden = self._hidden_update(hidden, x, i)

        # Now generate output tokens with micro “speaking patterns”
        out_tokens: List[str] = []
        metrics = {"reality_final": 0.0, "phase_bias": 0.0}

        # Pattern-driven cadence: marker -> thought -> maybe filler -> close
        for step in range(max_steps):
            reality = self._reality_meter(hidden)
            metrics["reality_final"] = reality

            # Occasionally insert discourse markers/fillers based on reality
            if step == 0:
                m = self.style.discourse_markers[self.style.rng.randrange(len(self.style.discourse_markers))]
                out_tokens.append(m)
                # Also sometimes add a token from vocab to keep coherent
                if self.style.rng.random() < 0.7:
                    out_tokens.append("therefore" if reality >= 0.6 else "between")
                continue

            # Insert filler every few steps if imaginary dominates
            if step % 9 == 3 and reality < 0.5 and self.style.rng.random() < 0.7:
                out_tokens.append(self.style.fillers[self.style.rng.randrange(len(self.style.fillers))])

            # Choose next token
            tok = self._choose_next_token(hidden)

            # Apply punctuation spacing heuristics
            if tok in {".", ",", ":", ";", "—"}:
                out_tokens.append(tok)
            else:
                # Optional intensifier in “imaginary mode”
                if reality < 0.45 and self.style.rng.random() < 0.15:
                    out_tokens.append(self.style.intensifiers[self.style.rng.randrange(len(self.style.intensifiers))])
                out_tokens.append(tok)

            # Update hidden with the chosen token embedding (autoregressive toy)
            x = self._complex_embed(tok if tok in self.vocab_index else tok.lower())
            hidden = self._hidden_update(hidden, x, step)

            # Track average phase tendency (toy metric)
            if step % 10 == 0:
                # use phase of mean hidden complex
                mean = sum(hidden) / len(hidden)
                metrics["phase_bias"] = math.cos(phase(mean))

            # Stop when we hit a close token
            if len(out_tokens) >= 10 and step > 8 and out_tokens[-1] in {".", "—"}:
                break

        # Add a closing phrase if last token isn't punctuation
        if out_tokens and out_tokens[-1] not in {".", "—"}:
            out_tokens.append(self.style.closers[self.style.rng.randrange(len(self.style.closers))])
            out_tokens.append(".")

        # Join tokens into text with spacing rules
        text = self._join_tokens(out_tokens)
        return text, metrics

    def _join_tokens(self, toks: List[str]) -> str:
        # Simple spacing: no space before punctuation.
        punct = {".", ",", ":", ";", "—"}
        s = ""
        for t in toks:
            if not s:
                s = t
            elif t in punct:
                s += t
            else:
                # avoid weird spacing after discourse markers like "hmm"
                s += (" " if not s.endswith("—") else " ") + t
        # Clean double spaces
        return " ".join(s.split())


# ----------------------------
# Demo / main
# ----------------------------

if __name__ == "__main__":
    style = SpeakingStyle(
        discourse_markers=["hmm", "okay", "right", "therefore", "so"],
        fillers=["let me think", "quietly", "gently", "carefully"],
        intensifiers=["almost", "precisely", "boldly", "softly", "deeply"],
        closers=["I’ll keep it real", "that’s the phase of it", "numbers first"],
        rng_seed=12,
    )

    cfg = ComplexLLMConfig(d=18, reality_threshold=0.57, temp=0.95)
    model = ComplexLLM(cfg, style)

    prompt = "Explain how a mind decides what is real and imaginary in its own speaking."
    text, metrics = model.speak(prompt, max_steps=38)

    print("PROMPT:\n", prompt, "\n")
    print("RESPONSE:\n", text, "\n")
    print("METRICS:", metrics)
