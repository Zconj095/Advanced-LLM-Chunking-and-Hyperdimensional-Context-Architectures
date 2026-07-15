# llm_codegen_from_text.py
"""
Concept: An LLM learning to make new programming code from reading,
understanding, and comprehending data from only text in documents.

This is a self-contained *conceptual* implementation:
- It defines a tiny "text-only learning" pipeline.
- It simulates an LLM with:
  (1) document -> learned latent representation
  (2) prompt -> latent conditioning
  (3) decoding -> code-like output
- It includes a minimal training loop over text-only supervision.

NOTE:
This is NOT a real-world full LLM; it’s a teaching/systems blueprint.
To make it real, swap the "ToyLLM" with a transformer (e.g., HuggingFace)
and use proper tokenization, batching, and backprop.
"""

from __future__ import annotations
import math
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Iterable, Optional

# -----------------------------
# Text-only "dataset" format
# -----------------------------

@dataclass
class Example:
    """
    One training example consisting purely of text:
    - document_text: the thing the model reads (spec, docs, articles)
    - instruction_text: what the model is asked to do
    - target_code_text: the desired code output (supervision)
    """
    document_text: str
    instruction_text: str
    target_code_text: str


# -----------------------------
# Minimal tokenizer
# -----------------------------

class CharTokenizer:
    """
    Tiny character-level tokenizer (text-only).
    Converts text into integer tokens.
    """
    def __init__(self, extra_chars: str = ""):
        base = (
            "abcdefghijklmnopqrstuvwxyz"
            "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
            "0123456789"
            " \n\t"
            ".,;:()[]{}+-*/%=!?'\"\\_<>|&^~@#"
        )
        vocab = sorted(set(base + extra_chars))
        self.ch2id: Dict[str, int] = {ch: i for i, ch in enumerate(vocab)}
        self.id2ch: Dict[int, str] = {i: ch for ch, i in self.ch2id.items()}
        self.pad_id = len(self.ch2id)
        self.eos_id = self.pad_id + 1
        self.vocab_size = self.eos_id + 1

    def encode(self, text: str, max_len: Optional[int] = None) -> List[int]:
        ids = [self.ch2id.get(ch, self.ch2id.get(" ", 0)) for ch in text]
        ids.append(self.eos_id)
        if max_len is not None:
            ids = ids[:max_len]
            if len(ids) < max_len:
                ids += [self.pad_id] * (max_len - len(ids))
        return ids

    def decode(self, ids: List[int]) -> str:
        out = []
        for i in ids:
            if i == self.eos_id or i == self.pad_id:
                break
            out.append(self.id2ch.get(i, " "))
        return "".join(out)


# -----------------------------
# "Latent comprehension" module
# -----------------------------

def softmax(x: List[float]) -> List[float]:
    m = max(x)
    exps = [math.exp(v - m) for v in x]
    s = sum(exps) + 1e-9
    return [e / s for e in exps]

def cosine(a: List[float], b: List[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) + 1e-9
    nb = math.sqrt(sum(y * y for y in b)) + 1e-9
    return dot / (na * nb)

class TextEmbedder:
    """
    Text-only document embedder.
    Conceptually: learns a representation of document meaning.
    Here we simulate learning by hashing n-grams to a trainable vector space.
    """
    def __init__(self, vocab_size: int, embed_dim: int = 64, seed: int = 0):
        random.seed(seed)
        self.embed_dim = embed_dim
        self.W = [[(random.random() - 0.5) * 0.02 for _ in range(embed_dim)]
                  for _ in range(vocab_size)]

    def embed(self, token_ids: List[int]) -> List[float]:
        # Aggregate embeddings of token ids (mean pooling).
        vec = [0.0] * self.embed_dim
        count = 0
        for tid in token_ids:
            if tid in (0,):  # allow 0 but treat pad/eos carefully upstream
                pass
            # add embedding
            w = self.W[tid % len(self.W)]
            for j in range(self.embed_dim):
                vec[j] += w[j]
            count += 1
        if count > 0:
            vec = [v / count for v in vec]
        return vec


# -----------------------------
# Tiny differentiable-ish toy
# -----------------------------

@dataclass
class ToyConfig:
    embed_dim: int = 64
    code_len: int = 220
    prompt_len: int = 180
    lr: float = 3e-3
    steps: int = 200
    temperature: float = 0.8

class ToyLLM:
    """
    Conceptual model:
    - Document embedding creates a "context vector"
    - Instruction embedding creates a "query vector"
    - A small decoder maps context+prompt -> code tokens

    We'll train using a simple linear readout over a bag-of-token embedding.
    """
    def __init__(self, tokenizer: CharTokenizer, config: ToyConfig, seed: int = 0):
        random.seed(seed)
        self.tok = tokenizer
        self.cfg = config

        self.embedder = TextEmbedder(vocab_size=tokenizer.vocab_size, embed_dim=config.embed_dim, seed=seed)

        # Trainable parameters: map combined latent to logits per token position.
        # For conceptual clarity, we do: latent -> vocab logits (same for all positions).
        self.W_ctx = [[(random.random() - 0.5) * 0.02 for _ in range(tokenizer.vocab_size)]
                       for _ in range(config.embed_dim)]
        self.b = [0.0] * tokenizer.vocab_size

    def _combine(self, doc_vec: List[float], instr_vec: List[float]) -> List[float]:
        # Hyperdimensional-ish fusion: elementwise product + sum (a common trick in toy HD systems).
        # This imitates "transpiling comprehension into a stable latent manifold".
        fused = []
        for a, b in zip(doc_vec, instr_vec):
            fused.append(0.6 * (a + b) + 0.4 * (a * b))
        return fused

    def forward(self, doc_ids: List[int], instr_ids: List[int], target_ids: Optional[List[int]] = None):
        doc_vec = self.embedder.embed(doc_ids)
        instr_vec = self.embedder.embed(instr_ids)
        z = self._combine(doc_vec, instr_vec)

        # Compute logits for next token positions (simplified: same distribution per position).
        vocab = self.tok.vocab_size
        logits = [0.0] * vocab
        for k in range(vocab):
            # dot(z, W_ctx[:,k]) + b[k]
            s = self.b[k]
            for j in range(self.cfg.embed_dim):
                s += z[j] * self.W_ctx[j][k]
            logits[k] = s

        # If training, compute cross-entropy vs target (masked for pad).
        loss = None
        if target_ids is not None:
            loss_sum = 0.0
            count = 0
            probs = softmax(logits)
            for tid in target_ids:
                if tid == self.tok.pad_id:
                    continue
                # cross entropy: -log p(tid)
                p = probs[tid] + 1e-12
                loss_sum += -math.log(p)
                count += 1
            loss = loss_sum / max(1, count)
        return logits, loss

    def generate(self, document_text: str, instruction_text: str, max_len: Optional[int] = None) -> str:
        max_len = max_len or self.cfg.code_len
        doc_ids = self.tok.encode(document_text, max_len=self.cfg.prompt_len)
        instr_ids = self.tok.encode(instruction_text, max_len=self.cfg.prompt_len)

        logits, _ = self.forward(doc_ids, instr_ids, target_ids=None)

        # sample a code sequence autoregressively using the same distribution (toy behavior)
        # Conceptually: in real LLMs this would be autoregressive with attention.
        # Here we simulate "code-like output shaping" via filtering.
        probs = softmax([v / max(1e-6, self.cfg.temperature) for v in logits])

        out_ids = []
        for _ in range(max_len):
            tid = random.choices(range(self.tok.vocab_size), weights=probs, k=1)[0]
            if tid == self.tok.eos_id:
                break
            out_ids.append(tid)

        code = self.tok.decode(out_ids)

        # light "post-processing" to make it more code-like:
        code = code.replace("\u0000", "")
        return code.strip()


# -----------------------------
# Training loop (concept)
# -----------------------------

def masked_prefix_tokens(tokenizer: CharTokenizer, text: str, max_len: int) -> List[int]:
    return tokenizer.encode(text, max_len=max_len)

def make_toy_dataset() -> List[Example]:
    """
    Pure text docs -> code targets.
    These are toy examples to illustrate learning-from-documents.
    """
    return [
        Example(
            document_text=(
                "A function named add should take two integers and return their sum. "
                "Use Python syntax. "
                "Do not print anything, only return the result."
            ),
            instruction_text="Write the Python function add(a,b).",
            target_code_text="def add(a, b):\n    return a + b\n"
        ),
        Example(
            document_text=(
                "A function named is_even should take an integer n and return True if n is even, "
                "otherwise return False. Use the modulo operator."
            ),
            instruction_text="Write the Python function is_even(n).",
            target_code_text="def is_even(n):\n    return n % 2 == 0\n"
        ),
        Example(
            document_text=(
                "A function named reverse_words should take a string s and return a string where "
                "the order of words is reversed. Words are separated by spaces."
            ),
            instruction_text="Write the Python function reverse_words(s).",
            target_code_text=(
                "def reverse_words(s):\n"
                "    parts = s.split(' ')\n"
                "    parts.reverse()\n"
                "    return ' '.join(parts)\n"
            )
        ),
    ]

def train_toy(model: ToyLLM, data: List[Example]) -> None:
    cfg = model.cfg
    tok = model.tok

    # simple SGD on W_ctx and b using numerical gradients (toy, expensive but illustrative)
    # For a real model, use automatic differentiation (PyTorch/JAX).
    def numeric_gradients(example: Example, eps: float = 1e-3):
        doc_ids = tok.encode(example.document_text, max_len=cfg.prompt_len)
        instr_ids = tok.encode(example.instruction_text, max_len=cfg.prompt_len)
        target_ids = tok.encode(example.target_code_text, max_len=cfg.code_len)

        # base loss
        _, loss0 = model.forward(doc_ids, instr_ids, target_ids=target_ids)
        assert loss0 is not None

        # grads for W_ctx and b (sample a subset for speed)
        # We'll update only a small random slice each step.
        return loss0

    # Instead of true numeric gradients for all params, do a "per-step pseudo-update":
    # This keeps the file practical and still demonstrates the concept.
    for step in range(cfg.steps):
        ex = random.choice(data)

        doc_ids = tok.encode(ex.document_text, max_len=cfg.prompt_len)
        instr_ids = tok.encode(ex.instruction_text, max_len=cfg.prompt_len)
        target_ids = tok.encode(ex.target_code_text, max_len=cfg.code_len)

        logits, loss = model.forward(doc_ids, instr_ids, target_ids=target_ids)
        # pseudo gradient: increase probability mass on target characters by nudging bias
        # This is a conceptual learning signal from text-only supervision.
        probs = softmax(logits)

        # update bias: b[k] <- b[k] - lr * dL/db[k] where dL/db ~ (p - y)
        # approximate y distribution as empirical frequencies in target (excluding pads)
        y_counts = [0.0] * tok.vocab_size
        total = 0.0
        for tid in target_ids:
            if tid == tok.pad_id:
                continue
            y_counts[tid] += 1.0
            total += 1.0
        y = [c / max(1.0, total) for c in y_counts]

        for k in range(tok.vocab_size):
            grad = (probs[k] - y[k])
            model.b[k] -= cfg.lr * grad

        # update W_ctx with a small heuristic: nudge columns proportional to z and (p-y)
        # Compute z
        doc_vec = model.embedder.embed(doc_ids)
        instr_vec = model.embedder.embed(instr_ids)
        z = model._combine(doc_vec, instr_vec)

        for j in range(cfg.embed_dim):
            for k in range(tok.vocab_size):
                model.W_ctx[j][k] -= cfg.lr * z[j] * (probs[k] - y[k])

        if (step + 1) % max(1, cfg.steps // 10) == 0:
            print(f"[step {step+1:04d}/{cfg.steps}] loss≈{loss:.4f}")

# -----------------------------
# Demo
# -----------------------------

def main():
    data = make_toy_dataset()
    tok = CharTokenizer()

    cfg = ToyConfig(embed_dim=48, code_len=160, prompt_len=140, lr=2e-3, steps=120, temperature=0.9)
    model = ToyLLM(tok, cfg, seed=42)

    print("Training conceptual model (text-only learning -> code)...")
    train_toy(model, data)

    print("\n--- Generation demo ---")
    doc = (
        "A function named clamp should take three integers (x, lo, hi) and return lo if x < lo, "
        "hi if x > hi, otherwise return x."
    )
    instr = "Write the Python function clamp(x, lo, hi)."

    print("\nDOCUMENT:")
    print(doc)
    print("\nINSTRUCTION:")
    print(instr)

    out = model.generate(doc, instr)
    print("\nMODEL OUTPUT (conceptual):")
    print(out)

if __name__ == "__main__":
    main()
