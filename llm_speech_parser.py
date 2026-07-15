# llm_speech_parser.py
# A compact, game-design-friendly “LLM parses its own speech” concept:
# - An LLM-like agent receives text (prompt + its own prior speech)
# - It tokenizes words
# - It builds an internal “speech graph”
# - It parses syntax-like relations (without real LLM calls)
# - It emits updated “self-speech” with confidence weights
#
# This is NOT a real LLM. It’s a deterministic simulator of the concept.

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Tuple
import re
import math
import random
import hashlib


# -----------------------------
# Utilities: tokenization + hashing
# -----------------------------
TOKEN_RE = re.compile(r"[A-Za-z0-9_']+|[^\sA-Za-z0-9_']", re.UNICODE)

def tokenize(text: str) -> List[str]:
    return TOKEN_RE.findall(text.strip())

def stable_hash(s: str) -> int:
    # Deterministic pseudo-randomness for reproducible "quantum-like" weights
    h = hashlib.sha256(s.encode("utf-8")).hexdigest()
    return int(h[:16], 16)

def softmax(xs: List[float], temperature: float = 1.0) -> List[float]:
    if not xs:
        return []
    t = max(1e-9, temperature)
    m = max(xs)
    exps = [math.exp((x - m) / t) for x in xs]
    Z = sum(exps) + 1e-12
    return [e / Z for e in exps]


# -----------------------------
# Data structures
# -----------------------------
@dataclass
class SpeechNode:
    """A word/token in the agent's own speech."""
    idx: int
    token: str
    # “Amplitude-like” scalar for game design (not physically accurate)
    amp: float

@dataclass
class SpeechEdge:
    """A relation between tokens: adjacency + simple dependency heuristic."""
    src: int
    dst: int
    kind: str
    weight: float

@dataclass
class SpeechGraph:
    """Internal parse graph built from self-speech tokens."""
    nodes: List[SpeechNode] = field(default_factory=list)
    edges: List[SpeechEdge] = field(default_factory=list)

    def to_adjacency(self) -> Dict[int, List[Tuple[int, float, str]]]:
        adj: Dict[int, List[Tuple[int, float, str]]] = {}
        for e in self.edges:
            adj.setdefault(e.src, []).append((e.dst, e.weight, e.kind))
        return adj


# -----------------------------
# “Quantum-ish” amplitude assignment
# -----------------------------
def amplitude_for_token(token: str, context: str, seed_salt: str = "") -> float:
    """
    Deterministically generates a value in (0,1).
    We interpret it as an “attention amplitude” for parsing.
    """
    key = f"{seed_salt}|{context}|{token}"
    x = stable_hash(key) % 10_000_000
    # Map to (0,1) smoothly
    return (1.0 + math.sin(x * 1e-7)) * 0.5


# -----------------------------
# Parsing heuristic: build a speech graph
# -----------------------------
def build_speech_graph(text: str, seed_salt: str = "selfparse") -> SpeechGraph:
    toks = tokenize(text)
    nodes: List[SpeechNode] = []
    for i, t in enumerate(toks):
        amp = amplitude_for_token(t, context=text, seed_salt=seed_salt)
        nodes.append(SpeechNode(idx=i, token=t, amp=amp))

    edges: List[SpeechEdge] = []

    # Adjacency edges (sequence structure)
    for i in range(len(nodes) - 1):
        w = 0.4 + 0.6 * (nodes[i].amp * nodes[i+1].amp)
        edges.append(SpeechEdge(src=i, dst=i+1, kind="next", weight=w))

    # Simple dependency-like heuristic:
    # - punctuation/commas attach locally
    # - verbs/“I/you/we” attach forward
    verbs = {"am","is","are","was","were","be","been","being","have","has","do","does","did",
             "say","says","said","think","thinks","thought","speak","speaks","spoke",
             "parse","parses","parsed","generate","generates","generated","make","makes","made"}

    pronouns = {"i","you","we","they","he","she","it"}

    lower = [n.token.lower() for n in nodes]
    for i, tok in enumerate(lower):
        if tok in pronouns or tok in verbs:
            # connect to a few following tokens with diminishing weights
            for j in range(i+1, min(len(nodes), i+4)):
                w = (0.6 * nodes[i].amp) / (1 + (j - i))
                edges.append(SpeechEdge(src=i, dst=j, kind="intent_link", weight=w))

    # Normalize weights a bit for stability
    max_w = max([e.weight for e in edges], default=1.0)
    if max_w <= 0:
        max_w = 1.0
    for e in edges:
        e.weight = e.weight / max_w

    return SpeechGraph(nodes=nodes, edges=edges)


# -----------------------------
# “Self-parsing” update: interpret speech and rephrase
# -----------------------------
def interpret_and_rewrite(
    prompt: str,
    prior_self_speech: str,
    mode: str = "parse+reflect",
    temperature: float = 0.9
) -> Tuple[str, Dict]:
    """
    Produces:
    - new self speech
    - diagnostics: parse graph + weights

    This simulates “the model parsing its own speech”:
    it reads prior_self_speech, builds a graph, then emits tokens
    that reflect detected structure using a tiny controlled rewrite rule set.
    """
    full_context = f"PROMPT:{prompt}\nSELF:{prior_self_speech}"
    graph = build_speech_graph(prior_self_speech)

    # Score token roles
    tokens = [n.token for n in graph.nodes]
    lowers = [t.lower() for t in tokens]

    # Detect “keywords” from simple sets
    cues = []
    for i, tok in enumerate(lowers):
        if tok in {"i","you","we","they","am","is","are","say","think","parse","speak","words","text","tokens"}:
            cues.append(i)

    # Choose some tokens to reuse (like a constrained self-reply)
    cue_scores = [graph.nodes[i].amp for i in cues] if cues else [0.5]
    cue_probs = softmax(cue_scores, temperature=temperature)

    chosen_idxs = []
    rng = random.Random(stable_hash(full_context + mode))
    for _ in range(min(4, len(cues)) if cues else 2):
        if not cues:
            break
        pick = rng.choices(cues, weights=cue_probs, k=1)[0]
        chosen_idxs.append(pick)

    # Build a “reflective” rewrite
    # Very small, deterministic-ish grammar:
    chosen = [tokens[i] for i in sorted(set(chosen_idxs))]
    if not chosen:
        chosen = tokens[:min(4, len(tokens))]

    # Create a short sentence that “echoes” the parse
    if mode == "parse+reflect":
        # Output structure resembles “I parse ... and ...”
        # Keep it clean: no magical feel, just parse-reflection.
        # (You can swap this with more complex game logic.)
        new_speech = " ".join(
            [
                "I",
                "parse",
                "my",
                "speech",
                "as",
                "tokens:",
                *chosen,
                "then",
                "I",
                "adjust",
                "the",
                "relations."
            ]
        )
    else:
        new_speech = " ".join(["I", "parse", *chosen, "and", "rewrite."])

    diag = {
        "context_len": len(full_context),
        "token_count": len(tokens),
        "tokens": tokens,
        "cue_idxs": cues,
        "graph_edges": [(e.src, e.dst, e.kind, round(e.weight, 4)) for e in graph.edges[:30]],
        "graph_adjacency_sample": {
            k: graph.to_adjacency()[k][:6] for k in list(graph.to_adjacency().keys())[:4]
        },
        "chosen_idxs": sorted(set(chosen_idxs)),
    }
    return new_speech, diag


# -----------------------------
# Demo runner
# -----------------------------
def main():
    prompt = "Explain your next move in one short paragraph."
    prior_self_speech = "I speak the words, parse tokens, then adjust relations to refine my intent."

    new_speech, diag = interpret_and_rewrite(
        prompt=prompt,
        prior_self_speech=prior_self_speech,
        mode="parse+reflect"
    )

    print("=== Prior self speech ===")
    print(prior_self_speech)
    print("\n=== New self speech (self-parsed) ===")
    print(new_speech)
    print("\n=== Diagnostics ===")
    for k, v in diag.items():
        if k in {"graph_edges"}:
            print(f"{k}: {len(v)} edges (showing sample)")
        else:
            print(f"{k}: {v}")


if __name__ == "__main__":
    main()
