"""
recursive_llm_layers.py

Concept:
An LLM-like "reader" that ingests documents containing ONLY text and then performs
multi-stage recursive layers of interpretation. Each layer refines an internal state
and produces a summary / extracted structure, which becomes input to deeper layers.

This is an engineering simulation (no real LLM calls). It uses deterministic/stubbed
logic so the recursion + stateflow is visible and testable.

Run:
  python recursive_llm_layers.py

Author:
  Quantum-leaning recursive cognition prototype for game/AI design.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
import hashlib
import math


# -----------------------------
# Utilities
# -----------------------------

def stable_hash(text: str) -> str:
    """Stable hash for deterministic 'embeddings' / fingerprints."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def soft_clip(x: float, lo: float = -10.0, hi: float = 10.0) -> float:
    return max(lo, min(hi, x))

def jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


# -----------------------------
# "Quantum-like" state / memory
# -----------------------------

@dataclass
class LayerState:
    layer: int
    prior_summary: str
    extracted_units: List[str] = field(default_factory=list)
    tags: List[str] = field(default_factory=list)
    confidence: float = 0.5
    coherence: float = 0.0
    fingerprint: str = ""

    # "Amplitude" over interpretation hypotheses (purely conceptual for the demo)
    amplitudes: Dict[str, float] = field(default_factory=dict)

    def snapshot(self) -> Dict:
        return {
            "layer": self.layer,
            "prior_summary": self.prior_summary,
            "extracted_units": self.extracted_units,
            "tags": self.tags,
            "confidence": self.confidence,
            "coherence": self.coherence,
            "fingerprint": self.fingerprint,
            "amplitudes": dict(self.amplitudes),
        }


# -----------------------------
# Text processing
# -----------------------------

def tokenize_sentences(text: str) -> List[str]:
    # Minimal sentence splitter (text-only).
    raw = [s.strip() for s in text.replace("\n", " ").split(".")]
    return [s for s in raw if s]

def tokenize_words(text: str) -> List[str]:
    words = []
    cur = []
    for ch in text.lower():
        if ch.isalnum():
            cur.append(ch)
        else:
            if cur:
                words.append("".join(cur))
                cur = []
    if cur:
        words.append("".join(cur))
    return words

def extract_candidate_units(text: str, max_units: int) -> List[str]:
    """
    "Units" are short phrases/sentences candidates.
    We keep it simple: pick top-N sentences by a scoring proxy.
    """
    sentences = tokenize_sentences(text)
    if not sentences:
        return []

    words = tokenize_words(text)
    # Proxy: sentence length closeness + uniqueness.
    unique_word_count = len(set(words)) or 1

    scored: List[Tuple[float, str]] = []
    for s in sentences:
        w = tokenize_words(s)
        if not w:
            continue
        length_penalty = abs(len(w) - 14) / 14.0  # prefer ~14 tokens
        uniqueness = len(set(w)) / max(1, len(set(words)))
        score = (1.0 - 0.5 * length_penalty) + 0.8 * uniqueness
        scored.append((score, s))

    scored.sort(key=lambda x: x[0], reverse=True)
    units = [s for _, s in scored[:max_units]]
    return units


def tag_from_text(text: str, k: int = 5) -> List[str]:
    """
    Very lightweight tagging: derive tags from frequent words (excluding stop-ish tokens).
    """
    stop = {
        "the", "and", "a", "an", "to", "of", "in", "on", "for", "with", "at", "by",
        "is", "are", "was", "were", "be", "as", "it", "that", "this", "or", "from",
        "but", "not", "we", "you", "they", "i"
    }
    words = tokenize_words(text)
    if not words:
        return []

    freq: Dict[str, int] = {}
    for w in words:
        if w in stop or len(w) < 3:
            continue
        freq[w] = freq.get(w, 0) + 1

    # pick top k tokens
    ranked = sorted(freq.items(), key=lambda kv: kv[1], reverse=True)
    return [w for w, _ in ranked[:k]]


# -----------------------------
# Recursive "LLM-like" layer
# -----------------------------

@dataclass
class RecursiveLLMReader:
    max_layers: int = 6
    units_per_layer: int = 6
    branching: int = 3  # multiple hypotheses at each layer (conceptual)
    coherence_weight: float = 0.35
    confidence_weight: float = 0.65
    summary_compressor: Callable[[str], str] = None

    def __post_init__(self):
        if self.summary_compressor is None:
            self.summary_compressor = self._compress_to_budget

    def _compress_to_budget(self, text: str, budget: int = 240) -> str:
        # A simple budget compressor: keep first sentences until budget.
        sent = tokenize_sentences(text)
        out = []
        total = 0
        for s in sent:
            if total + len(s) + 1 > budget:
                break
            out.append(s)
            total += len(s) + 1
        if not out and text:
            return text[:budget]
        return ". ".join(out).strip()

    def _hypothesize(self, layer_text: str, prior: str, hypothesis_id: int) -> Tuple[List[str], List[str], str]:
        """
        Generate candidate extracted units and tags for a given hypothesis branch.
        Deterministic variation by hypothesis_id.
        """
        # Variation knobs:
        units_max = max(1, self.units_per_layer - (hypothesis_id % 2))
        units = extract_candidate_units(layer_text, max_units=units_max)

        # "Perturb" by selecting subset size / ordering deterministically
        # using a stable hash.
        fp = stable_hash(layer_text + f"|{prior}|h{hypothesis_id}")
        seed_int = int(fp[:8], 16)
        # deterministic shuffle
        order = sorted(range(len(units)), key=lambda i: stable_hash(fp + f"|{i}") )
        units = [units[i] for i in order][:units_max]

        tags = tag_from_text(layer_text, k=5)
        # slight tag perturbation
        if hypothesis_id % 2 == 1 and len(tags) > 2:
            tags = tags[1:] + tags[:1]

        # "Summary": combine prior and a compressed slice
        combined = f"{prior}\n\n[Layer{self.max_layers - (self.max_layers-layer_text.count('|'))}] hypothesis {hypothesis_id}\n{layer_text}"
        summary = self.summary_compressor(combined, budget=220 + 10 * hypothesis_id)
        return units, tags, summary

    def _coherence(self, prior_tags: List[str], new_tags: List[str], prior_units: List[str], new_units: List[str]) -> float:
        tag_overlap = jaccard(prior_tags, new_tags)
        unit_overlap = jaccard(prior_units, new_units)
        # Coherence is a weighted overlap.
        return soft_clip(0.55 * tag_overlap + 0.45 * unit_overlap, 0.0, 1.0)

    def read(self, documents: List[str]) -> List[LayerState]:
        """
        docs: list of text-only documents.
        Returns: layer states for each recursion depth.
        """
        # Concatenate docs with separators; still text-only.
        corpus = "\n\n===DOC===\n\n".join([d.strip() for d in documents if d.strip()])
        if not corpus.strip():
            raise ValueError("No valid text documents provided.")

        # Initialize
        states: List[LayerState] = []
        prior_summary = "No prior interpretation."
        prior_units: List[str] = []
        prior_tags: List[str] = []

        # Conceptual "recursive layers"
        for layer in range(1, self.max_layers + 1):
            # Build a layer prompt text (conceptual). In real usage, you'd feed this to an LLM.
            layer_view = self._construct_layer_view(corpus, layer, prior_summary, layer_index=layer)

            # Branch into multiple hypotheses
            branch_states: List[LayerState] = []
            for h in range(self.branching):
                units, tags, summary = self._hypothesize(layer_view, prior_summary, hypothesis_id=h)

                coherence = self._coherence(prior_tags, tags, prior_units, units)

                # Confidence proxy: coherence + coverage of extracted units
                coverage = min(1.0, len(units) / max(1, self.units_per_layer))
                confidence = soft_clip(self.confidence_weight * coherence + (1 - self.confidence_weight) * coverage, 0.0, 1.0)

                # Amplitude distribution: "hypothesis weight"
                # amplitude ~ confidence * exp(-distance-from-keywords) [conceptual]
                kw = tags[0] if tags else "text"
                dist = abs((int(stable_hash(layer_view + kw)[:6], 16) % 1000) / 1000.0 - 0.5)  # [0,0.5]
                amplitude = (confidence + 1e-6) * math.exp(-dist)

                amplitudes = {f"h{h}": amplitude}

                branch_states.append(
                    LayerState(
                        layer=layer,
                        prior_summary=summary,
                        extracted_units=units,
                        tags=tags,
                        confidence=confidence,
                        coherence=coherence,
                        fingerprint=stable_hash(layer_view + summary + str(h)),
                        amplitudes=amplitudes,
                    )
                )

            # Select best branch (maximum "effective score")
            def effective_score(s: LayerState) -> float:
                return self.coherence_weight * s.coherence + (1 - self.coherence_weight) * s.confidence

            best = max(branch_states, key=effective_score)

            states.append(best)
            prior_summary = best.prior_summary
            prior_units = best.extracted_units
            prior_tags = best.tags

        return states

    def _construct_layer_view(self, corpus: str, layer: int, prior_summary: str, layer_index: int) -> str:
        """
        The recursive "prompt assembly": deeper layers see the corpus plus compressed prior summary.
        """
        # Compress corpus window by layer: later layers get more focused context.
        # This is a deterministic "windowing" proxy.
        sentences = tokenize_sentences(corpus)
        if not sentences:
            return corpus

        # Window size grows with depth but saturates.
        frac = min(1.0, 0.35 + 0.12 * (layer - 1))
        window = max(3, int(len(sentences) * frac))

        # Choose a deterministic slice offset based on layer
        offset = (layer * 7) % max(1, len(sentences) - window + 1)
        slice_text = ". ".join(sentences[offset:offset + window]).strip()

        # Compose layer view text (text-only).
        view = (
            f"[RecursiveLayer={layer_index}]\n"
            f"PriorSummary:\n{prior_summary}\n\n"
            f"DocumentSlice:\n{slice_text}\n"
        )
        return view


# -----------------------------
# Demo / CLI
# -----------------------------

def demo():
    docs = [
        "Neural networks can learn representations from data. Training requires optimization and validation. "
        "In practice, regularization helps generalization.",
        "Quantum ideas inspire new algorithms. Measurement affects observed outcomes. "
        "However, most systems remain classical in implementation.",
        "Recursive reasoning improves summaries. A model can refine interpretations over multiple layers. "
        "Consistency across layers is a useful metric."
    ]

    reader = RecursiveLLMReader(max_layers=5, units_per_layer=6, branching=3)
    states = reader.read(docs)

    for s in states:
        print("=" * 80)
        print(f"Layer {s.layer}")
        print(f"Confidence: {s.confidence:.3f} | Coherence: {s.coherence:.3f}")
        print(f"Tags: {s.tags}")
        print(f"Extracted units (top):")
        for u in s.extracted_units[:3]:
            print(f"  - {u}")
        print("Summary (compressed):")
        print(s.prior_summary[:220] + ("..." if len(s.prior_summary) > 220 else ""))


if __name__ == "__main__":
    demo()
