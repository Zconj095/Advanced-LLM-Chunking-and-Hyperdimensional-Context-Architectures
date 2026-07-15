"""
llm_multitalk_xref.py

Concept: an LLM that cross-references multiple verbal speaking topics
simultaneously by maintaining *parallel topic channels* and computing a
shared, consistency-aware cross-linking signal between them.

Core idea (game/design + quantum-flavored, but implemented in Python):
- Represent each topic as an independent "channel" with its own hidden state.
- Allow "simultaneous speaking" via a lightweight interference model:
  cross-topic links are strengthened only when content is semantically aligned
  and contradictions are penalized.
- Produce a final response by selecting/assembling candidate facts that
  survive the consistency gate across channels.

This file is framework-agnostic: it uses simple embeddings from either:
- sentence-transformers (if installed), or
- a fallback hashing-based vectorizer.

It does NOT call an LLM API; instead it simulates cross-referencing and
produces an evidence-based assembled output.
"""

from __future__ import annotations

import math
import re
import hashlib
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional

# ---------------------------
# Utilities
# ---------------------------

def normalize_text(s: str) -> str:
    s = s.strip().lower()
    s = re.sub(r"\s+", " ", s)
    return s

def tokenize(s: str) -> List[str]:
    # Simple tokenization suitable for demo.
    return re.findall(r"[a-z0-9']+", normalize_text(s))

def stable_hash_token(token: str) -> int:
    h = hashlib.sha256(token.encode("utf-8")).hexdigest()
    return int(h[:12], 16)

# ---------------------------
# Vectorizer / Embeddings
# ---------------------------

class Embedder:
    """
    Produces sentence embeddings. Uses sentence-transformers if available.
    Otherwise uses a deterministic hashing-based bag-of-ngrams style vector.
    """
    def __init__(self, dim: int = 384):
        self.dim = dim
        self._use_st = False
        self._st_model = None
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore
            # A compact multilingual/general model; you can swap it.
            self._st_model = SentenceTransformer("all-MiniLM-L6-v2")
            self._use_st = True
        except Exception:
            self._use_st = False

    def embed(self, text: str) -> List[float]:
        if self._use_st and self._st_model is not None:
            v = self._st_model.encode([text], normalize_embeddings=True)[0].tolist()
            return v

        # Fallback: hashing-based sparse to dense
        tokens = tokenize(text)
        v = [0.0] * self.dim
        for tok in tokens:
            idx = stable_hash_token(tok) % self.dim
            # tf-like weighting
            v[idx] += 1.0
        # L2 normalize
        norm = math.sqrt(sum(x*x for x in v)) + 1e-12
        return [x / norm for x in v]

def dot(a: List[float], b: List[float]) -> float:
    return sum(x*y for x, y in zip(a, b))

def cosine(a: List[float], b: List[float]) -> float:
    # If vectors are normalized, dot == cosine
    return dot(a, b)

# ---------------------------
# Topic Channel Model
# ---------------------------

@dataclass
class TopicChannel:
    topic_name: str
    utterances: List[str]
    state: List[float]  # hidden state embedding
    # candidates: extracted "facts" to assemble (demo)
    candidates: List[str]

@dataclass
class XrefLink:
    i: int
    j: int
    alignment: float
    contradiction: float

class MultiTopicXRefSystem:
    """
    Cross-references multiple verbal speaking topics simultaneously by:
    1) Building per-topic embeddings ("channels")
    2) Proposing candidates per channel
    3) Computing cross-links between channels using similarity/interference
    4) Assembling a response that respects consistency across channels

    Output is not a real LLM response; it's an evidence-based synthesis.
    """
    def __init__(
        self,
        embedder: Optional[Embedder] = None,
        consistency_threshold: float = 0.25,
        contradiction_threshold: float = 0.35,
        gate_temperature: float = 0.8,
    ):
        self.embedder = embedder or Embedder()
        self.consistency_threshold = consistency_threshold
        self.contradiction_threshold = contradiction_threshold
        self.gate_temperature = gate_temperature

    def extract_candidates(self, topic: str, user_input: str) -> List[str]:
        """
        Demo extraction: split clauses/sentences, keep those referencing keywords.
        In a real system, you'd do NER + relation extraction.
        """
        text = user_input.strip()
        parts = re.split(r"[.;!?]\s+", text)
        topic_tokens = set(tokenize(topic))
        selected = []
        for p in parts:
            ptoks = set(tokenize(p))
            overlap = len(topic_tokens.intersection(ptoks))
            if overlap > 0 or len(ptoks) > 6:
                # compact "fact" line
                selected.append(p.strip())
        return selected[:8] if selected else [user_input.strip()]

    def build_channel(self, topic: str, utterances: List[str]) -> TopicChannel:
        combined = " | ".join(utterances)
        state = self.embedder.embed(combined)
        candidates = self.extract_candidates(topic, combined)
        return TopicChannel(topic_name=topic, utterances=utterances, state=state, candidates=candidates)

    def compute_links(self, channels: List[TopicChannel]) -> List[XrefLink]:
        """
        Alignment: semantic similarity between channel states.
        Contradiction (toy): low alignment + presence of negation markers creates penalty.
        """
        links: List[XrefLink] = []
        for i in range(len(channels)):
            for j in range(i + 1, len(channels)):
                a = channels[i].state
                b = channels[j].state
                align = cosine(a, b)  # [-1..1], usually [0..1] for normalized
                # Toy contradiction heuristic:
                text_ij = " ".join(channels[i].utterances + channels[j].utterances).lower()
                neg_markers = ["not", "never", "no", "cannot", "can't", "disagree", "wrong", "instead"]
                neg_score = sum(1 for m in neg_markers if m in text_ij) / 10.0
                contradiction = max(0.0, (0.6 - align) + neg_score)

                links.append(XrefLink(i=i, j=j, alignment=align, contradiction=contradiction))
        return links

    def _gate(self, x: float) -> float:
        # Smooth binary gate (sigmoid-ish)
        t = self.gate_temperature
        return 1.0 / (1.0 + math.exp(-x / max(t, 1e-6)))

    def assemble_response(self, channels: List[TopicChannel]) -> Tuple[str, Dict]:
        links = self.compute_links(channels)

        # Map pairwise consistency signal into a global "interference damping" factor.
        # If alignment is high across most pairs, we allow synthesis.
        if len(channels) <= 1:
            chosen = channels[0].candidates[:3]
            return "\n".join(chosen), {"links": [], "consistency": 1.0}

        align_scores = []
        contradiction_scores = []
        for L in links:
            # Encourage when alignment passes threshold, penalize when contradiction high
            align_scores.append(1.0 if L.alignment >= self.consistency_threshold else L.alignment)
            contradiction_scores.append(1.0 if L.contradiction <= self.contradiction_threshold else (1.0 - L.contradiction))

        # Global consistency (toy)
        consistency = (sum(align_scores) / len(align_scores)) * (sum(contradiction_scores) / len(contradiction_scores))

        # Candidate scoring:
        # - for each candidate, measure how well it matches each channel's state
        # - apply penalty if candidate seems to introduce contradictions across channels (toy via negation)
        neg_pattern = re.compile(r"\b(not|never|no|cannot|can't|wrong|disagree)\b", re.I)

        scored: List[Tuple[float, str]] = []
        for ch in channels:
            for c in ch.candidates:
                ce = self.embedder.embed(c)
                sim = sum(cosine(ce, oc.state) for oc in channels) / len(channels)

                neg_pen = 0.0
                if neg_pattern.search(c):
                    neg_pen = 0.15

                # Gate: only admit content above alignment threshold with consistency
                gate = self._gate((sim - 0.1) * 2.0)  # sim-scaled
                score = gate * consistency * sim - neg_pen
                scored.append((score, c))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = scored[: min(6, len(scored))]

        # Format: alternating emphasis per channel
        response_lines = []
        used = 0
        for score, c in top:
            if used >= 6:
                break
            prefix = "•"
            response_lines.append(f"{prefix} ({score:.3f}) {c}")
            used += 1

        meta = {
            "links": [
                {"i": L.i, "j": L.j, "alignment": L.alignment, "contradiction": L.contradiction}
                for L in links
            ],
            "consistency": consistency,
            "top_scores": [{"score": s, "text": t[:80]} for s, t in top[:3]],
        }
        return "\n".join(response_lines), meta

    def run(self, topics: List[str], simultaneous_user_speech: str) -> Tuple[str, Dict]:
        """
        Example usage:
            topics = ["sports", "technology", "health"]
            simultaneous_user_speech = "Sports is about strategy. Tech changes daily. Health requires sleep."
        """
        # Split input into pseudo-utterances per topic by simple round-robin clause splitting.
        clauses = [cl.strip() for cl in re.split(r"[.;!?]\s+", simultaneous_user_speech) if cl.strip()]
        if not clauses:
            clauses = [simultaneous_user_speech.strip()]

        # Distribute clauses across channels to simulate "speaking simultaneously"
        utterance_buckets: List[List[str]] = [[] for _ in topics]
        for idx, cl in enumerate(clauses):
            utterance_buckets[idx % len(topics)].append(cl)

        channels = []
        for topic, utts in zip(topics, utterance_buckets):
            if not utts:
                utts = [simultaneous_user_speech]
            channels.append(self.build_channel(topic, utts))

        response, meta = self.assemble_response(channels)

        # Add a small header that frames the synthesis as cross-referenced
        header = f"[XR-SIMUL] Cross-referenced {len(topics)} speaking topics"
        return f"{header}\n{response}", meta


# ---------------------------
# Example entry point
# ---------------------------

def main():
    system = MultiTopicXRefSystem()

    topics = ["quantum games", "narrative design", "memory systems"]
    speech = (
        "Quantum games need consistent mechanics across multiple timelines. "
        "Narrative design should braid character motives with those mechanics. "
        "Memory systems must remember what choices contradict earlier branches. "
        "When speaking all topics at once, the system should cross-reference facts without collapsing them."
    )

    output, meta = system.run(topics, speech)
    print(output)
    print("\n--- meta ---")
    for k, v in meta.items():
        print(k, "=", v)

if __name__ == "__main__":
    main()
