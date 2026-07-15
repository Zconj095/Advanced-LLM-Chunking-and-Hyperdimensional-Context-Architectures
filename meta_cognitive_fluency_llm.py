"""
meta_cognitive_fluency_llm.py

A self-contained Python module that simulates an "LLM using Meta-cognitive Fluency"
over one or many text documents only.

Concept (game/AI-design framing):
- The model ingests documents (plain text only).
- It builds latent "fluency states" that measure:
  1) reading fluency (coverage/consistency across the corpus),
  2) reasoning fluency (how stable/consistent the derived reasoning is),
  3) answering fluency (how aligned the final answer is to the query intent).
- It performs iterative self-check loops:
  - propose a reasoning trace,
  - score it with internal meta-graders (text-only signals),
  - revise until fluency converges.
- Output includes: answer + compact meta-cognitive log.

No external APIs, no embeddings required. Uses lightweight lexical/structure signals.
"""

from __future__ import annotations

import math
import re
import textwrap
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional, Iterable
from collections import Counter, defaultdict


# -----------------------------
# Utility: text normalization
# -----------------------------
def normalize_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[\u2019’]", "'", s)
    s = re.sub(r"[^a-z0-9\s\.\,\;\:\-\n\(\)\[\]\?\"']", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def split_sentences(s: str) -> List[str]:
    # Simple sentence splitter: text-only, robust enough for the demo.
    s = s.strip()
    if not s:
        return []
    # Keep punctuation boundaries.
    chunks = re.split(r"(?<=[\.\!\?])\s+", s)
    return [c.strip() for c in chunks if c.strip()]


def split_documents_into_units(doc: str) -> List[str]:
    # "Units" are sentence-like or clause-like segments for internal scoring.
    s = normalize_text(doc)
    sentences = split_sentences(s)
    if len(sentences) <= 2:
        # Fallback: paragraph-based segmentation
        paras = [p.strip() for p in s.split("\n") if p.strip()]
        return paras if paras else ([s] if s else [])
    return sentences


# -----------------------------
# Tokenization (lexical only)
# -----------------------------
def tokenize(s: str) -> List[str]:
    s = normalize_text(s)
    # keep alphanum tokens
    return re.findall(r"[a-z0-9]+", s)


def ngrams(tokens: List[str], n: int) -> List[Tuple[str, ...]]:
    if len(tokens) < n:
        return []
    return [tuple(tokens[i:i+n]) for i in range(len(tokens)-n+1)]


# -----------------------------
# Meta-cognitive fluency model
# -----------------------------
@dataclass
class FluencyScores:
    reading: float
    reasoning: float
    answering: float
    overall: float

    def to_dict(self) -> Dict[str, float]:
        return {
            "reading": float(self.reading),
            "reasoning": float(self.reasoning),
            "answering": float(self.answering),
            "overall": float(self.overall),
        }


@dataclass
class MetaCognitiveLog:
    query: str
    doc_count: int
    iterations: int
    # Each iteration: proposed "answer", internal scores, and quick rationale metrics
    steps: List[Dict[str, object]]


class MetaCognitiveFluencyLLM:
    """
    A deterministic, token/structure-based "LLM" simulator that uses meta-cognitive
    fluency to iteratively improve an answer draft.

    It does NOT use embeddings, external LLM calls, or any magic retrieval.
    It uses:
    - lexical overlap
    - coverage of important query terms
    - consistency (self-consistency via disagreement penalties)
    - "reasoning stability" (how much the draft changes and whether claims
      are supported by retrieved text snippets)
    """

    def __init__(
        self,
        max_iterations: int = 4,
        convergence_epsilon: float = 1e-3,
        top_k_snippets: int = 6,
        verbose: bool = False,
    ):
        self.max_iterations = max_iterations
        self.convergence_epsilon = convergence_epsilon
        self.top_k_snippets = top_k_snippets
        self.verbose = verbose

    # -----------------------------
    # Core: build "reading fluency"
    # -----------------------------
    def _reading_fluency(self, query: str, docs_units: List[str]) -> float:
        """
        Reading fluency: how well the corpus "covers" query terms and has coherent
        structure across units.

        Signal components:
        - query term coverage
        - unit coherence proxy (sentence length variance / duplication penalty)
        """
        q_toks = tokenize(query)
        if not q_toks or not docs_units:
            return 0.0

        q_counter = Counter(q_toks)
        # emphasize informative query tokens
        informative = [t for t in q_counter if len(t) > 2]
        if not informative:
            informative = list(q_counter.keys())

        corpus_text = " ".join(docs_units)
        corpus_toks = tokenize(corpus_text)
        corpus_counter = Counter(corpus_toks)

        # coverage ratio
        covered = sum(1 for t in informative if corpus_counter.get(t, 0) > 0)
        coverage = covered / max(1, len(informative))

        # coherence proxy: avoid extreme fragmentation/duplication
        lengths = [len(tokenize(u)) for u in docs_units if u.strip()]
        if lengths:
            mean_len = sum(lengths) / len(lengths)
            var_len = sum((x - mean_len) ** 2 for x in lengths) / max(1, len(lengths))
            # lower variance -> higher coherence (heuristic)
            coherence = math.exp(-var_len / (mean_len + 1e-9))
        else:
            coherence = 0.0

        # duplication penalty: repeated ngrams reduce "reading fluency"
        tok_all = tokenize(corpus_text)
        big = ngrams(tok_all, 2)
        freq_big = Counter(big)
        # normalized repetition score
        if big:
            repetition = sum(1 for ng, c in freq_big.items() if c >= 3) / max(1, len(freq_big))
        else:
            repetition = 0.0

        reading = 0.65 * coverage + 0.35 * coherence - 0.25 * repetition
        return float(max(0.0, min(1.0, reading)))

    # -----------------------------
    # Core: snippet selection
    # -----------------------------
    def _select_snippets(self, query: str, docs_units: List[str]) -> List[str]:
        """
        Select top-k snippet units by lexical relevance.
        """
        q_toks = tokenize(query)
        if not q_toks:
            return docs_units[: self.top_k_snippets]

        q_set = set([t for t in q_toks if len(t) > 2])
        if not q_set:
            q_set = set(q_toks)

        scored = []
        for u in docs_units:
            u_toks = set(tokenize(u))
            overlap = len(q_set & u_toks)
            # slight boost if query keywords appear early
            pos_boost = 0.0
            if overlap > 0:
                # early keyword position proxy
                u_norm = normalize_text(u)
                first_pos = min((u_norm.find(t) for t in q_set if t in u_norm), default=-1)
                if first_pos >= 0:
                    pos_boost = math.exp(-first_pos / 60.0) * 0.15
            scored.append((overlap + pos_boost, u))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = [u for _, u in scored[: self.top_k_snippets]]
        return top if top else docs_units[: self.top_k_snippets]

    # -----------------------------
    # Core: generate a draft answer (text-only)
    # -----------------------------
    def _draft_answer(self, query: str, snippets: List[str], iteration: int) -> str:
        """
        Generates a structured draft answer from snippets using:
        - key term extraction
        - template-based claim phrasing
        - incremental emphasis by iteration
        """
        q_toks = tokenize(query)
        q_counts = Counter([t for t in q_toks if len(t) > 2])
        key_terms = [t for t, _ in q_counts.most_common(8)]
        key_terms = key_terms[: max(3, min(8, 3 + iteration))]

        # Use the snippets to produce "evidence lines"
        evidence_lines = []
        for s in snippets:
            # pick a sentence-ish part that overlaps query
            s_norm = normalize_text(s)
            s_toks = set(tokenize(s_norm))
            overlap = [t for t in key_terms if t in s_toks]
            if overlap:
                evidence_lines.append(f"- Evidence: ({', '.join(overlap[:5])}) {s.strip()}")
            if len(evidence_lines) >= 4 + iteration:
                break

        # Template answer
        if key_terms:
            intent = ", ".join(key_terms[:5])
            head = f"Answer draft: Based on the provided text, the most relevant theme for your query is centered on {intent}."
        else:
            head = "Answer draft: Based on the provided text, the most relevant theme can be inferred from the closest matching passages."

        # Iteration-specific refinement: add or trim evidence
        trim = max(1, 3 - iteration // 2)
        evidence_use = evidence_lines[: max(trim, len(evidence_lines))]

        tail = (
            "Proposed conclusion: The documents collectively support a coherent interpretation that "
            "directly addresses the query, with the strongest support coming from the evidence lines above."
        )

        return "\n".join([head, "Supporting notes:", *evidence_use, tail])

    # -----------------------------
    # Core: reasoning fluency (self-consistency & stability)
    # -----------------------------
    def _reasoning_fluency(
        self,
        query: str,
        snippets: List[str],
        draft: str,
        prev_draft: Optional[str] = None,
    ) -> float:
        """
        Reasoning fluency:
        - support check: overlap of query terms in the draft
        - grounding check: overlap of draft terms with snippets
        - stability check: drafts that don't wildly change likely "converge"
        """
        q_toks = tokenize(query)
        q_set = set([t for t in q_toks if len(t) > 2]) or set(q_toks)

        d_toks = set(tokenize(draft))
        s_toks = set(tokenize(" ".join(snippets)))

        # coverage in draft
        if q_set:
            draft_coverage = len(q_set & d_toks) / len(q_set)
        else:
            draft_coverage = 0.0

        # grounding: how much draft vocabulary appears in snippets
        if d_toks:
            grounding = len(d_toks & s_toks) / len(d_toks)
        else:
            grounding = 0.0

        # stability: penalize large lexical distance from previous draft
        if prev_draft is not None:
            prev_toks = set(tokenize(prev_draft))
            union = d_toks | prev_toks
            if union:
                jacc = len(d_toks & prev_toks) / len(union)  # higher = more stable
            else:
                jacc = 1.0
            stability = jacc
        else:
            stability = 0.5

        reasoning = 0.4 * draft_coverage + 0.4 * grounding + 0.2 * stability
        return float(max(0.0, min(1.0, reasoning)))

    # -----------------------------
    # Core: answering fluency (relevance & compactness)
    # -----------------------------
    def _answering_fluency(self, query: str, draft: str) -> float:
        """
        Answering fluency:
        - relevance: lexical overlap query<->draft
        - verbosity penalty
        - structural presence: prefers evidence + conclusion sections
        """
        q_toks = tokenize(query)
        q_set = set([t for t in q_toks if len(t) > 2]) or set(q_toks)
        d_toks = set(tokenize(draft))

        relevance = (len(q_set & d_toks) / max(1, len(q_set))) if q_set else 0.0

        # verbosity penalty
        tok_count = len(tokenize(draft))
        # assume "good" range is 120-250 tokens for a compact answer
        # outside range decreases score
        if tok_count <= 30:
            verbosity = 0.35
        elif tok_count <= 280:
            verbosity = 1.0
        else:
            # decays beyond 280
            verbosity = math.exp(-(tok_count - 280) / 220.0)

        # structure bonus
        structure_bonus = 0.0
        if "Supporting notes:" in draft:
            structure_bonus += 0.12
        if "Proposed conclusion:" in draft:
            structure_bonus += 0.12
        if "Evidence:" in draft:
            structure_bonus += 0.12

        score = 0.65 * relevance + 0.25 * verbosity + structure_bonus
        return float(max(0.0, min(1.0, score)))

    def _score_fluency(self, query: str, docs_units: List[str], snippets: List[str], draft: str, prev: Optional[str]) -> FluencyScores:
        reading = self._reading_fluency(query, docs_units)
        reasoning = self._reasoning_fluency(query, snippets, draft, prev)
        answering = self._answering_fluency(query, draft)
        overall = 0.45 * reading + 0.35 * reasoning + 0.20 * answering
        return FluencyScores(reading=reading, reasoning=reasoning, answering=answering, overall=float(max(0.0, min(1.0, overall))))

    # -----------------------------
    # Public interface
    # -----------------------------
    def answer(self, query: str, documents: List[str]) -> Tuple[str, MetaCognitiveLog]:
        """
        query: question/prompt
        documents: list of plain text documents

        Returns:
          answer_text, meta_log
        """
        docs_units = []
        for d in documents:
            docs_units.extend(split_documents_into_units(d))

        snippets = self._select_snippets(query, docs_units)

        best_draft = ""
        best_scores: Optional[FluencyScores] = None
        prev_draft: Optional[str] = None

        log = MetaCognitiveLog(
            query=query,
            doc_count=len(documents),
            iterations=0,
            steps=[],
        )

        last_overall = -1.0
        converged = False

        for it in range(self.max_iterations):
            draft = self._draft_answer(query, snippets, iteration=it)
            scores = self._score_fluency(query, docs_units, snippets, draft, prev_draft)

            step = {
                "iteration": it,
                "draft_preview": draft[:220] + ("..." if len(draft) > 220 else ""),
                "scores": scores.to_dict(),
            }
            log.steps.append(step)

            if best_scores is None or scores.overall > best_scores.overall:
                best_draft = draft
                best_scores = scores

            log.iterations += 1

            if best_scores is not None:
                if abs(scores.overall - last_overall) < self.convergence_epsilon and it > 0:
                    converged = True
                    break
                last_overall = scores.overall

            prev_draft = draft

        # Compose final answer (compact)
        final = self._finalize_answer(best_draft, best_scores, query)

        if self.verbose:
            print("Meta-cognitive fluency converged:", converged)
            print("Final scores:", best_scores.to_dict() if best_scores else None)

        return final, log

    def _finalize_answer(self, draft: str, scores: Optional[FluencyScores], query: str) -> str:
        if not draft:
            return f"Answer: I couldn't form a coherent draft from the provided text-only documents for query: {query!r}"

        s = scores.to_dict() if scores else {}
        # Compact header
        header = (
            "Final answer (Meta-cognitive Fluency):\n"
            f"- Reading fluency: {s.get('reading', 0.0):.3f}\n"
            f"- Reasoning fluency: {s.get('reasoning', 0.0):.3f}\n"
            f"- Answering fluency: {s.get('answering', 0.0):.3f}\n"
            f"- Overall: {s.get('overall', 0.0):.3f}\n"
        )
        return header + "\n" + draft


# -----------------------------
# Example usage
# -----------------------------
if __name__ == "__main__":
    docs = [
        """Quantum cognition studies how concepts behave in cognitive states.
        People can hold superposed interpretations and resolve them under questioning.
        This can be modeled with probability amplitudes and contextual measurement."""
        ,
        """In text reasoning, meta-cognitive fluency evaluates whether a draft is grounded
        in the evidence, consistent across steps, and relevant to the user's intent.
        Iterative self-check loops can refine the final output."""
    ]

    model = MetaCognitiveFluencyLLM(max_iterations=4, verbose=True)
    q = "How does meta-cognitive fluency evaluate an answer using only text from documents?"

    ans, meta_log = model.answer(q, docs)
    print("\n" + ans)
    print("\n--- Meta Log (truncated) ---")
    for step in meta_log.steps:
        print(step["iteration"], step["scores"])
