# llm_verbiage_accuracy.py
"""
Concept: An LLM that recognizes/verifies dialogue (verbiage) and reports accuracy.

This file implements:
1) A lightweight "verbiage" pipeline:
   - normalize text
   - extract dialogue turns
   - compute similarity against expected dialogue
2) A scoring rubric:
   - lexical similarity (token overlap + edit distance proxy)
   - structural similarity (turn-by-turn alignment)
   - response faithfulness check (n-gram overlap proxy)
3) An "LLM-like" interface:
   - generate() simulates an LLM response via a selector
   - score_accuracy() evaluates recognized dialogue accuracy

Note: This is a concept implementation (game-design friendly).
To connect a real LLM, replace generate() with a call to your model.
"""

from __future__ import annotations

import re
import math
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional


# ----------------------------
# Text / Dialogue Processing
# ----------------------------

_whitespace_re = re.compile(r"\s+")
_quote_re = re.compile(r'["“”]|\'')
_turn_re = re.compile(
    r"(?P<prefix>\b(?:User|Assistant|System|Narrator|Speaker)\b)?\s*[:\-]\s*(?P<text>.+)"
)

def normalize_text(s: str) -> str:
    """Normalize for fair matching: lowercase, strip, collapse whitespace, remove most punctuation."""
    s = s.lower().strip()
    s = _quote_re.sub("", s)
    s = re.sub(r"[^\w\s']", " ", s)  # keep apostrophes
    s = _whitespace_re.sub(" ", s).strip()
    return s

def tokenize(s: str) -> List[str]:
    return [t for t in normalize_text(s).split(" ") if t]

def extract_dialogue_turns(text: str) -> List[str]:
    """
    Extract dialogue turns by heuristics:
    - split lines
    - keep lines that look like dialogue (contain ':' or start with speaker keywords)
    - also accept plain lines as turns if no markers exist
    """
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    turns: List[str] = []

    # Detect speaker-prefixed lines
    for ln in lines:
        m = _turn_re.match(ln)
        if m:
            turns.append(m.group("text").strip())
        else:
            # If line contains a colon with speech-ish structure, try splitting
            if ":" in ln and len(ln.split(":", 1)[0]) < 20:
                left, right = ln.split(":", 1)
                if left.lower() in {"user", "assistant", "system", "narrator", "speaker"}:
                    turns.append(right.strip())
                else:
                    # ambiguous: treat whole line as a turn
                    turns.append(ln)
            else:
                turns.append(ln)

    # If the text is very short, keep as a single turn
    if not turns:
        return [text.strip()]
    return turns


# ----------------------------
# Similarity / Accuracy
# ----------------------------

def jaccard(a: List[str], b: List[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)

def ngram_counts(tokens: List[str], n: int) -> Dict[Tuple[str, ...], int]:
    d: Dict[Tuple[str, ...], int] = {}
    for i in range(len(tokens) - n + 1):
        ng = tuple(tokens[i:i+n])
        d[ng] = d.get(ng, 0) + 1
    return d

def multiset_overlap(a: List[str], b: List[str], n: int = 3) -> float:
    """
    Faithfulness-ish proxy:
    - compare n-gram multiset overlap ratio
    """
    ca = ngram_counts(a, n)
    cb = ngram_counts(b, n)
    if not ca and not cb:
        return 1.0
    if not ca or not cb:
        return 0.0
    keys = set(ca) | set(cb)
    inter = sum(min(ca.get(k, 0), cb.get(k, 0)) for k in keys)
    total = sum(max(ca.get(k, 0), cb.get(k, 0)) for k in keys)
    return inter / total if total else 0.0

def edit_distance(a: List[str], b: List[str]) -> int:
    """Token-level Levenshtein distance."""
    # DP
    m, n = len(a), len(b)
    dp = [[0]*(n+1) for _ in range(m+1)]
    for i in range(m+1):
        dp[i][0] = i
    for j in range(n+1):
        dp[0][j] = j
    for i in range(1, m+1):
        for j in range(1, n+1):
            cost = 0 if a[i-1] == b[j-1] else 1
            dp[i][j] = min(
                dp[i-1][j] + 1,
                dp[i][j-1] + 1,
                dp[i-1][j-1] + cost
            )
    return dp[m][n]

def normalized_edit_similarity(a: List[str], b: List[str]) -> float:
    """1 - normalized edit distance."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    dist = edit_distance(a, b)
    denom = max(len(a), len(b))
    return 1.0 - (dist / denom if denom else 0.0)

def align_turns(pred_turns: List[str], ref_turns: List[str]) -> List[Tuple[Optional[str], Optional[str]]]:
    """
    Simple alignment: index-based with truncation/padding.
    In real systems you could use Hungarian alignment with cost matrix.
    """
    L = max(len(pred_turns), len(ref_turns), 1)
    aligned: List[Tuple[Optional[str], Optional[str]]] = []
    for i in range(L):
        p = pred_turns[i] if i < len(pred_turns) else None
        r = ref_turns[i] if i < len(ref_turns) else None
        aligned.append((p, r))
    return aligned

@dataclass
class AccuracyReport:
    overall_accuracy: float
    lexical_similarity: float
    structural_similarity: float
    faithfulness_similarity: float
    details: Dict[str, float]

    def to_dict(self) -> Dict[str, float]:
        d = {
            "overall_accuracy": self.overall_accuracy,
            "lexical_similarity": self.lexical_similarity,
            "structural_similarity": self.structural_similarity,
            "faithfulness_similarity": self.faithfulness_similarity,
        }
        d.update({f"detail/{k}": v for k, v in self.details.items()})
        return d


def score_dialogue_accuracy(pred_text: str, ref_text: str) -> AccuracyReport:
    pred_turns = extract_dialogue_turns(pred_text)
    ref_turns = extract_dialogue_turns(ref_text)

    aligned = align_turns(pred_turns, ref_turns)

    lexical_scores: List[float] = []
    faith_scores: List[float] = []
    structural_hits: int = 0
    structural_total: int = len(aligned)

    for i, (p, r) in enumerate(aligned):
        if p is None or r is None:
            lexical_scores.append(0.0)
            faith_scores.append(0.0)
            continue

        p_tok = tokenize(p)
        r_tok = tokenize(r)

        # lexical similarity: combination of Jaccard + normalized edit similarity
        jac = jaccard(p_tok, r_tok)
        edit_sim = normalized_edit_similarity(p_tok, r_tok)
        lexical = 0.55 * jac + 0.45 * edit_sim
        lexical_scores.append(lexical)

        # faithfulness proxy: n-gram multiset overlap
        faith = multiset_overlap(p_tok, r_tok, n=3)
        faith_scores.append(faith)

        # structural hit: exact (normalized) turn match
        if normalize_text(p) == normalize_text(r):
            structural_hits += 1

    lexical_similarity = sum(lexical_scores) / len(lexical_scores) if lexical_scores else 0.0
    faithfulness_similarity = sum(faith_scores) / len(faith_scores) if faith_scores else 0.0
    structural_similarity = structural_hits / structural_total if structural_total else 0.0

    # Overall rubric (game-friendly weights; tune as desired)
    overall_accuracy = (
        0.45 * lexical_similarity +
        0.30 * faithfulness_similarity +
        0.25 * structural_similarity
    )

    details = {
        "turn_count_pred": float(len(pred_turns)),
        "turn_count_ref": float(len(ref_turns)),
        "avg_turn_lexical": lexical_similarity,
        "avg_turn_faithfulness": faithfulness_similarity,
        "struct_hits": float(structural_hits),
        "struct_total": float(structural_total),
    }

    return AccuracyReport(
        overall_accuracy=overall_accuracy,
        lexical_similarity=lexical_similarity,
        structural_similarity=structural_similarity,
        faithfulness_similarity=faithfulness_similarity,
        details=details
    )


# ----------------------------
# LLM-like Concept Stub
# ----------------------------

@dataclass
class DialogueSpec:
    system_prompt: str
    expected_dialogue: str


class VerbiageRecognizerLLM:
    """
    Conceptual LLM:
    - "recognizes" dialogue from an input prompt/context
    - outputs candidate dialogue
    Replace generate() with real LLM inference as needed.
    """

    def __init__(self, temperature: float = 0.2):
        self.temperature = temperature

    def generate(self, dialogue_goal: str) -> str:
        """
        Placeholder generation:
        For concept purposes, we echo a structured response influenced by the goal.
        In production, call a real LLM and then score with score_dialogue_accuracy().
        """
        goal = normalize_text(dialogue_goal)
        # Heuristic: attempt to produce a dialogue-like format.
        # You can replace this with real generation logic.
        if "greet" in goal or "hello" in goal or "hi" in goal:
            return "User: Hello.\nAssistant: Hi! How can I help you?"
        if "ask" in goal or "question" in goal:
            return "User: What is the answer?\nAssistant: The answer depends on the constraints."
        if "confirm" in goal or "yes" in goal:
            return "User: Please confirm.\nAssistant: Confirmed."
        # Default
        return "User: [dialogue]\nAssistant: [response]"

    def evaluate(self, pred_dialogue: str, expected_dialogue: str) -> AccuracyReport:
        return score_dialogue_accuracy(pred_dialogue, expected_dialogue)


# ----------------------------
# Demo / Usage
# ----------------------------

def main():
    llm = VerbiageRecognizerLLM()

    # Example: goal -> generated dialogue -> accuracy vs expected
    goal = "Please greet the user"
    expected = "User: Hello.\nAssistant: Hi! How can I help you?"

    pred = llm.generate(goal)
    report = llm.evaluate(pred, expected)

    print("=== PREDICTED DIALOGUE ===")
    print(pred)
    print("\n=== ACCURACY REPORT ===")
    for k, v in report.to_dict().items():
        print(f"{k:28s}: {v:.4f}")

if __name__ == "__main__":
    main()
