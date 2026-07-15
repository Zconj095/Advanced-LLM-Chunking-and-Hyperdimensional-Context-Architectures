"""
llm_verbiage_connector.py

Concept: A "properly connecting spoken verbiage" module.
Goal: take raw speech-like text (disfluencies, fragments, partial sentences),
segment it into meaningful utterance units, resolve local references,
and generate a coherent connected sequence—while preserving intent.

This is NOT a full LLM implementation. It provides:
- a pipeline abstraction to connect spoken verbiage
- lightweight heuristics for speech cleanup + continuity
- optional integration stubs for a real LLM backend
- scoring of coherence/consistency to choose best assembly
"""

from __future__ import annotations

import re
import math
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple, Any


# ----------------------------
# Text utilities (speech-like)
# ----------------------------

DISFLUENCY_PATTERNS = [
    r"\b(um+|uh+|erm+|like)\b",
    r"\b(you know|i mean)\b",
    r"\b(so+|okay+|right+)\b",
]
FILLER_RE = re.compile("|".join(DISFLUENCY_PATTERNS), flags=re.IGNORECASE)

# Fragment patterns: short lines that often need joining
FRAGMENT_RE = re.compile(r"^\s*(?:(?:\w+\s*){0,6})$", flags=re.IGNORECASE)

SENT_END_RE = re.compile(r"([.!?]+)\s+")


def normalize_whitespace(s: str) -> str:
    s = s.replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    s = re.sub(r"\s+", " ", s).strip()
    return s


def strip_disfluencies(s: str) -> str:
    # Replace disfluency tokens with nothing, but keep surrounding whitespace sane.
    s = FILLER_RE.sub("", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Remove leftover double spaces before punctuation
    s = re.sub(r"\s+([,.!?;:])", r"\1", s)
    return s


def sentence_split(utterance: str) -> List[str]:
    """
    Split on sentence boundaries but also keep "speech fragments" as units.
    """
    utterance = normalize_whitespace(utterance)
    if not utterance:
        return []

    # If there are explicit sentence endings, split them; else treat as one chunk.
    if re.search(r"[.!?]", utterance):
        parts = re.split(r"(?<=[.!?])\s+", utterance)
        return [p.strip() for p in parts if p.strip()]
    else:
        return [utterance]


def is_fragment(u: str) -> bool:
    u = normalize_whitespace(u)
    if not u:
        return False
    # Very short utterances are likely fragments in speech
    if len(u) <= 20 and not re.search(r"[.!?]", u):
        return True
    # Also if it matches "too few words"
    if FRAGMENT_RE.match(u):
        return True
    return False


def cap_first_sentence(s: str) -> str:
    s = s.strip()
    if not s:
        return s
    return s[0].upper() + s[1:]


# -----------------------------------------
# "Properly connecting verbiage" core
# -----------------------------------------

@dataclass
class AssemblyCandidate:
    text: str
    score: float
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class VerbiageConnectorConfig:
    # How much we penalize disfluencies / fragments
    fragment_penalty: float = 0.45
    disfluency_penalty: float = 0.25

    # Coherence heuristics
    punctuation_bonus: float = 0.20
    pronoun_continuity_bonus: float = 0.15
    verb_overlap_bonus: float = 0.10

    # Windowing for joining adjacent units
    max_join_window: int = 4


class VerbiageConnector:
    """
    A coherence-preserving connector that:
    1) cleans speech-like text
    2) segments into units
    3) assembles a connected sequence using local continuity heuristics
    """

    def __init__(self, config: Optional[VerbiageConnectorConfig] = None):
        self.cfg = config or VerbiageConnectorConfig()

    def _pronouns(self) -> set:
        return {"it", "this", "that", "they", "them", "he", "she", "we", "i", "you", "me", "him", "her"}

    def _extract_content_words(self, s: str) -> set:
        # Extremely simple content-word proxy: alphabetic tokens minus stop-ish list
        stop = {
            "the", "a", "an", "and", "or", "but", "if", "to", "of", "in", "on", "for",
            "with", "at", "by", "from", "as", "is", "are", "was", "were", "be", "been",
            "being", "do", "does", "did", "so", "than", "then"
        }
        toks = re.findall(r"[A-Za-z']+", s.lower())
        return {t for t in toks if t not in stop and len(t) > 2}

    def _disfluency_count(self, s: str) -> int:
        matches = re.findall(FILLER_RE, s)
        # `re.findall` with alternations returns varying forms; approximate by counting token-like regions
        return len(matches)

    def _score_candidate(self, assembled: str, units: List[str], joined_map: List[Tuple[int, int]]) -> float:
        """
        Scoring uses cheap-but-useful signals:
        - punctuation presence
        - fewer fragments
        - continuity of content words / pronouns
        """
        text = assembled.strip()

        punctuation = 1.0 if re.search(r"[.!?]$", text) else 0.0
        punctuation_score = punctuation * self.cfg.punctuation_bonus

        fragment_pen = 0.0
        for u in units:
            if is_fragment(u):
                fragment_pen += self.cfg.fragment_penalty

        disfl_cnt = self._disfluency_count(assembled)
        disfl_pen = (disfl_cnt / 2.0) * self.cfg.disfluency_penalty

        # Continuity: overlap of content words between adjacent original units
        pron = self._pronouns()
        tokens_units = [self._extract_content_words(u) for u in units]
        overlap_score = 0.0
        for i in range(len(units) - 1):
            inter = tokens_units[i] & tokens_units[i + 1]
            overlap_score += len(inter) * self.cfg.verb_overlap_bonus

        # Pronoun continuity: if pronouns appear in adjacent units, slightly boost
        pron_score = 0.0
        for i in range(len(units) - 1):
            if any(p in units[i].lower() for p in pron) and any(p in units[i + 1].lower() for p in pron):
                pron_score += self.cfg.pronoun_continuity_bonus

        # Slight encouragement for shorter assembled text (less clutter)
        length_score = -0.01 * max(0, len(text) - 220)

        score = punctuation_score + overlap_score + pron_score + length_score - fragment_pen - disfl_pen
        return score

    def _assemble_greedy(self, units: List[str]) -> AssemblyCandidate:
        """
        Greedy assembly:
        - join fragments to neighbors
        - ensure minimal punctuation and final end punctuation if missing
        """
        cleaned_units = [strip_disfluencies(normalize_whitespace(u)) for u in units]
        cleaned_units = [u for u in cleaned_units if u]

        if not cleaned_units:
            return AssemblyCandidate(text="", score=-1e9, meta={})

        out: List[str] = []
        i = 0
        joined_map: List[Tuple[int, int]] = []

        while i < len(cleaned_units):
            cur = cleaned_units[i]

            # If current looks like a fragment, merge into next if possible.
            if is_fragment(cur) and i + 1 < len(cleaned_units):
                merged = f"{cur} {cleaned_units[i+1]}".strip()
                out.append(merged)
                joined_map.append((i, i + 1))
                i += 2
                continue

            # Otherwise add as-is
            out.append(cur)
            i += 1

        assembled = normalize_whitespace(" ".join(out))
        assembled = cap_first_sentence(assembled)

        # Ensure terminal punctuation (common in "connected speech transcription")
        if assembled and not re.search(r"[.!?]$", assembled):
            assembled += "."

        score = self._score_candidate(assembled, cleaned_units, joined_map)
        return AssemblyCandidate(text=assembled, score=score, meta={"joined": joined_map})

    def connect(self, spoken: str) -> str:
        """
        Public API: connect spoken verbiage into a coherent sequence.
        """
        spoken = spoken or ""
        spoken = normalize_whitespace(spoken)
        if not spoken.strip():
            return ""

        # Split into sentence-like units first
        units = sentence_split(spoken)

        # If input is already short and sentence-like, just clean + polish lightly
        if len(units) <= 1 and not is_fragment(units[0]):
            out = strip_disfluencies(units[0])
            out = normalize_whitespace(out)
            out = cap_first_sentence(out)
            if out and not re.search(r"[.!?]$", out):
                out += "."
            return out

        # Assemble
        cand = self._assemble_greedy(units)
        return cand.text


# -----------------------------------------
# Optional: LLM backend integration stub
# -----------------------------------------

class LLMBackend:
    """
    Stub interface. Replace `generate` with calls to your actual LLM provider.
    """

    def generate(self, prompt: str, **kwargs) -> str:
        raise NotImplementedError("Connect this to your actual LLM provider.")


def llm_refine_connected_text(
    backend: LLMBackend,
    raw_spoken: str,
    connected: str,
    max_chars: int = 1400,
) -> str:
    """
    Optional refinement pass: ask the LLM to preserve meaning while improving fluency.

    Designed as a "transpiler": raw -> connected -> refined (final).
    """
    prompt = f"""You are a text fluency refiner for speech transcripts.
Preserve the meaning exactly. Remove awkward fragments/disfluencies.
Keep pronoun reference consistent. Output only the improved connected text.

RAW SPOKEN:
{raw_spoken}

CONNECTED (draft):
{connected}

IMPROVED CONNECTED TEXT:"""
    out = backend.generate(prompt, temperature=0.2)
    out = normalize_whitespace(out)
    if len(out) > max_chars:
        out = out[:max_chars].rsplit(" ", 1)[0] + "..."
    return out


# -----------------------------------------
# Demo
# -----------------------------------------

if __name__ == "__main__":
    vc = VerbiageConnector()

    samples = [
        "um I was like thinking, we should ship it today. you know, like the API piece is tricky",
        "okay so basically we need to connect the outputs and then it should work",
        "uh. so. wait. what do you mean",
    ]

    for s in samples:
        print("RAW:      ", s)
        print("CONNECTED:", vc.connect(s))
        print("-" * 60)
