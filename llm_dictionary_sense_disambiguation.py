# llm_dictionary_sense_disambiguation.py
# ------------------------------------------------------------
# Concept: An "LLM-like" sense engine that determines
# (a) which custom dictionary a term belongs to,
# (b) which definition/sense is being used when a term
#     has multiple definitions across multiple dictionaries.
#
# This file provides:
#   - Data structures for multiple dictionaries/senses
#   - A lightweight disambiguation scorer using context overlap
#   - A deterministic "dispatcher" that picks the best dictionary+sense
#   - An interface you can plug into a real LLM later
#
# No magical feel: purely computational sense selection.

from __future__ import annotations

import re
import math
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Iterable


# -----------------------------
# Utilities
# -----------------------------

_WORD_RE = re.compile(r"[A-Za-z0-9_]+(?:'[A-Za-z0-9_]+)?")

def tokenize(text: str) -> List[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]

def normalize(text: str) -> str:
    text = text.lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text

def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    A = set(a)
    B = set(b)
    if not A and not B:
        return 1.0
    if not A or not B:
        return 0.0
    return len(A & B) / len(A | B)

def cosine_bow(vec_a: Dict[str, float], vec_b: Dict[str, float]) -> float:
    # Sparse cosine similarity for bag-of-words
    dot = 0.0
    norm_a = 0.0
    norm_b = 0.0
    for k, v in vec_a.items():
        norm_a += v * v
        dot += v * vec_b.get(k, 0.0)
    for v in vec_b.values():
        norm_b += v * v
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (math.sqrt(norm_a) * math.sqrt(norm_b))


# -----------------------------
# Data model
# -----------------------------

@dataclass(frozen=True)
class Sense:
    """
    A specific definition of a term in a given dictionary.
    """
    definition: str
    # "Tags" / domain cues / keywords that describe when this sense is used.
    # These can be populated manually or extracted offline.
    tags: Tuple[str, ...] = ()
    # Example phrases that often accompany this sense.
    # Used for context matching heuristics.
    examples: Tuple[str, ...] = ()

@dataclass(frozen=True)
class DictionaryEntry:
    """
    A term that exists in a specific custom dictionary.
    It has multiple senses (definitions).
    """
    term: str
    senses: Tuple[Sense, ...]

@dataclass(frozen=True)
class SenseMatch:
    """
    Result of disambiguation.
    """
    term: str
    dictionary_name: str
    sense_index: int
    definition: str
    confidence: float
    scores: Dict[str, float]


class CustomDictionary:
    """
    Holds a mapping: term -> DictionaryEntry
    """
    def __init__(self, name: str):
        self.name = name
        self._entries: Dict[str, DictionaryEntry] = {}

    def add_term(self, term: str, senses: List[Sense]) -> None:
        t = term.lower()
        self._entries[t] = DictionaryEntry(term=t, senses=tuple(senses))

    def has_term(self, term: str) -> bool:
        return term.lower() in self._entries

    def get_entry(self, term: str) -> DictionaryEntry:
        return self._entries[term.lower()]

    def __repr__(self) -> str:
        return f"CustomDictionary(name={self.name}, entries={len(self._entries)})"


# -----------------------------
# Disambiguation engine
# -----------------------------

class SenseDisambiguator:
    """
    Core idea:
      - For each dictionary where term exists:
          - For each sense in that dictionary:
              compute a score using context vs sense cues (tags/examples/definition tokens)
      - Select argmax score over (dictionary, sense)
      - Provide confidence and evidence scores.
    """
    def __init__(
        self,
        dictionaries: List[CustomDictionary],
        *,
        definition_weight: float = 0.30,
        tag_weight: float = 0.45,
        example_weight: float = 0.25,
        prior_dictionary_bonus: Optional[Dict[str, float]] = None,
    ):
        self.dictionaries = dictionaries
        self.definition_weight = definition_weight
        self.tag_weight = tag_weight
        self.example_weight = example_weight
        self.prior_dictionary_bonus = prior_dictionary_bonus or {}

    def _bow(self, tokens: List[str]) -> Dict[str, float]:
        # simple count-based BoW
        out: Dict[str, float] = {}
        for t in tokens:
            out[t] = out.get(t, 0.0) + 1.0
        return out

    def _score_sense(
        self,
        *,
        context_tokens: List[str],
        target_term: str,
        sense: Sense,
        include_definition: bool = True,
    ) -> Tuple[float, Dict[str, float]]:
        """
        Scoring components:
          - Tag overlap (Jaccard)
          - Example overlap (Jaccard on example tokens vs context)
          - Definition overlap (cosine-ish via BoW cosine)
        """
        context_set = set(context_tokens)
        tags = [t.lower() for t in sense.tags]
        example_text = " ".join(sense.examples).strip()
        example_tokens = tokenize(example_text) if example_text else []
        def_tokens = tokenize(sense.definition) if include_definition else []

        # Prevent trivial "term itself" dominating
        context_wo_term = [w for w in context_tokens if w != target_term.lower()]
        context_set_wo_term = set(context_wo_term)

        # Tag match
        if tags:
            tag_j = jaccard(tags, context_set_wo_term)
        else:
            tag_j = 0.0

        # Example match
        if example_tokens:
            ex_j = jaccard(example_tokens, context_set_wo_term)
        else:
            ex_j = 0.0

        # Definition match (cosine on BoW)
        def_bow = self._bow(def_tokens)
        ctx_bow = self._bow(context_wo_term)
        def_cos = cosine_bow(def_bow, ctx_bow)

        # Weighted sum
        raw = (
            self.tag_weight * tag_j +
            self.example_weight * ex_j +
            self.definition_weight * def_cos
        )

        # A small calibration: if everything is zero, return 0
        scores = {
            "tag_jaccard": float(tag_j),
            "example_jaccard": float(ex_j),
            "definition_cosine": float(def_cos),
        }
        return raw, scores

    def disambiguate(
        self,
        term: str,
        context: str,
        *,
        window: Optional[int] = None,
    ) -> SenseMatch:
        """
        Select best dictionary+definition for 'term' given 'context'.
        window: if provided, only uses that many tokens around the first term occurrence.
        """
        t = term.lower()
        tokens = tokenize(context)

        # Optional: local context window around first occurrence
        if window is not None and window > 0 and t in tokens:
            idx = tokens.index(t)
            left = max(0, idx - window)
            right = min(len(tokens), idx + window + 1)
            context_tokens = tokens[left:right]
        else:
            context_tokens = tokens

        best: Optional[SenseMatch] = None

        for d in self.dictionaries:
            if not d.has_term(t):
                continue

            entry = d.get_entry(t)
            for si, sense in enumerate(entry.senses):
                score, components = self._score_sense(
                    context_tokens=context_tokens,
                    target_term=t,
                    sense=sense,
                )

                # dictionary prior bonus (optional)
                prior = self.prior_dictionary_bonus.get(d.name, 0.0)
                score_adj = score + prior

                # confidence transform (bounded)
                confidence = 1.0 / (1.0 + math.exp(-6.0 * (score_adj - 0.25)))

                if best is None or confidence > best.confidence:
                    best = SenseMatch(
                        term=t,
                        dictionary_name=d.name,
                        sense_index=si,
                        definition=sense.definition,
                        confidence=float(confidence),
                        scores={**components, "score_adj": float(score_adj)},
                    )

        if best is None:
            raise ValueError(f"Term '{term}' not found in any provided dictionaries.")

        return best

    def disambiguate_many(self, items: List[Tuple[str, str]]) -> List[SenseMatch]:
        return [self.disambiguate(term, ctx) for term, ctx in items]


# -----------------------------
# Example: build two custom dictionaries
# -----------------------------

def build_demo_dictionaries() -> List[CustomDictionary]:
    """
    Demo dictionaries illustrating "term with multiple definitions across dictionaries".
    Replace with your own dictionaries/senses.
    """
    # Dictionary 1: general dictionary / everyday usage
    general = CustomDictionary("GeneralLanguage")

    # Term: "bank"
    general.add_term(
        "bank",
        senses=[
            Sense(
                definition="a financial institution that accepts deposits and provides loans",
                tags=("finance", "account", "loan", "deposit", "interest"),
                examples=("I opened an account at the bank", "The bank approved my loan"),
            ),
            Sense(
                definition="the land alongside a river or stream",
                tags=("river", "water", "shore", "stream", "floodplain"),
                examples=("We sat on the bank of the river", "The bank was muddy after rain"),
            ),
        ],
    )

    # Dictionary 2: geoscience / hydrology usage
    hydro = CustomDictionary("HydrologyGlossary")
    hydro.add_term(
        "bank",
        senses=[
            Sense(
                definition="the geomorphic boundary of a river channel, including left/right banks",
                tags=("channel", "geomorphology", "river", "left", "right"),
                examples=("Map the bank and channel width", "Erosion on the river bank"),
            ),
            Sense(
                definition="a river's capacity area where water spreads during floods (flood bank / floodplain region)",
                tags=("flood", "plain", "capacity", "overflow"),
                examples=("During storms, flood banks expand", "The flood bank overflowed"),
            ),
        ],
    )

    # Term: "cell"
    general.add_term(
        "cell",
        senses=[
            Sense(
                definition="a small compartment, especially in a prison or a structure",
                tags=("prison", "room", "detention", "confinement"),
                examples=("He was moved to a different cell", "The cell door creaked"),
            ),
            Sense(
                definition="the basic unit of life in biology, capable of carrying out vital processes",
                tags=("biology", "organism", "mitochondria", "nucleus"),
                examples=("Cells divide by mitosis", "The cell contains DNA"),
            ),
        ],
    )
    bio = CustomDictionary("BioChemLexicon")
    bio.add_term(
        "cell",
        senses=[
            Sense(
                definition="a biological cell: membrane-bound unit with cytoplasm and genetic material",
                tags=("membrane", "cytoplasm", "dna", "nucleus"),
                examples=("The cell membrane regulates transport", "DNA is inside the nucleus"),
            ),
            Sense(
                definition="a functional unit in an assay or technology (e.g., reaction cell in lab contexts)",
                tags=("assay", "lab", "reaction", "electrode", "electrochemical"),
                examples=("Load the sample into the reaction cell", "Measure voltage in the cell"),
            ),
        ],
    )

    return [general, hydro, bio]


# -----------------------------
# Public API
# -----------------------------

class SenseAwareTermResolver:
    """
    High-level wrapper: you supply dictionaries,
    then ask the resolver which dictionary sense is used by context.
    """
    def __init__(self, dictionaries: List[CustomDictionary]):
        self.engine = SenseDisambiguator(dictionaries)

    def resolve(self, term: str, context: str) -> SenseMatch:
        return self.engine.disambiguate(term, context)


# -----------------------------
# If run directly: quick demo
# -----------------------------

if __name__ == "__main__":
    dictionaries = build_demo_dictionaries()
    resolver = SenseAwareTermResolver(dictionaries)

    tests = [
        ("bank", "I deposited money at the bank and the interest rate is high."),
        ("bank", "After the storm, the river overflowed and flooded the bank."),
        ("cell", "The microscope shows a cell dividing rapidly."),
        ("cell", "The sample is placed into the reaction cell and voltage is measured."),
    ]

    for term, ctx in tests:
        match = resolver.resolve(term, ctx)
        print("\n=== Resolution ===")
        print("Term:", term)
        print("Context:", ctx)
        print("Dictionary:", match.dictionary_name)
        print("Sense #:", match.sense_index)
        print("Definition:", match.definition)
        print("Confidence:", round(match.confidence, 4))
        print("Evidence:", {k: round(v, 4) for k, v in match.scores.items()})
