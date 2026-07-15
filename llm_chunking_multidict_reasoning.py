# llm_chunking_multidict_reasoning.py
"""
Concept: Multi-dictionary chunking, cross-referencing, and validation for
LLM-style understanding + reasoning across multiple English dictionaries.

What this file implements (game/AI-ready design):
1) Chunking: split text into semantic chunks with stable IDs.
2) Dictionary-aware token/word provenance: for each recognized word,
   track which dictionary/dictionaries contain which sense/meaning signal.
3) Cross-reference graph: connect (chunk -> word -> dictionary -> sense)
   and maintain consistency constraints across dictionaries.
4) Reasoning + validation: run layered checks to estimate confidence and
   detect disagreements (polysemy, mismatch, low-evidence senses).
5) High-accuracy mode: conservative acceptance with calibration.
6) “Transpile/assemble” metaphor in code: each pipeline stage produces
   artifacts that downstream stages compile/validate.

Note:
- This is a framework. It includes dictionary adapters, but does not depend
  on proprietary dictionary APIs.
- For real dictionary coverage, plug in adapters that provide:
  - contains_word(word) -> bool
  - get_senses(word) -> list of Sense objects with definitions/examples
  - match_definition(context_text, sense) -> evidence score in [0, 1]
"""

from __future__ import annotations

import re
import math
import uuid
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Iterable, Any


# -----------------------------
# Utilities
# -----------------------------

WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")
SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


def normalize_word(w: str) -> str:
    w = w.strip().lower()
    # light stemming/normalization for demo purposes (plug real morphology later)
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def softmax(xs: List[float], temperature: float = 1.0) -> List[float]:
    if not xs:
        return []
    t = max(temperature, 1e-9)
    m = max(xs)
    exps = [math.exp((x - m) / t) for x in xs]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def cosine_sim(a: List[float], b: List[float]) -> float:
    # small, safe cosine similarity
    if len(a) != len(b) or not a or not b:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(y * y for x in b)) or 1.0
    return dot / (na * nb)


def uuid_short() -> str:
    return uuid.uuid4().hex[:12]


# -----------------------------
# Core data structures
# -----------------------------

@dataclass(frozen=True)
class Sense:
    id: str
    definition: str
    examples: List[str] = field(default_factory=list)
    # optional tags: part-of-speech, register, domain, etc.
    tags: Dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class DictionaryMeta:
    name: str
    version: str = "unknown"
    url: str = ""


@dataclass
class DictionaryAdapter:
    """
    Adapter interface: integrate real dictionaries.

    For accuracy, implement:
    - contains_word
    - get_senses
    - match_definition(context_text, sense): return evidence score [0,1]

    You can also add caching to this adapter.
    """
    meta: DictionaryMeta

    def contains_word(self, word: str) -> bool:
        raise NotImplementedError

    def get_senses(self, word: str) -> List[Sense]:
        raise NotImplementedError

    def match_definition(self, context_text: str, sense: Sense) -> float:
        """
        Evidence score indicating how well the sense matches the context.
        Replace with embedding similarity / lexical overlap / WSD model, etc.
        """
        raise NotImplementedError


@dataclass
class Chunk:
    id: str
    text: str
    start_char: int
    end_char: int
    words: List[str]


@dataclass
class WordProvenance:
    word: str
    normalized: str
    present_in: Dict[str, bool]  # dictionary name -> contains?
    # dictionary name -> list of candidate senses with evidence
    sense_candidates: Dict[str, List[Tuple[Sense, float]]] = field(default_factory=dict)


@dataclass
class SenseSelection:
    word: str
    normalized: str
    chosen_sense_by_dict: Dict[str, Tuple[Sense, float]] = field(default_factory=dict)
    # global chosen sense for the word (across dictionaries)
    global_choice: Optional[Tuple[Sense, float]] = None
    disagreement: bool = False
    notes: List[str] = field(default_factory=list)


@dataclass
class CrossRefEdge:
    chunk_id: str
    word: str
    dict_name: str
    sense_id: str
    evidence: float


@dataclass
class ValidationReport:
    overall_confidence: float
    word_level: Dict[str, SenseSelection]
    crossref_edges: List[CrossRefEdge]
    chunk_consistency: Dict[str, float]
    disagreements: List[str]
    accepted_statement: str


# -----------------------------
# Example dictionary adapters (demo)
# -----------------------------

class ToyDictionaryAdapter(DictionaryAdapter):
    """
    A tiny demonstration adapter with built-in data.
    Replace with real adapters for Oxford/Merriam-Webster/Collins etc.
    """
    def __init__(self, name: str, senses_db: Dict[str, List[Sense]], version: str = "toy"):
        super().__init__(meta=DictionaryMeta(name=name, version=version))
        self._db = senses_db

    def contains_word(self, word: str) -> bool:
        return normalize_word(word) in self._db

    def get_senses(self, word: str) -> List[Sense]:
        return self._db.get(normalize_word(word), [])

    def match_definition(self, context_text: str, sense: Sense) -> float:
        # naive evidence: overlap between content words in definition and context
        ctx = set(WORD_RE.findall(context_text.lower()))
        defw = set(WORD_RE.findall(sense.definition.lower()))
        if not defw:
            return 0.0
        overlap = len(ctx & defw)
        # evidence smoothing
        return max(0.0, min(1.0, (overlap / max(len(defw), 1)) * 1.7))


# -----------------------------
# Chunking / tokenization
# -----------------------------

def chunk_text(text: str, max_words: int = 28) -> List[Chunk]:
    """
    Semantic-ish chunking:
    - split into sentences
    - then pack sentences into chunks with a max word limit
    """
    sentences = SENT_SPLIT_RE.split(text.strip())
    # compute sentence start indices approximately
    # (for a production version, implement robust span tracking)
    chunks: List[Chunk] = []
    cur_words: List[str] = []
    cur_sentences: List[str] = []
    cur_start = 0

    running_pos = 0
    sent_spans: List[Tuple[str, int, int]] = []
    for s in sentences:
        # find the sentence in text starting from running_pos
        idx = text.find(s, running_pos)
        if idx < 0:
            idx = running_pos
        end = idx + len(s)
        sent_spans.append((s, idx, end))
        running_pos = end

    for s, st, en in sent_spans:
        words = [normalize_word(w) for w in WORD_RE.findall(s)]
        # if adding would exceed, flush
        if cur_words and (len(cur_words) + len(words) > max_words):
            chunk_text_str = " ".join(cur_sentences).strip()
            chunk_id = uuid_short()
            chunks.append(
                Chunk(
                    id=chunk_id,
                    text=chunk_text_str,
                    start_char=cur_start,
                    end_char=en,  # approximate
                    words=cur_words[:],
                )
            )
            cur_words = []
            cur_sentences = []
            cur_start = st
        if not cur_words:
            cur_start = st
        cur_words.extend(words)
        cur_sentences.append(s)

    if cur_sentences:
        chunk_text_str = " ".join(cur_sentences).strip()
        chunk_id = uuid_short()
        last_end = sent_spans[-1][2] if sent_spans else len(text)
        chunks.append(
            Chunk(
                id=chunk_id,
                text=chunk_text_str,
                start_char=cur_start,
                end_char=last_end,
                words=cur_words[:],
            )
        )
    return chunks


# -----------------------------
# Cross-reference and validation engine
# -----------------------------

class MultiDictionaryReasoner:
    def __init__(
        self,
        dictionaries: List[DictionaryAdapter],
        *,
        high_accuracy: bool = True,
        acceptance_threshold: float = 0.88,
        disagreement_threshold: float = 0.35,
        temperature: float = 0.7,
    ):
        self.dictionaries = dictionaries
        self.high_accuracy = high_accuracy
        self.acceptance_threshold = acceptance_threshold
        self.disagreement_threshold = disagreement_threshold
        self.temperature = temperature

    def _word_provenance_in_chunk(self, chunk: Chunk) -> List[WordProvenance]:
        """
        For each word: record which dictionaries contain it and candidate senses.
        """
        unique_words = sorted(set(chunk.words))
        provenances: List[WordProvenance] = []

        for w in unique_words:
            present_in: Dict[str, bool] = {}
            sense_candidates: Dict[str, List[Tuple[Sense, float]]] = {}

            for d in self.dictionaries:
                dn = d.meta.name
                is_present = d.contains_word(w)
                present_in[dn] = is_present
                if not is_present:
                    continue

                senses = d.get_senses(w)
                candidates: List[Tuple[Sense, float]] = []
                for sense in senses:
                    ev = d.match_definition(chunk.text, sense)
                    # keep only plausible evidence
                    if ev > 0.0:
                        candidates.append((sense, ev))
                # sort by evidence
                candidates.sort(key=lambda x: x[1], reverse=True)
                # keep top K for speed
                sense_candidates[dn] = candidates[:6]

            provenances.append(
                WordProvenance(
                    word=w, normalized=w, present_in=present_in, sense_candidates=sense_candidates
                )
            )
        return provenances

    def _select_senses(self, prov: WordProvenance) -> SenseSelection:
        """
        Choose best sense per dictionary, then globalize with calibration.
        """
        chosen: Dict[str, Tuple[Sense, float]] = {}
        for d in self.dictionaries:
            dn = d.meta.name
            candidates = prov.sense_candidates.get(dn, [])
            if not candidates:
                continue
            best_sense, best_ev = candidates[0]
            chosen[dn] = (best_sense, best_ev)

        # global choice across dictionaries:
        # compute a score that favors (evidence, agreement, presence)
        # and penalizes disagreement.
        scores = []
        dict_names = list(chosen.keys())
        for dn in dict_names:
            scores.append(chosen[dn][1])

        # if no choices, return empty selection
        if not chosen:
            return SenseSelection(word=prov.word, normalized=prov.normalized, global_choice=None)

        # probabilistic aggregation
        probs = softmax(scores, temperature=self.temperature)
        # pick dictionary winner as global candidate to keep it conservative
        # (high accuracy mode would do more robust consensus; we implement mild version)
        winners = sorted(
            zip(dict_names, probs), key=lambda x: x[1], reverse=True
        )
        winner_dn, winner_p = winners[0]
        global_choice = chosen[winner_dn]

        # disagreement detection:
        # if other dictionaries disagree strongly on evidence-weighted sense IDs
        sense_ids = [chosen[dn][0].id for dn in dict_names]
        distinct_ids = set(sense_ids)
        disagreement = len(distinct_ids) > 1

        notes: List[str] = []
        if disagreement:
            # compute evidence spread
            evs = [chosen[dn][1] for dn in dict_names]
            ev_min = min(evs)
            ev_max = max(evs)
            if (ev_max - ev_min) > self.disagreement_threshold:
                notes.append(
                    f"Sense disagreement across dictionaries (evidence spread {ev_max:.2f}-{ev_min:.2f})."
                )
            else:
                notes.append("Potential polysemy; dictionary senses differ but evidence is closer.")

        return SenseSelection(
            word=prov.word,
            normalized=prov.normalized,
            chosen_sense_by_dict=chosen,
            global_choice=global_choice,
            disagreement=disagreement,
            notes=notes,
        )

    def _crossref_edges_for_chunk(self, chunk: Chunk, prov_list: List[WordProvenance]) -> List[CrossRefEdge]:
        edges: List[CrossRefEdge] = []
        for prov in prov_list:
            sel = self._select_senses(prov)
            # use the selected sense per dictionary if available
            for dn, (sense, ev) in sel.chosen_sense_by_dict.items():
                edges.append(
                    CrossRefEdge(
                        chunk_id=chunk.id,
                        word=prov.normalized,
                        dict_name=dn,
                        sense_id=sense.id,
                        evidence=ev,
                    )
                )
        return edges

    def _chunk_consistency_score(self, chunk: Chunk, prov_list: List[WordProvenance]) -> float:
        """
        Measure consistency:
        - if many words are present only in one dictionary -> lower confidence
        - if many words have disagreement -> lower confidence
        - if evidence is high -> higher confidence
        """
        if not prov_list:
            return 0.0

        disagreements = 0
        present_counts = []
        evidences = []

        for prov in prov_list:
            sel = self._select_senses(prov)
            present_counts.append(sum(1 for dn, ok in prov.present_in.items() if ok))
            if sel.disagreement:
                disagreements += 1
            if sel.global_choice:
                evidences.append(sel.global_choice[1])

        avg_ev = sum(evidences) / max(1, len(evidences))
        avg_presence = sum(present_counts) / max(1, len(present_counts))
        disagreement_rate = disagreements / max(1, len(prov_list))

        # normalized presence against number of dictionaries
        max_presence = max(1, len(self.dictionaries))
        presence_term = min(1.0, avg_presence / max_presence)

        # combine terms
        score = 0.55 * avg_ev + 0.25 * presence_term + 0.20 * (1.0 - disagreement_rate)
        return max(0.0, min(1.0, score))

    def validate_and_reason(self, text: str) -> ValidationReport:
        chunks = chunk_text(text, max_words=28)

        all_edges: List[CrossRefEdge] = []
        word_level: Dict[str, SenseSelection] = {}
        disagreements: List[str] = []
        chunk_consistency: Dict[str, float] = {}

        # accumulate confidence across chunks
        chunk_scores: List[float] = []

        for chunk in chunks:
            prov_list = self._word_provenance_in_chunk(chunk)
            edges = self._crossref_edges_for_chunk(chunk, prov_list)
            all_edges.extend(edges)

            cc = self._chunk_consistency_score(chunk, prov_list)
            chunk_scores.append(cc)
            chunk_consistency[chunk.id] = cc

            for prov in prov_list:
                sel = self._select_senses(prov)
                # keep best global choice evidence per word
                key = prov.normalized
                prev = word_level.get(key)
                if (prev is None) or (
                    (sel.global_choice and (not prev.global_choice or sel.global_choice[1] > prev.global_choice[1]))
                ):
                    word_level[key] = sel
                if sel.disagreement:
                    disagreements.append(f"Word '{prov.normalized}': {sel.notes[:1] or ['disagreement across dictionaries']}")

        overall = sum(chunk_scores) / max(1, len(chunk_scores)) if chunk_scores else 0.0

        # High-accuracy acceptance:
        # accept only if above threshold and not too many disagreements
        dis_rate = len(disagreements) / max(1, len(word_level))
        if self.high_accuracy:
            accepted = overall >= self.acceptance_threshold and dis_rate < 0.40
        else:
            accepted = overall >= (self.acceptance_threshold - 0.10)

        accepted_statement = (
            "ACCEPTED: Cross-dictionary chunked interpretation validated at high accuracy."
            if accepted
            else "REJECTED/REVIEW: Low cross-dictionary consistency; requires refinement or disambiguation."
        )

        return ValidationReport(
            overall_confidence=overall,
            word_level=word_level,
            crossref_edges=all_edges,
            chunk_consistency=chunk_consistency,
            disagreements=disagreements[:50],
            accepted_statement=accepted_statement,
        )


# -----------------------------
# Demo usage
# -----------------------------

def _demo_dictionaries() -> List[DictionaryAdapter]:
    """
    Toy sense DB illustrating dictionary differences.
    Replace with real dictionary adapters.
    """
    # Example senses: "bank" has multiple senses.
    bank_senses = [
        Sense(id="bank_fin", definition="a financial institution that accepts deposits and creates credit"),
        Sense(id="bank_riv", definition="the land alongside a river"),
    ]
    bank_senses_dictB = [
        Sense(id="bank_fin", definition="a financial organization holding money for customers"),
        Sense(id="bank_riv", definition="the slope or edge of a river"),
    ]
    river_senses = [Sense(id="river", definition="a large natural stream of water flowing to the sea")]
    money_senses = [Sense(id="money", definition="a medium of exchange used to buy and sell things")]
    institution_senses = [Sense(id="institution", definition="an organization founded for a particular purpose")]

    dictA = ToyDictionaryAdapter(
        name="DictA",
        version="1.0",
        senses_db={
            "bank": bank_senses,
            "river": river_senses,
            "money": money_senses,
            "institution": institution_senses,
        },
    )
    dictB = ToyDictionaryAdapter(
        name="DictB",
        version="2.0",
        senses_db={
            "bank": bank_senses_dictB,
            "river": river_senses,
            "money": money_senses,
            "institution": institution_senses,
        },
    )
    return [dictA, dictB]


if __name__ == "__main__":
    dictionaries = _demo_dictionaries()
    engine = MultiDictionaryReasoner(dictionaries, high_accuracy=True)

    sample = "The bank approved the loan using customer money, but the river bank was flooded during the storm."
    report = engine.validate_and_reason(sample)

    print("=== Validation Report ===")
    print("Overall confidence:", round(report.overall_confidence, 4))
    print("Accepted statement:", report.accepted_statement)
    print("\nChunk consistency:")
    for cid, s in report.chunk_consistency.items():
        print(f"  {cid}: {s:.3f}")

    print("\nDisagreements (sample):")
    for d in report.disagreements[:10]:
        print(" -", d)

    print("\nWord-level chosen senses (sample):")
    for w, sel in list(report.word_level.items())[:10]:
        gc = sel.global_choice
        print(f"  {w}: global={gc[0].id if gc else None}, evidence={gc[1] if gc else None:.3f}" if gc else f"  {w}: None")
