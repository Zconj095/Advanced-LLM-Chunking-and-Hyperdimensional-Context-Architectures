"""
crossref_memory.py

A Python module implementing "cross reference across documents using its memory".

Concept:
- Ingest multiple documents (plain text).
- Extract lightweight "anchors" (entities/claims/keywords) deterministically.
- Build a cross-reference index across the corpus.
- Provide a Memory object that stores learned anchors and link patterns.
- When a new document arrives, it reuses prior memory to resolve references,
  even if wording differs (via normalization + fuzzy matching).
- Output cross-references: for each doc, a list of matched anchors pointing
  to other documents/sections.

Designed for game design / knowledge-graph vibes:
- Anchors are nodes in a hyperlinked graph.
- Memory is the "latent" cross-doc associative layer.
- Cross-reference is the "transpilation" from local text to global anchors.

No external deps: uses standard library only.
"""

from __future__ import annotations

import re
import json
import math
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional, Iterable
from difflib import SequenceMatcher
from collections import defaultdict, Counter
from pathlib import Path


# ----------------------------
# Text / Anchor Extraction
# ----------------------------

_WORD_RE = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,}")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")


def normalize_token(t: str) -> str:
    t = t.strip().lower()
    t = re.sub(r"[_-]+", "-", t)
    return t


def tokenize(text: str) -> List[str]:
    return [normalize_token(w) for w in _WORD_RE.findall(text)]


def split_sentences(text: str) -> List[str]:
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return []
    # Keep it simple and deterministic
    parts = _SENT_RE.split(text)
    return [p.strip() for p in parts if p.strip()]


def extract_anchors(text: str, *, max_anchors: int = 12) -> List[Tuple[str, str]]:
    """
    Returns: list of (anchor, snippet)
    anchor is a normalized token (or short phrase derived heuristically).
    snippet is a short sentence fragment containing it.
    """
    sentences = split_sentences(text)
    all_tokens = tokenize(text)
    if not all_tokens:
        return []

    # Frequency-based keyword candidates
    counts = Counter(all_tokens)

    # Prefer "meaningful" tokens by length
    candidates = [(tok, c) for tok, c in counts.items() if 3 <= len(tok) <= 28]
    candidates.sort(key=lambda x: (-x[1], x[0]))

    anchors: List[Tuple[str, str]] = []
    seen = set()

    # Heuristic: anchor selection + snippet capture
    for tok, _c in candidates:
        if tok in seen:
            continue
        # Find a sentence containing the token
        snippet = ""
        for s in sentences:
            if tok in normalize_token(s):
                snippet = s
                break
        if not snippet:
            # fallback: small fragment
            snippet = tok
        anchors.append((tok, snippet[:140]))
        seen.add(tok)
        if len(anchors) >= max_anchors:
            break

    return anchors


# ----------------------------
# Cross-Reference Memory Model
# ----------------------------

@dataclass
class AnchorRef:
    doc_id: str
    anchor: str
    snippet: str
    # where in the document we "saw" it
    sentence_index: int


@dataclass
class MemoryState:
    """
    Memory stores:
    - anchor -> list of references across docs
    - anchor similarity statistics for fuzzy matching
    """
    refs_by_anchor: Dict[str, List[AnchorRef]]
    # Optional: alias mappings to improve recall
    alias_to_canonical: Dict[str, str]
    # How strongly to trust memory vs local evidence
    memory_weight: float = 0.75


class CrossRefMemory:
    def __init__(self, memory_weight: float = 0.75):
        self.state = MemoryState(
            refs_by_anchor={},
            alias_to_canonical={},
            memory_weight=memory_weight,
        )

    # -------- Persistence --------

    def to_json(self) -> str:
        # Convert dataclasses to serializable form
        def conv(ref: AnchorRef) -> dict:
            d = asdict(ref)
            return d

        serial = {
            "memory_weight": self.state.memory_weight,
            "alias_to_canonical": self.state.alias_to_canonical,
            "refs_by_anchor": {
                a: [conv(r) for r in refs]
                for a, refs in self.state.refs_by_anchor.items()
            },
        }
        return json.dumps(serial, ensure_ascii=False, indent=2)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(), encoding="utf-8")

    @classmethod
    def from_json(cls, s: str) -> "CrossRefMemory":
        obj = json.loads(s)
        inst = cls(memory_weight=obj.get("memory_weight", 0.75))
        inst.state.alias_to_canonical = obj.get("alias_to_canonical", {})
        refs_by_anchor = {}
        for anchor, refs in obj.get("refs_by_anchor", {}).items():
            refs_by_anchor[anchor] = [
                AnchorRef(**r) for r in refs
            ]
        inst.state.refs_by_anchor = refs_by_anchor
        return inst

    @classmethod
    def load(cls, path: str | Path) -> "CrossRefMemory":
        return cls.from_json(Path(path).read_text(encoding="utf-8"))

    # -------- Core Logic --------

    @staticmethod
    def _similarity(a: str, b: str) -> float:
        """
        Lightweight similarity: token-level fuzzy matching.
        """
        if a == b:
            return 1.0
        return SequenceMatcher(None, a, b).ratio()

    def _canonicalize(self, anchor: str) -> str:
        anchor = normalize_token(anchor)
        return self.state.alias_to_canonical.get(anchor, anchor)

    def learn_from_document(self, doc_id: str, text: str, *, max_anchors: int = 12) -> None:
        """
        Updates memory with anchors extracted from this document.
        """
        anchors = extract_anchors(text, max_anchors=max_anchors)
        sentences = split_sentences(text)

        for anchor, snippet in anchors:
            canonical = self._canonicalize(anchor)

            # Find sentence index
            sent_idx = 0
            for i, s in enumerate(sentences):
                if canonical in normalize_token(s):
                    sent_idx = i
                    break

            ref = AnchorRef(
                doc_id=doc_id,
                anchor=canonical,
                snippet=snippet,
                sentence_index=sent_idx,
            )
            self.state.refs_by_anchor.setdefault(canonical, [])
            # Deduplicate by (doc_id, anchor)
            existing = self.state.refs_by_anchor[canonical]
            if not any(r.doc_id == ref.doc_id and r.sentence_index == ref.sentence_index for r in existing):
                self.state.refs_by_anchor[canonical].append(ref)

    def suggest_crossrefs(
        self,
        doc_id: str,
        text: str,
        *,
        max_anchors: int = 12,
        min_score: float = 0.55,
        max_links_per_anchor: int = 3,
    ) -> Dict[str, List[dict]]:
        """
        For each extracted anchor in the new doc:
        - find memory matches (canonical exact + fuzzy)
        - return ranked cross-doc suggestions
        """
        local_anchors = extract_anchors(text, max_anchors=max_anchors)
        sentences = split_sentences(text)

        results: Dict[str, List[dict]] = defaultdict(list)

        # Build a set of anchors present in local doc to avoid self links.
        local_anchor_canonicals = set(self._canonicalize(a) for a, _snip in local_anchors)

        for raw_anchor, snippet in local_anchors:
            canonical = self._canonicalize(raw_anchor)

            # Score candidates:
            # 1) Exact canonical match anchor
            candidates: List[Tuple[float, str]] = []
            if canonical in self.state.refs_by_anchor:
                candidates.append((1.0, canonical))

            # 2) Fuzzy matches against memory anchors
            for mem_anchor in self.state.refs_by_anchor.keys():
                if mem_anchor == canonical:
                    continue
                score = self._similarity(canonical, mem_anchor)
                if score >= min_score:
                    candidates.append((score, mem_anchor))

            # rank and merge
            candidates.sort(key=lambda x: -x[0])

            seen_doc_ids = set()
            links: List[dict] = []

            for score, mem_anchor in candidates[:10]:
                for ref in self.state.refs_by_anchor.get(mem_anchor, []):
                    if ref.doc_id == doc_id:
                        continue
                    if ref.doc_id in seen_doc_ids:
                        continue
                    # Avoid suggesting links that are effectively already local
                    if ref.anchor in local_anchor_canonicals:
                        # still okay to crossref, but reduce novelty score
                        adjusted = score * 0.85
                    else:
                        adjusted = score

                    if adjusted < min_score:
                        continue

                    links.append({
                        "anchor_local": canonical,
                        "anchor_memory": mem_anchor,
                        "score": round(float(adjusted), 4),
                        "target_doc_id": ref.doc_id,
                        "target_snippet": ref.snippet,
                        "target_sentence_index": ref.sentence_index,
                    })
                    seen_doc_ids.add(ref.doc_id)
                    if len(links) >= max_links_per_anchor:
                        break
                if len(links) >= max_links_per_anchor:
                    break

            if links:
                results[canonical] = links

        return dict(results)

    def build_aliases_from_pairs(self, pairs: Iterable[Tuple[str, str]]) -> None:
        """
        Learn alias mappings (e.g., "llm" -> "large-language-model").
        Useful for consistent cross-referencing across docs with different wording.
        """
        for alias, canonical in pairs:
            a = normalize_token(alias)
            c = normalize_token(canonical)
            if a and c and a != c:
                self.state.alias_to_canonical[a] = c


# ----------------------------
# Example CLI-like usage
# ----------------------------

def _demo() -> None:
    docs = {
        "docA": "Quantum memory stores anchors across documents. It helps resolve references between schemes.",
        "docB": "Cross reference uses an index. A memory layer links keywords to earlier documents and claims.",
        "docC": "A scheme called crossref maps terms using stored memory and similarity matching.",
    }

    mem = CrossRefMemory(memory_weight=0.85)

    # Learn from initial corpus (docA, docB)
    mem.learn_from_document("docA", docs["docA"])
    mem.learn_from_document("docB", docs["docB"])

    # Now suggest crossrefs for docC
    suggestions = mem.suggest_crossrefs("docC", docs["docC"], min_score=0.45)
    print("=== Cross-Reference Suggestions for docC ===")
    print(json.dumps(suggestions, indent=2, ensure_ascii=False))

    # Persist state
    mem.save("memory_state.json")
    print("\nSaved memory_state.json")


if __name__ == "__main__":
    _demo()
