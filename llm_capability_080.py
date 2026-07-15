"""
Multi-dictionary transcompilation engine (original + multiple custom dicts).

Goal
- Load multiple "original" dictionaries (e.g., Webster, Harvard, Oxford, Yale, Merriam)
- Load multiple "custom" dictionaries
- Apply them in parallel (same query), while preserving provenance and priority
- Produce a merged, game-ready structured output

Design notes
- This is a *single Python file* you can run as a starting framework.
- Dictionary access is stubbed because each dictionary has different APIs/licensing.
  Replace `DictionarySource.lookup()` with your own adapter(s).
- Provenance is tracked per term and per dictionary.
- "Parallel" means we evaluate all sources and then fuse results with a policy.

Types
- DictionaryEntry: normalized definition + metadata
- LookupResult: collection of entries from one source
- MergePolicy: chooses/fuses entries across sources
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Iterable, Any
import json
import math
import re
import hashlib


# ----------------------------
# Utilities
# ----------------------------

def normalize_term(term: str) -> str:
    """Light normalization; keep it deterministic and simple."""
    term = term.strip().lower()
    term = re.sub(r"\s+", " ", term)
    return term


def stable_id(prefix: str, text: str) -> str:
    h = hashlib.sha256(f"{prefix}:{text}".encode("utf-8")).hexdigest()
    return h[:16]


# ----------------------------
# Core data structures
# ----------------------------

@dataclass(frozen=True)
class DictionaryEntry:
    term: str
    definition: str
    part_of_speech: Optional[str] = None
    source: str = ""
    confidence: float = 1.0
    tags: Tuple[str, ...] = ()
    # extra structured fields if you want
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LookupResult:
    source: str
    term: str
    entries: List[DictionaryEntry] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    duration_ms: Optional[float] = None


# ----------------------------
# Dictionary source adapter
# ----------------------------

class DictionarySource:
    """
    Adapter interface. Replace lookup() with real implementation:
    - local JSON/CSV
    - API call
    - scraped dataset (if legal)
    - database
    """
    def __init__(self, name: str, kind: str, data: Optional[Dict[str, Any]] = None):
        """
        kind: "original" or "custom"
        data: for custom dictionaries you can pass a local mapping
              e.g., data={"define": {"term": {"definition": "..."} } }
        """
        self.name = name
        self.kind = kind
        self.data = data or {}

    def lookup(self, term: str) -> LookupResult:
        term_n = normalize_term(term)

        res = LookupResult(source=self.name, term=term_n)
        try:
            # --- STUB LOGIC ---
            # CUSTOM example structure supported:
            # self.data = {"term_map": {"hello": [{"definition": "...", "pos": "intj"}]}}
            term_map = self.data.get("term_map", {})
            if term_n in term_map:
                raw_entries = term_map[term_n]
                for e in raw_entries:
                    entry = DictionaryEntry(
                        term=term_n,
                        definition=e.get("definition", ""),
                        part_of_speech=e.get("pos"),
                        source=self.name,
                        confidence=float(e.get("confidence", 1.0)),
                        tags=tuple(e.get("tags", [])),
                        meta={k: v for k, v in e.items() if k not in {"definition", "pos", "confidence", "tags"}}
                    )
                    res.entries.append(entry)

            # ORIGINAL dictionary stub:
            # In practice you should implement API calls or datasets.
            # Here we simulate that an "original" dictionary may have a fallback.
            if self.kind == "original" and not res.entries:
                # placeholder fallback to show parallel + merge behavior
                # Replace with real data.
                fallback = self.data.get("fallback_definitions", {}).get(term_n)
                if fallback:
                    res.entries.append(DictionaryEntry(
                        term=term_n,
                        definition=fallback,
                        part_of_speech=self.data.get("fallback_pos", None),
                        source=self.name,
                        confidence=float(self.data.get("fallback_confidence", 0.7)),
                        tags=tuple(self.data.get("fallback_tags", [])),
                        meta={}
                    ))

        except Exception as ex:
            res.errors.append(f"{self.name}: {ex}")

        return res


# ----------------------------
# Merge policies
# ----------------------------

@dataclass
class MergePolicy:
    # Strategy knobs
    prefer_original: bool = True
    # For tie-breaking: original > custom or vice versa
    original_weight: float = 1.0
    custom_weight: float = 1.15
    # Cap number of definitions after merge
    max_definitions: int = 5
    # If True, deduplicate by definition text similarity (simple exact match)
    dedupe_exact: bool = True

    def merge(self, term: str, results: List[LookupResult]) -> Dict[str, Any]:
        # Collect all entries, reweight confidence by kind
        all_entries: List[DictionaryEntry] = []
        provenance: Dict[str, List[str]] = {}

        for r in results:
            kind = "custom" if getattr(self, "is_custom", None) else None  # placeholder; handled below
            # Determine kind by source naming convention only if you want; otherwise pass kind explicitly.
            # We'll infer from results' source wrapper via external mapping in the engine.
            # The engine will annotate in `entry.meta["kind"]`.
            for e in r.entries:
                kind = e.meta.get("kind", "unknown")
                w = self.original_weight if kind == "original" else self.custom_weight
                # Make confidence fusion stable and monotonic
                fused_conf = 1.0 - math.exp(-w * max(0.0, e.confidence))
                e2 = DictionaryEntry(
                    term=e.term,
                    definition=e.definition,
                    part_of_speech=e.part_of_speech,
                    source=e.source,
                    confidence=fused_conf,
                    tags=e.tags,
                    meta=e.meta
                )
                all_entries.append(e2)
                provenance.setdefault(e.definition, []).append(e.source)

        # Optional dedupe
        if self.dedupe_exact:
            seen = set()
            deduped = []
            for e in all_entries:
                key = e.definition.strip()
                if key in seen:
                    continue
                seen.add(key)
                deduped.append(e)
            all_entries = deduped

        # Sort by confidence desc, then by source name for determinism
        all_entries.sort(key=lambda x: (-x.confidence, x.source))

        merged_definitions = [
            {
                "definition": e.definition,
                "part_of_speech": e.part_of_speech,
                "confidence": round(e.confidence, 4),
                "sources": sorted(list(provenance.get(e.definition, [e.source]))),
                "tags": list(e.tags),
                "meta": {k: v for k, v in e.meta.items() if k != "kind"},
            }
            for e in all_entries[: self.max_definitions]
        ]

        return {
            "term": term,
            "count_sources": len(results),
            "definitions": merged_definitions,
            "policy": {
                "prefer_original": self.prefer_original,
                "original_weight": self.original_weight,
                "custom_weight": self.custom_weight,
                "max_definitions": self.max_definitions,
                "dedupe_exact": self.dedupe_exact,
            },
        }


# ----------------------------
# Engine: run original + custom simultaneously
# ----------------------------

class MultiDictionaryEngine:
    def __init__(
        self,
        original_sources: List[DictionarySource],
        custom_sources: List[DictionarySource],
        merge_policy: Optional[MergePolicy] = None,
    ):
        self.original_sources = original_sources
        self.custom_sources = custom_sources
        self.merge_policy = merge_policy or MergePolicy()

        # Annotate entries with kind in lookup results
        self._sources_with_kind: List[Tuple[DictionarySource, str]] = (
            [(s, "original") for s in original_sources] + [(s, "custom") for s in custom_sources]
        )

    def lookup(self, term: str) -> Dict[str, Any]:
        term_n = normalize_term(term)

        # "Parallel" evaluation (sequential execution here; structure is parallel-ready)
        per_source: List[LookupResult] = []
        for src, kind in self._sources_with_kind:
            r = src.lookup(term_n)

            # annotate kind on entries for the merge step
            for e in r.entries:
                e.meta["kind"] = kind

            per_source.append(r)

        merged = self.merge_policy.merge(term_n, per_source)

        merged["source_breakdown"] = [
            {
                "source": r.source,
                "kind": ("custom" if r.source in {s.name for s in self.custom_sources} else "original"),
                "entry_count": len(r.entries),
                "errors": r.errors,
                "entries": [
                    {
                        "definition": e.definition,
                        "part_of_speech": e.part_of_speech,
                        "confidence": round(e.confidence, 4),
                        "tags": list(e.tags),
                    }
                    for e in r.entries
                ],
            }
            for r in per_source
        ]
        return merged

    def batch_lookup(self, terms: Iterable[str]) -> List[Dict[str, Any]]:
        return [self.lookup(t) for t in terms]


# ----------------------------
# Example usage
# ----------------------------

def build_example_sources() -> Tuple[List[DictionarySource], List[DictionarySource]]:
    # Original dictionaries (stub fallback)
    webster = DictionarySource(
        name="Webster",
        kind="original",
        data={
            "fallback_definitions": {
                "quantum": "A phenomenon in which energy and matter behave in discrete units."
            },
            "fallback_pos": "noun",
            "fallback_confidence": 0.78,
            "fallback_tags": ["physics"]
        }
    )
    oxford = DictionarySource(
        name="Oxford",
        kind="original",
        data={
            "fallback_definitions": {
                "quantum": "A discrete quantity of energy proportional to frequency."
            },
            "fallback_pos": "noun",
            "fallback_confidence": 0.82,
            "fallback_tags": ["physics", "formal"]
        }
    )
    yale = DictionarySource(
        name="Yale",
        kind="original",
        data={
            "fallback_definitions": {
                "quantum": "A minimal packet of some physical property in quantum theory."
            },
            "fallback_pos": "noun",
            "fallback_confidence": 0.74,
            "fallback_tags": ["theory"]
        }
    )

    # Custom dictionaries (real local structured data)
    # Example custom dict structure:
    # {"term_map": {"quantum": [{"definition": "...", "pos": "noun", "confidence": 0.95, "tags": ["game"], "meta...": ...}]}}
    custom_a = DictionarySource(
        name="CustomAtlas",
        kind="custom",
        data={
            "term_map": {
                "quantum": [
                    {
                        "definition": "In game design: a unit of narrative possibility whose collapse selects one rule-set outcome.",
                        "pos": "noun",
                        "confidence": 0.93,
                        "tags": ["game-design", "quantum-cognition"],
                        "meta": {"hyperdimensional": True}
                    }
                ]
            }
        }
    )

    custom_b = DictionarySource(
        name="CustomNeonLexicon",
        kind="custom",
        data={
            "term_map": {
                "quantum": [
                    {
                        "definition": "A discrete token of probability that can be entangled with mechanics across systems.",
                        "pos": "noun",
                        "confidence": 0.89,
                        "tags": ["systems", "mechanics"],
                    }
                ]
            }
        }
    )

    originals = [webster, oxford, yale]
    customs = [custom_a, custom_b]
    return originals, customs


if __name__ == "__main__":
    originals, customs = build_example_sources()

    engine = MultiDictionaryEngine(
        original_sources=originals,
        custom_sources=customs,
        merge_policy=MergePolicy(
            prefer_original=True,
            original_weight=1.0,
            custom_weight=1.15,
            max_definitions=5,
            dedupe_exact=True
        ),
    )

    query = "quantum"
    out = engine.lookup(query)
    print(json.dumps(out, indent=2, ensure_ascii=False))
