"""
llm_reasoning_domains.py

Conceptual Python module: "LLM Reasoning with Domain-Specific Dictionaries"
Designed for game/AI systems where an LLM must reason by:
1) Detecting a domain (or mixture of domains),
2) Using domain dictionaries (IT, Game Design, Hardware, Medical variants),
3) Translating concepts across domains via a shared "semantic graph",
4) Producing a structured reasoning trace (still conceptual; not a real LLM).

This file is intentionally self-contained and executable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import re
import math
import json
import hashlib
import random


# -----------------------------
# Utilities
# -----------------------------

def normalize_text(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[\u2019']", "'", s)
    s = re.sub(r"[^a-z0-9\s\-\_\.\/\:\+\#\(\)\[\]]+", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s


def stable_hash(s: str) -> int:
    return int(hashlib.sha256(s.encode("utf-8")).hexdigest()[:16], 16)


def tokenize(s: str) -> List[str]:
    s = normalize_text(s)
    # Simple tokenizer; replace with your tokenizer if needed.
    return [t for t in re.split(r"[\s\-\_\/\:\+\#\.\,\;\(\)\[\]]+", s) if t]


# -----------------------------
# Domain Model
# -----------------------------

@dataclass
class ConceptEntry:
    """A dictionary entry mapping a term/phrase to canonical meaning."""
    canonical: str
    aliases: List[str] = field(default_factory=list)
    gloss: str = ""
    # Optional: how this concept should be interpreted in reasoning.
    # e.g., "medical:diagnosis", "it:system", "game:mechanic"
    tags: List[str] = field(default_factory=list)


@dataclass
class DomainDictionary:
    """
    Domain-specific dictionary with a fast term index for matching.
    """
    name: str
    entries: List[ConceptEntry] = field(default_factory=list)

    # computed index: alias -> canonical
    index: Dict[str, str] = field(default_factory=dict)

    def __post_init__(self):
        idx: Dict[str, str] = {}
        for e in self.entries:
            # canonical also maps
            idx[normalize_text(e.canonical)] = e.canonical
            for a in e.aliases:
                idx[normalize_text(a)] = e.canonical
        self.index = idx

    def match_terms(self, text: str) -> Dict[str, str]:
        """
        Returns matched canonical concept names keyed by canonical concept,
        based on alias occurrences.
        """
        tokens = tokenize(text)
        matched: Dict[str, str] = {}  # canonical -> canonical
        # Term-level matching
        for t in tokens:
            t_norm = normalize_text(t)
            if t_norm in self.index:
                canonical = self.index[t_norm]
                matched[canonical] = canonical

        # Phrase-level heuristic matching (optional):
        lowered = normalize_text(text)
        for canonical in {v for v in self.index.values()}:
            # If canonical appears as substring, count it.
            if normalize_text(canonical) in lowered:
                matched[canonical] = canonical

        return matched


@dataclass
class DomainWeights:
    """
    Per-domain scaling weights; used when computing likelihood a query belongs to a domain.
    """
    weights: Dict[str, float] = field(default_factory=dict)

    def get(self, domain_name: str) -> float:
        return self.weights.get(domain_name, 1.0)


# -----------------------------
# Semantic Graph (Cross-Domain)
# -----------------------------

@dataclass
class SemanticEdge:
    """
    Links concepts across domains with a relation type.
    Example: "latency" (IT) <-> "input lag" (Game Design)
    """
    src: Tuple[str, str]  # (domain, concept canonical)
    dst: Tuple[str, str]
    relation: str
    strength: float  # 0..1


@dataclass
class SemanticGraph:
    """
    Hypergraph-ish structure: edges connect multiple domain concepts.
    We keep it simple but cross-domain by design.
    """
    edges: List[SemanticEdge] = field(default_factory=list)

    def neighbors(self, domain: str, concept: str) -> List[SemanticEdge]:
        out = []
        for e in self.edges:
            if e.src == (domain, concept):
                out.append(e)
        return out

    def bidirectional_strength(self, a: Tuple[str, str], b: Tuple[str, str]) -> float:
        s = 0.0
        for e in self.edges:
            if e.src == a and e.dst == b:
                s = max(s, e.strength)
            if e.src == b and e.dst == a:
                s = max(s, e.strength)
        return s


# -----------------------------
# Reasoning Engine (Conceptual)
# -----------------------------

@dataclass
class ReasoningTrace:
    """
    Structured reasoning output meant for game/AI debugging and training.
    """
    detected_domains: List[Tuple[str, float]]  # (domain, score)
    domain_matches: Dict[str, List[str]]  # domain -> matched canonical concepts
    cross_domain_inferences: List[Dict[str, Any]]  # list of "inference" records
    final_interpretation: str
    confidence: float


class DomainReasoner:
    """
    Conceptual engine that:
    - matches concepts per domain dictionaries,
    - detects relevant domains,
    - infers cross-domain links using a semantic graph,
    - composes a final interpretation string.
    """

    def __init__(
        self,
        dictionaries: List[DomainDictionary],
        graph: SemanticGraph,
        weights: Optional[DomainWeights] = None,
    ):
        self.dictionaries = {d.name: d for d in dictionaries}
        self.graph = graph
        self.weights = weights or DomainWeights()

    def detect_domains(self, text: str) -> List[Tuple[str, float]]:
        """
        Scores each domain by:
        - how many dictionary concepts match,
        - the domain-specific weight,
        - a mild length normalization.
        """
        text_len = max(1, len(tokenize(text)))
        scores: List[Tuple[str, float]] = []
        for domain_name, d in self.dictionaries.items():
            matches = d.match_terms(text)
            k = len(matches)
            # score: (matches / sqrt(len)) * weight, with smoothing
            score = self.weights.get(domain_name) * (k + 0.5) / math.sqrt(text_len)
            scores.append((domain_name, score))
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores

    def reason(self, text: str, top_k_domains: int = 3, max_inferences: int = 8) -> ReasoningTrace:
        detected = self.detect_domains(text)
        chosen = detected[:top_k_domains]
        chosen_domain_names = [d for d, _ in chosen]

        domain_matches: Dict[str, List[str]] = {}
        for dn in chosen_domain_names:
            matches = self.dictionaries[dn].match_terms(text)
            domain_matches[dn] = sorted(matches.keys())

        # Cross-domain inference:
        # For each matched concept in each chosen domain, walk edges to other domains.
        inferences: List[Dict[str, Any]] = []
        visited_pairs = set()

        for src_domain in chosen_domain_names:
            for src_concept in domain_matches.get(src_domain, []):
                key = (src_domain, src_concept)
                for e in self.graph.neighbors(src_domain, src_concept):
                    dst_domain, dst_concept = e.dst
                    if dst_domain not in self.dictionaries:
                        continue
                    # Only infer if the destination domain is among chosen
                    # or if its edge is strong enough to matter.
                    strength = e.strength
                    should_include = (
                        dst_domain in chosen_domain_names or strength >= 0.65
                    )
                    if not should_include:
                        continue

                    pair_key = (e.src, e.dst, e.relation)
                    if pair_key in visited_pairs:
                        continue
                    visited_pairs.add(pair_key)

                    inferences.append({
                        "from": {"domain": e.src[0], "concept": e.src[1]},
                        "to": {"domain": e.dst[0], "concept": e.dst[1]},
                        "relation": e.relation,
                        "edge_strength": strength,
                        "rationale": "Domain translation via semantic graph edge.",
                    })

        # Rank inferences by edge strength (desc), then keep top.
        inferences.sort(key=lambda d: d.get("edge_strength", 0.0), reverse=True)
        inferences = inferences[:max_inferences]

        # Compose final interpretation string:
        detected_str = ", ".join([f"{d}:{s:.2f}" for d, s in chosen])
        matches_summary = {
            dn: domain_matches.get(dn, [])
            for dn in chosen_domain_names
        }
        infer_summary = [
            f"{i['from']['domain']}::{i['from']['concept']} -> {i['to']['domain']}::{i['to']['concept']} ({i['relation']})"
            for i in inferences
        ]

        # Confidence: function of match density and inference density
        match_count = sum(len(v) for v in domain_matches.values())
        confidence = 1.0 - math.exp(-(0.25 * match_count + 0.15 * len(inferences)))
        confidence = max(0.05, min(0.98, confidence))

        final_interpretation = (
            f"[Detected Domains] {detected_str}\n"
            f"[Matches]\n" +
            "\n".join([f"- {dn}: {', '.join(ms) if ms else '(none)'}" for dn, ms in matches_summary.items()]) +
            ("\n[Cross-domain Inferences]\n" + "\n".join([f"- {x}" for x in infer_summary]))
            if infer_summary else "\n[Cross-domain Inferences] (none)\n"
        )

        return ReasoningTrace(
            detected_domains=detected,
            domain_matches=domain_matches,
            cross_domain_inferences=inferences,
            final_interpretation=final_interpretation,
            confidence=confidence
        )


# -----------------------------
# Example Dictionaries
# -----------------------------

def build_example_dictionaries() -> List[DomainDictionary]:
    # IT dictionary
    it = DomainDictionary(
        name="IT",
        entries=[
            ConceptEntry(
                canonical="latency",
                aliases=["latency", "ping", "response time", "lag"],
                gloss="Delay between request and response in a system.",
                tags=["it:network", "it:performance"]
            ),
            ConceptEntry(
                canonical="bandwidth",
                aliases=["bandwidth", "throughput", "data rate"],
                gloss="Rate at which data can be transferred.",
                tags=["it:network", "it:performance"]
            ),
            ConceptEntry(
                canonical="throughput",
                aliases=["throughput"],
                gloss="Units of work successfully processed per time.",
                tags=["it:performance"]
            ),
            ConceptEntry(
                canonical="throughput bottleneck",
                aliases=["bottleneck", "throttle", "saturation"],
                gloss="A component limiting performance.",
                tags=["it:performance"]
            ),
            ConceptEntry(
                canonical="input buffer",
                aliases=["buffer", "queue", "input buffer"],
                gloss="Queueing component that stores incoming items.",
                tags=["it:systems"]
            ),
        ]
    )

    # Game design dictionary
    gd = DomainDictionary(
        name="GameDesign",
        entries=[
            ConceptEntry(
                canonical="input lag",
                aliases=["input lag", "controls delay", "control delay"],
                gloss="Player control response delay perceived in gameplay.",
                tags=["game:feel", "game:latency"]
            ),
            ConceptEntry(
                canonical="game feel",
                aliases=["game feel", "responsiveness", "snappiness"],
                gloss="How responsive and satisfying gameplay actions feel.",
                tags=["game:feel"]
            ),
            ConceptEntry(
                canonical="mechanic tuning",
                aliases=["balancing", "tuning", "mechanic tuning"],
                gloss="Adjusting parameters to achieve intended behavior.",
                tags=["game:design"]
            ),
            ConceptEntry(
                canonical="network simulation",
                aliases=["net sim", "network simulation", "lag simulation"],
                gloss="Artificially adding latency/jitter to test behavior.",
                tags=["game:network"]
            ),
        ]
    )

    # Hardware dictionary
    hw = DomainDictionary(
        name="Hardware",
        entries=[
            ConceptEntry(
                canonical="GPU",
                aliases=["gpu", "graphics card"],
                gloss="Graphics processing unit.",
                tags=["hw:compute"]
            ),
            ConceptEntry(
                canonical="CPU",
                aliases=["cpu", "processor"],
                gloss="Central processing unit.",
                tags=["hw:compute"]
            ),
            ConceptEntry(
                canonical="frame time",
                aliases=["frame time", "frametime", "ms per frame", "frame duration"],
                gloss="Time required to render a frame.",
                tags=["hw:performance"]
            ),
            ConceptEntry(
                canonical="jitter",
                aliases=["jitter", "variation", "unstable latency"],
                gloss="Variability in latency over time.",
                tags=["hw:network"]
            ),
        ]
    )

    # Medical dictionary (generic clinical terms)
    med_general = DomainDictionary(
        name="MedicalGeneral",
        entries=[
            ConceptEntry(
                canonical="symptom",
                aliases=["symptom", "complaint", "manifestation"],
                gloss="A patient-reported or observed sign of a condition.",
                tags=["med:clinical"]
            ),
            ConceptEntry(
                canonical="differential diagnosis",
                aliases=["differential diagnosis", "ddx", "differential"],
                gloss="Systematic process of considering possible causes.",
                tags=["med:reasoning"]
            ),
            ConceptEntry(
                canonical="etiology",
                aliases=["etiology", "cause", "origin"],
                gloss="Underlying cause of a condition.",
                tags=["med:clinical"]
            ),
            ConceptEntry(
                canonical="severity",
                aliases=["severity", "grade", "moderate", "mild", "severe"],
                gloss="How intense or serious a condition is.",
                tags=["med:clinical"]
            ),
        ]
    )

    # Medical dictionary (cardio variant)
    med_cardio = DomainDictionary(
        name="MedicalCardio",
        entries=[
            ConceptEntry(
                canonical="tachycardia",
                aliases=["tachycardia", "fast heart rate", "rapid heartbeat"],
                gloss="Abnormally fast heart rate.",
                tags=["med:cardio"]
            ),
            ConceptEntry(
                canonical="bradycardia",
                aliases=["bradycardia", "slow heart rate"],
                gloss="Abnormally slow heart rate.",
                tags=["med:cardio"]
            ),
            ConceptEntry(
                canonical="arrhythmia",
                aliases=["arrhythmia", "irregular rhythm", "irregular heartbeat"],
                gloss="Any abnormal heart rhythm.",
                tags=["med:cardio"]
            ),
        ]
    )

    # Medical dictionary (neuro variant)
    med_neuro = DomainDictionary(
        name="MedicalNeuro",
        entries=[
            ConceptEntry(
                canonical="headache",
                aliases=["headache", "migraine", "cephalalgia"],
                gloss="Pain in the head region.",
                tags=["med:neuro"]
            ),
            ConceptEntry(
                canonical="neurologic deficit",
                aliases=["weakness", "numbness", "neurologic deficit"],
                gloss="Impairment of nervous system function.",
                tags=["med:neuro"]
            ),
        ]
    )

    return [it, gd, hw, med_general, med_cardio, med_neuro]


def build_example_graph() -> SemanticGraph:
    """
    Cross-domain "translation edges" used to connect meanings.
    """
    def e(src, dst, relation, strength):
        return SemanticEdge(src=src, dst=dst, relation=relation, strength=strength)

    edges = [
        # IT <-> Game feel
        e(("IT", "latency"), ("GameDesign", "input lag"), "perceptual mapping", 0.85),
        e(("IT", "latency"), ("GameDesign", "game feel"), "quality-of-experience linkage", 0.65),
        e(("Hardware", "jitter"), ("GameDesign", "game feel"), "stability -> responsiveness", 0.62),
        # IT <-> Hardware
        e(("IT", "latency"), ("Hardware", "frame time"), "timing budget relationship", 0.45),
        e(("Hardware", "frame time"), ("GameDesign", "game feel"), "render pacing impacts responsiveness", 0.55),
        # Hardware <-> IT
        e(("Hardware", "CPU"), ("IT", "input buffer"), "pipeline buffering conceptually similar", 0.33),
        # MedicalGeneral <-> Medical* (example of structured reasoning edges)
        e(("MedicalGeneral", "differential diagnosis"), ("MedicalCardio", "arrhythmia"),
          "consideration-set expansion", 0.5),
        e(("MedicalGeneral", "symptom"), ("MedicalNeuro", "headache"),
          "symptom specialization", 0.55),
    ]
    return SemanticGraph(edges=edges)


# -----------------------------
# Demo / CLI usage
# -----------------------------

if __name__ == "__main__":
    dictionaries = build_example_dictionaries()
    graph = build_example_graph()

    weights = DomainWeights(weights={
        # You can tune these per application.
        "IT": 1.2,
        "GameDesign": 1.1,
        "Hardware": 1.0,
        "MedicalGeneral": 0.9,
        "MedicalCardio": 0.7,
        "MedicalNeuro": 0.7,
    })

    reasoner = DomainReasoner(dictionaries=dictionaries, graph=graph, weights=weights)

    examples = [
        "The game has high latency and input feels delayed. Add net sim and check frame time jitter.",
        "I have a symptom of rapid heartbeat; should I consider differential diagnosis and etiology for arrhythmia?",
        "We need mechanic tuning for responsiveness: lower response time, address throughput bottleneck, and buffer input.",
    ]

    for i, text in enumerate(examples, 1):
        trace = reasoner.reason(text, top_k_domains=3)
        print("\n" + "=" * 80)
        print(f"Example {i}: {text}")
        print("-" * 80)
        print("Confidence:", f"{trace.confidence:.2f}")
        print(trace.final_interpretation)

        # Optional: show JSON trace for debugging pipelines
        print("\n[Trace JSON snippet]")
        print(json.dumps({
            "detected_domains": trace.detected_domains[:3],
            "domain_matches": trace.domain_matches,
            "cross_domain_inferences": trace.cross_domain_inferences[:3],
            "confidence": trace.confidence
        }, indent=2))
