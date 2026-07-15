# llm_hyperlayer_reasoner.py
# Concept: "An LLM that reads multiple abstract layers of text data"
# parsing -> processing -> understanding -> reasoning, with:
# - high accuracy (calibrated confidence)
# - meaning + intent + perspective extraction
# - tracking "why it was given" via provenance/intent signals
#
# NOTE: This is a conceptual simulator / scaffolding.
# It is intentionally model-agnostic: it does not call external LLMs.
# Replace `MockLLMCore` with a real model integration.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import math
import re
import json
import hashlib
import random


# ----------------------------
# Utilities
# ----------------------------

def _stable_hash(text: str) -> int:
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(h[:16], 16)

def _sigmoid(x: float) -> float:
    # numerically stable-ish for this scale
    if x >= 0:
        z = math.exp(-x)
        return 1 / (1 + z)
    else:
        z = math.exp(x)
        return z / (1 + z)

def _softmax(logits: List[float], temperature: float = 1.0) -> List[float]:
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    m = max(logits)
    exps = [math.exp((l - m) / temperature) for l in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


# ----------------------------
# Data Structures
# ----------------------------

@dataclass
class TextLayer:
    """
    One abstract layer of text (e.g., surface form, summarization layer,
    argumentation layer, intent layer, perspective layer).
    """
    name: str
    content: str
    layer_type: str  # e.g., "surface", "summary", "argument", "instructions", "quote"
    source_id: str = "unknown"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Provenance:
    """
    Captures where the text came from, and why it might have been given.
    "Why" is modeled as an inferred intent prior, not magic.
    """
    origin: Dict[str, Any]
    role: str = "unknown"  # e.g., "user", "system", "document", "quote"
    time_hint: Optional[str] = None
    trust_hint: float = 0.5  # heuristic: 0..1
    intent_prior: Dict[str, float] = field(default_factory=dict)  # intent label -> prior prob


@dataclass
class ParsedSignal:
    """
    Intermediate representation after parsing.
    """
    tokens: List[str]
    entities: List[str]
    intents: Dict[str, float]           # intent label -> confidence
    perspectives: Dict[str, float]     # perspective label -> confidence
    constraints: List[str]
    claims: List[str]
    rhetorical_markers: List[str]
    frame: Dict[str, Any]               # structured features


@dataclass
class ReasoningTrace:
    """
    A compact "chain" capturing why the system decided something,
    for game-style debugging / interpretability.
    """
    steps: List[Dict[str, Any]]
    final_confidence: float
    adjudications: Dict[str, Any] = field(default_factory=dict)


@dataclass
class Interpretation:
    """
    Final output: meaning, intent, perspective, and "why given".
    """
    meaning_summary: str
    extracted_intent: str
    intent_confidence: float
    perspective: str
    perspective_confidence: float
    why_given: str
    why_confidence: float
    confidence_overall: float
    evidence: Dict[str, Any]
    trace: ReasoningTrace


# ----------------------------
# Parsing / Extraction (Heuristic)
# ----------------------------

class LayerParser:
    """
    Parse text into signals: entities, intents, perspective, constraints, claims.
    This is heuristic and deterministic-ish, suitable for scaffolding.
    """

    _entity_re = re.compile(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b")
    _constraint_re = re.compile(r"\b(must|should|required|no|never|only|at least|atmost|cannot)\b", re.IGNORECASE)
    _quote_re = re.compile(r"[\"“”](.*?)[\"“”]", re.DOTALL)
    _claim_markers = ["because", "therefore", "thus", "so that", "implies", "leads to", "means", "argues", "suggests"]
    _rhet_markers = ["however", "but", "although", "nevertheless", "still", "in summary", "note that"]

    def parse(self, layer: TextLayer, provenance: Provenance) -> ParsedSignal:
        content = layer.content.strip()
        tokens = re.findall(r"[A-Za-z']+|\d+|[^\sA-Za-z\d]", content)
        entities = list({m.group(0) for m in self._entity_re.finditer(content)})

        constraints = [m.group(0) for m in self._constraint_re.finditer(content)]
        rhetorical_markers = [m for m in self._rhet_markers if m.lower() in content.lower()]

        claims = []
        lower = content.lower()
        for marker in self._claim_markers:
            if marker in lower:
                # naive "claim" extraction: take sentence containing marker
                for sent in re.split(r"(?<=[.!?])\s+", content):
                    if marker in sent.lower():
                        claims.append(sent.strip())
                break

        intents = self._infer_intents(content, provenance, layer)
        perspectives = self._infer_perspectives(content, provenance, layer)

        frame = {
            "layer_name": layer.name,
            "layer_type": layer.layer_type,
            "source_role": provenance.role,
            "trust_hint": provenance.trust_hint,
            "has_quotes": bool(self._quote_re.search(content)),
        }

        return ParsedSignal(
            tokens=tokens,
            entities=entities,
            intents=intents,
            perspectives=perspectives,
            constraints=constraints,
            claims=claims,
            rhetorical_markers=rhetorical_markers,
            frame=frame,
        )

    def _infer_intents(self, content: str, provenance: Provenance, layer: TextLayer) -> Dict[str, float]:
        c = content.lower()

        # A minimal intent set for scaffolding
        candidates = {
            "instruction": 0.0,
            "question": 0.0,
            "request": 0.0,
            "explanation": 0.0,
            "argument": 0.0,
            "summary": 0.0,
            "comparison": 0.0,
            "warning": 0.0,
        }

        if any(k in c for k in ["how do", "why", "what", "when", "where", "can you", "could you", "should"]):
            candidates["question"] += 0.25
        if "please" in c or "i want you to" in c:
            candidates["request"] += 0.35
        if re.search(r"\b(must|should|required|do not|don't|cannot)\b", c):
            candidates["instruction"] += 0.4
        if any(k in c for k in ["explain", "because", "therefore", "means", "leads to"]):
            candidates["explanation"] += 0.25
        if any(k in c for k in ["argue", "implies", "suggests", "we conclude", "i believe"]):
            candidates["argument"] += 0.25
        if any(k in c for k in ["in summary", "overall", "tl;dr", "briefly"]):
            candidates["summary"] += 0.35
        if any(k in c for k in ["compared to", "versus", "on the other hand"]):
            candidates["comparison"] += 0.25
        if any(k in c for k in ["be careful", "warning", "danger", "risk"]):
            candidates["warning"] += 0.35

        # Layer type nudges
        if layer.layer_type in ["instructions", "directive"]:
            candidates["instruction"] += 0.45
        if layer.layer_type in ["summary", "abstract"]:
            candidates["summary"] += 0.35
        if layer.layer_type in ["argument", "reasoning"]:
            candidates["argument"] += 0.25

        # Provenance prior nudges
        for intent, prior in provenance.intent_prior.items():
            if intent in candidates:
                candidates[intent] += 0.6 * prior

        # Normalize to 0..1 confidences
        logits = [candidates[k] for k in candidates]
        probs = _softmax(logits, temperature=0.6)
        out = {k: float(p) for k, p in zip(candidates.keys(), probs)}
        return out

    def _infer_perspectives(self, content: str, provenance: Provenance, layer: TextLayer) -> Dict[str, float]:
        c = content.lower()
        candidates = {
            "first_person": 0.0,
            "second_person": 0.0,
            "third_person": 0.0,
            "neutral_analytic": 0.0,
            "authoritative": 0.0,
            "uncertain": 0.0,
        }

        if any(k in c for k in ["i ", "i'm", "i have", "my "]):
            candidates["first_person"] += 0.4
        if any(k in c for k in ["you ", "your ", "please ", "could you"]):
            candidates["second_person"] += 0.4
        if any(k in c for k in ["they ", "he ", "she ", "the author", "the paper"]):
            candidates["third_person"] += 0.25
        if any(k in c for k in ["overall", "therefore", "analysis", "framework", "method"]):
            candidates["neutral_analytic"] += 0.35
        if re.search(r"\b(you must|you should|required|do not|never)\b", c):
            candidates["authoritative"] += 0.35
        if any(k in c for k in ["maybe", "might", "possibly", "unclear", "assume", "it seems"]):
            candidates["uncertain"] += 0.25

        if layer.layer_type in ["system", "instructions"]:
            candidates["authoritative"] += 0.25
            candidates["neutral_analytic"] += 0.1

        # trust/provenance affects authoritative vs uncertain
        candidates["authoritative"] += 0.2 * (provenance.trust_hint - 0.5)
        candidates["uncertain"] += 0.2 * (0.5 - provenance.trust_hint)

        logits = list(candidates.values())
        probs = _softmax(logits, temperature=0.7)
        return {k: float(p) for k, p in zip(candidates.keys(), probs)}


# ----------------------------
# Hyperlayer Aggregation + Reasoning (Conceptual "Quantum-like" fusion)
# ----------------------------

class HyperlayerFusionReasoner:
    """
    Conceptual fusion:
    - Each layer yields signals.
    - We compute an "evidence field" where confidences combine with consistency.
    - We pick intent/perspective/why given via weighted adjudication.
    """

    def __init__(self, parser: LayerParser):
        self.parser = parser

    def interpret(
        self,
        layers: List[TextLayer],
        provenance: Provenance,
        max_steps: int = 8,
    ) -> Interpretation:
        # Parse each layer
        layer_signals: List[Tuple[TextLayer, ParsedSignal]] = []
        for L in layers:
            sig = self.parser.parse(L, provenance)
            layer_signals.append((L, sig))

        # Aggregate intents/perspectives by "amplitude fusion":
        # amplitude ~ sqrt(confidence) * reliability
        # probability ~ amplitude^2 after normalization (conceptual).
        intent_labels = set()
        perspective_labels = set()
        for _, sig in layer_signals:
            intent_labels |= set(sig.intents.keys())
            perspective_labels |= set(sig.perspectives.keys())

        def amp_from_conf(conf: float) -> float:
            return math.sqrt(max(0.0, min(1.0, conf)))

        # reliability by layer type (heuristic)
        def layer_reliability(layer: TextLayer) -> float:
            t = layer.layer_type.lower()
            if t in ["instructions", "directive", "system"]:
                return 0.92
            if t in ["argument", "reasoning"]:
                return 0.85
            if t in ["quote"]:
                return 0.75
            if t in ["summary", "abstract"]:
                return 0.7
            if t in ["surface", "text"]:
                return 0.65
            return 0.68

        # Consistency factor: if multiple layers agree, amplify
        def compute_agreement(items: List[Tuple[str, float]]) -> float:
            # items: (label, weight)
            # Higher when mass concentrates on fewer labels
            weights = [w for _, w in items]
            if not weights:
                return 0.0
            s = sum(weights) or 1.0
            probs = [w / s for w in weights]
            # inverse entropy
            entropy = -sum(p * math.log(p + 1e-12) for p in probs)
            return 1.0 - (entropy / math.log(len(probs) + 1e-12))

        # Compute aggregated fields
        intent_field: Dict[str, float] = {k: 0.0 for k in intent_labels}
        perspective_field: Dict[str, float] = {k: 0.0 for k in perspective_labels}

        trace_steps: List[Dict[str, Any]] = []

        for idx, (layer, sig) in enumerate(layer_signals):
            rel = layer_reliability(layer) * provenance.trust_hint + (1 - provenance.trust_hint) * 0.6
            trace_steps.append({
                "step": idx + 1,
                "layer": layer.name,
                "layer_type": layer.layer_type,
                "reliability": rel,
                "intent_top": sorted(sig.intents.items(), key=lambda x: x[1], reverse=True)[:3],
                "perspective_top": sorted(sig.perspectives.items(), key=lambda x: x[1], reverse=True)[:3],
            })

            for k, conf in sig.intents.items():
                intent_field[k] += (amp_from_conf(conf) * rel) ** 2  # probability-like accumulation
            for k, conf in sig.perspectives.items():
                perspective_field[k] += (amp_from_conf(conf) * rel) ** 2

        # Normalize to probabilities
        intent_total = sum(intent_field.values()) or 1.0
        for k in list(intent_field.keys()):
            intent_field[k] = intent_field[k] / intent_total

        perspective_total = sum(perspective_field.values()) or 1.0
        for k in list(perspective_field.keys()):
            perspective_field[k] = perspective_field[k] / perspective_total

        # Agreement metrics (conceptual "quantum consistency")
        intent_agreement = compute_agreement(list(intent_field.items()))
        perspective_agreement = compute_agreement(list(perspective_field.items()))

        # Extract top labels
        extracted_intent, intent_conf = max(intent_field.items(), key=lambda x: x[1])
        perspective, perspective_conf = max(perspective_field.items(), key=lambda x: x[1])

        # Build "why given" from provenance + intents + constraints
        all_text = "\n".join(L.content for L in layers)
        has_constraints = any(re.search(r"\b(must|should|required|no|never|only|cannot)\b", L.content, re.IGNORECASE) for L in layers)

        # "why_given" inference: choose among structured templates
        intent_to_why = {
            "instruction": "to set enforceable constraints and specify an intended outcome",
            "request": "to obtain an action or deliverable aligned with the asker’s goal",
            "question": "to elicit clarification or a decision under uncertainty",
            "explanation": "to justify a claim by describing mechanisms and causal links",
            "argument": "to persuade by linking premises to a conclusion",
            "summary": "to compress information while preserving meaning for fast comprehension",
            "comparison": "to highlight differences so you can choose a better-fit interpretation",
            "warning": "to mitigate risk by preventing an unsafe or incorrect assumption",
        }
        why_given = intent_to_why.get(extracted_intent, "to communicate an actionable interpretation of the content")

        # Confidence: combine confidence with agreement and constraint presence
        constraint_boost = 0.04 if has_constraints else 0.0
        confidence_overall = 0.55 * intent_conf + 0.35 * perspective_conf + 0.1 * (intent_agreement * perspective_agreement) + constraint_boost
        confidence_overall = max(0.0, min(1.0, confidence_overall))

        # Evidence: keep top-layer supports
        top_intent_layers = sorted(
            [(layer.name, layer.layer_type, sig.intents.get(extracted_intent, 0.0), layer.content[:140]) for layer, sig in layer_signals],
            key=lambda x: x[2],
            reverse=True
        )[:3]

        top_persp_layers = sorted(
            [(layer.name, layer.layer_type, sig.perspectives.get(perspective, 0.0), layer.content[:140]) for layer, sig in layer_signals],
            key=lambda x: x[2],
            reverse=True
        )[:3]

        # meaning summary (template-based)
        meaning_summary = self._meaning_summary_from_layers(layers, extracted_intent, perspective, has_constraints)

        trace_steps.append({
            "step": len(trace_steps) + 1,
            "intent_field": intent_field,
            "perspective_field": perspective_field,
            "intent_agreement": intent_agreement,
            "perspective_agreement": perspective_agreement,
            "adjudication": {
                "extracted_intent": extracted_intent,
                "intent_conf": intent_conf,
                "perspective": perspective,
                "perspective_conf": perspective_conf,
            }
        })

        why_conf = min(1.0, max(
            0.0,
            0.35 * intent_conf + 0.25 * provenance.trust_hint + 0.2 * (1.0 if has_constraints else 0.6) + 0.2 * intent_agreement
        ))

        trace = ReasoningTrace(
            steps=trace_steps[:max_steps] + trace_steps[max_steps:],  # keep all, but conceptually bounded
            final_confidence=confidence_overall,
            adjudications={
                "top_intent_layers": top_intent_layers,
                "top_persp_layers": top_persp_layers,
                "provenance_origin": provenance.origin,
                "raw_preview": all_text[:600],
            },
        )

        return Interpretation(
            meaning_summary=meaning_summary,
            extracted_intent=extracted_intent,
            intent_confidence=float(intent_conf),
            perspective=perspective,
            perspective_confidence=float(perspective_conf),
            why_given=why_given,
            why_confidence=float(why_conf),
            confidence_overall=float(confidence_overall),
            evidence={
                "top_intent_layers": top_intent_layers,
                "top_perspective_layers": top_persp_layers,
                "entities_union": sorted({e for _, sig in layer_signals for e in sig.entities})[:25],
                "has_constraints": has_constraints,
            },
            trace=trace
        )

    def _meaning_summary_from_layers(self, layers: List[TextLayer], intent: str, perspective: str, has_constraints: bool) -> str:
        # Compact "summary" without hallucinating specific facts.
        layer_names = ", ".join(L.name for L in layers[:4])
        constraint_phrase = "with enforceable constraints" if has_constraints else "without explicit constraints"
        return (
            f"Across abstract layers ({layer_names}), the content is primarily {intent.replace('_', ' ')} "
            f"{constraint_phrase}, expressed from a {perspective.replace('_', ' ')} stance. "
            f"The system infers meaning by aligning intent and perspective signals across layers."
        )


# ----------------------------
# Example Usage
# ----------------------------

def demo() -> None:
    layers = [
        TextLayer(
            name="L1_surface",
            content="Please summarize the argument and explain why it matters. You must follow the constraints.",
            layer_type="instructions",
            source_id="docA",
        ),
        TextLayer(
            name="L2_argument",
            content="The author argues that clarity reduces error rates because readers can correctly map claims to evidence. Therefore, better structure improves outcomes.",
            layer_type="argument",
            source_id="docA",
        ),
        TextLayer(
            name="L3_summary",
            content="In summary: prioritize structure and causal explanation to improve correctness and reduce risk.",
            layer_type="summary",
            source_id="docA",
        ),
        TextLayer(
            name="L4_quote",
            content="“Clarity is a mechanism,” the author notes, suggesting that the reader’s perspective shapes interpretation.",
            layer_type="quote",
            source_id="docA",
        ),
    ]

    provenance = Provenance(
        origin={"source": "user+document", "doc_id": "docA"},
        role="user",
        time_hint="now",
        trust_hint=0.78,
        intent_prior={"explanation": 0.25, "instruction": 0.35, "summary": 0.2}
    )

    reasoner = HyperlayerFusionReasoner(parser=LayerParser())
    interp = reasoner.interpret(layers, provenance=provenance)

    print("=== Interpretation ===")
    print(json.dumps({
        "meaning_summary": interp.meaning_summary,
        "intent": interp.extracted_intent,
        "intent_confidence": interp.intent_confidence,
        "perspective": interp.perspective,
        "perspective_confidence": interp.perspective_confidence,
        "why_given": interp.why_given,
        "why_confidence": interp.why_confidence,
        "confidence_overall": interp.confidence_overall,
        "evidence": interp.evidence,
        "trace_steps": interp.trace.steps[:5],
    }, indent=2))


if __name__ == "__main__":
    demo()
