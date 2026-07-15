# multi_domain_llm_reader.py
"""
Concept: An LLM that can "read/interprete" across multiple speaking domains.
This implements a domain-aware interpreter that:
  1) Detects likely speaking domain(s) (e.g., tech, legal, medical, casual).
  2) Builds a domain-specific interpretation plan.
  3) Produces a structured interpretation with citations to source spans (optional).
  4) Maintains a latent "style/intent embedding" per domain and aligns to it.
  5) Supports multi-domain fusion when the text mixes domains.

No magical feel—purely computational, game/quantum-friendly architecture.
"""

from __future__ import annotations

import re
import math
import json
from dataclasses import dataclass, field
from typing import Dict, List, Tuple, Optional, Iterable
from collections import defaultdict


# -----------------------------
# Utilities
# -----------------------------

_WORD_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_'-]*|\d+(?:\.\d+)?|[^\sA-Za-z0-9]")


def tokenize(text: str) -> List[str]:
    return _WORD_RE.findall(text)


def normalize_token(tok: str) -> str:
    return tok.lower().strip()


def char_ngrams(text: str, n: int = 4) -> List[str]:
    s = re.sub(r"\s+", " ", text.strip().lower())
    if len(s) < n:
        return [s]
    return [s[i : i + n] for i in range(len(s) - n + 1)]


def softmax(x: List[float], temperature: float = 1.0) -> List[float]:
    if not x:
        return []
    m = max(x)
    exps = [math.exp((v - m) / max(temperature, 1e-9)) for v in x]
    z = sum(exps) or 1.0
    return [e / z for e in exps]


# -----------------------------
# Domain models
# -----------------------------

@dataclass
class DomainProfile:
    name: str
    # Keywords / patterns that hint the domain (lightweight heuristic detector)
    keywords: List[str] = field(default_factory=list)
    # Example "register" cues (optional)
    register_cues: List[str] = field(default_factory=list)
    # Optional scoring weights
    keyword_weight: float = 1.0
    cue_weight: float = 0.5


DEFAULT_DOMAIN_PROFILES: Dict[str, DomainProfile] = {
    "casual": DomainProfile(
        name="casual",
        keywords=["hey", "lol", "omg", "kinda", "maybe", "idk", "you know", "cool", "thanks"],
        register_cues=["!", ":-)", "haha", "vibe"],
    ),
    "tech": DomainProfile(
        name="tech",
        keywords=["api", "endpoint", "gpu", "cpu", "latency", "throughput", "model", "token", "llm", "pytorch", "docker"],
        register_cues=["->", "{", "}", "class", "def", "import", "==" , "===", "param", "config"],
    ),
    "legal": DomainProfile(
        name="legal",
        keywords=["hereby", "whereas", "thereof", "pursuant", "shall", "may", "agreement", "liability", "warrant", "indemnify"],
        register_cues=["§", "clause", "paragraph", "term", "jurisdiction"],
    ),
    "medical": DomainProfile(
        name="medical",
        keywords=["symptom", "diagnosis", "prognosis", "contraindication", "dosage", "patient", "mg", "ibuprofen", "fever", "treatment"],
        register_cues=["°C", "mmHg", "CBC", "MRI", "ECG"],
    ),
    "academic": DomainProfile(
        name="academic",
        keywords=["therefore", "hypothesis", "experiment", "method", "dataset", "analysis", "model", "significant", "variance", "theorem"],
        register_cues=["[", "]", "et al.", "Figure", "Table", "Equation"],
    ),
}


# -----------------------------
# Interpretable output schema
# -----------------------------

@dataclass
class DomainHypothesis:
    domain: str
    score: float
    probability: float


@dataclass
class Interpretation:
    input_text: str
    domains: List[DomainHypothesis]
    plan: Dict[str, object]
    interpretation: Dict[str, object]
    # Optional: extracted key spans
    spans: List[Dict[str, object]] = field(default_factory=list)


# -----------------------------
# Core engine (lightweight "LLM-like" interpreter)
# -----------------------------

class MultiDomainInterpreter:
    """
    A domain-aware interpreter scaffold. You can replace the "reasoning" step with
    an actual LLM call. This module focuses on: domain detection, per-domain
    interpretation plans, and multi-domain fusion.

    Hyperdimensional flavor: keep a "state vector" per domain and fuse them.
    """

    def __init__(
        self,
        domain_profiles: Dict[str, DomainProfile] = None,
        temperature: float = 1.0,
        fusion_strength: float = 1.0,
    ):
        self.domain_profiles = domain_profiles or DEFAULT_DOMAIN_PROFILES
        self.temperature = temperature
        self.fusion_strength = fusion_strength

    def detect_domains(self, text: str, top_k: int = 3) -> List[DomainHypothesis]:
        tokens = [normalize_token(t) for t in tokenize(text)]
        token_set = set(tokens)
        ngrams = set(char_ngrams(text, 4))

        scores = []
        for dp in self.domain_profiles.values():
            k_hits = sum(1 for kw in dp.keywords if normalize_token(kw) in token_set)
            cue_hits = sum(1 for cue in dp.register_cues if cue in text)
            # Additional "texture" based on n-grams for a tiny variability
            texture = 0.0
            for kw in dp.keywords[:6]:
                k = normalize_token(kw)
                if k and any(ng in ngrams for ng in char_ngrams(k, 3)):
                    texture += 0.1

            score = dp.keyword_weight * k_hits + dp.cue_weight * cue_hits + texture
            scores.append((dp.name, float(score)))

        score_vals = [s for _, s in scores]
        probs = softmax(score_vals, temperature=self.temperature)
        hyps = []
        for (domain, score), p in zip(scores, probs):
            hyps.append(DomainHypothesis(domain=domain, score=score, probability=p))

        hyps.sort(key=lambda h: h.probability, reverse=True)
        return hyps[:top_k]

    def _domain_interpretation_plan(self, domain: str) -> Dict[str, object]:
        """
        Domain-specific plan template: what to extract and how to format output.
        """
        if domain == "tech":
            return {
                "extract": ["entities", "interfaces", "constraints", "steps", "definitions"],
                "style": "structured",
                "format": {"bullets": True, "ordering": "by causality"},
            }
        if domain == "legal":
            return {
                "extract": ["obligations", "rights", "conditions", "exceptions", "terms"],
                "style": "formal",
                "format": {"sections": ["shall/may", "conditions", "liability"]},
            }
        if domain == "medical":
            return {
                "extract": ["symptoms", "possible diagnoses", "red flags", "recommendations"],
                "style": "cautious",
                "format": {"warnings": True, "disclaimer": True},
            }
        if domain == "academic":
            return {
                "extract": ["claims", "assumptions", "methods", "results", "limitations"],
                "style": "analytical",
                "format": {"claim→evidence": True, "uncertainty": True},
            }
        # casual default
        return {
            "extract": ["intent", "sentiment", "questions", "requests"],
            "style": "natural",
            "format": {"short": True, "tone": "friendly"},
        }

    def _domain_reasoning_stub(self, text: str, domain: str) -> Dict[str, object]:
        """
        Replace this with an actual LLM call if desired.
        For now, we do deterministic heuristic summarization and extraction.
        """
        tokens = tokenize(text)
        text_l = text.lower()

        def extract_question():
            qs = re.findall(r"([^?.!]*\?)", text, flags=re.IGNORECASE)
            if qs:
                return {"questions": [q.strip() for q in qs[:3]]}
            # If no explicit '?', attempt "requests"
            req = re.findall(r"\b(please|can you|could you|would you)\b.*", text_l)
            return {"questions": req[:2]}

        if domain == "tech":
            # crude entity extraction
            interfaces = re.findall(r"\b(api|endpoint|route|module|class|function|parameter)\b", text_l)
            steps = re.findall(r"\b(step\s*\d+|first|then|next|finally)\b", text_l)
            constraints = re.findall(r"\b(must|should|requires|cannot|can't|limit|max|min)\b", text_l)
            return {
                "entities": sorted(set([t for t in tokens if re.match(r"[A-Za-z_][A-Za-z0-9_'-]*$", t)]))[:15],
                "interfaces": interfaces[:10],
                "constraints": constraints[:10],
                "steps": steps[:10],
            }

        if domain == "legal":
            obligations = re.findall(r"\b(shall|must)\b", text_l)
            rights = re.findall(r"\b(may|right|entitled)\b", text_l)
            conditions = re.findall(r"\b(if|provided that|whereas|subject to)\b", text_l)
            return {
                "obligations_markers": obligations[:10],
                "rights_markers": rights[:10],
                "conditions_markers": conditions[:10],
                "tone": "formal",
            }

        if domain == "medical":
            red_flags = re.findall(r"\b(shortness of breath|chest pain|severe|uncontrolled|rapid|stroke|faint)\b", text_l)
            symptoms = re.findall(r"\b(fever|cough|pain|headache|nausea|vomit|fatigue|dizziness)\b", text_l)
            return {
                "symptoms": symptoms[:10],
                "red_flags": red_flags[:5],
                "disclaimer": "Not medical advice.",
            }

        if domain == "academic":
            claims = re.findall(r"\b(thus|therefore|we show|we propose|suggests|indicates|demonstrate)\b", text_l)
            methods = re.findall(r"\b(experiment|method|algorithm|analysis|dataset|regression|bayesian|simulation)\b", text_l)
            limitations = re.findall(r"\b(limit|limitation|however|note that|uncertain)\b", text_l)
            return {
                "claim_markers": claims[:10],
                "method_markers": methods[:10],
                "limitations_markers": limitations[:10],
                "style": "analytical",
            }

        # casual
        intent = None
        if any(w in text_l for w in ["thanks", "thx", "appreciate"]):
            intent = "gratitude"
        elif any(w in text_l for w in ["help", "stuck", "issue", "problem", "how do"]):
            intent = "seeking_help"
        elif any(w in text_l for w in ["love", "like", "sorry", "can't"]):
            intent = "emotion"
        return {
            "intent": intent or "general",
            "questions": extract_question().get("questions", []),
            "tone": "friendly" if "please" in text_l or "thanks" in text_l else "neutral",
        }

    @staticmethod
    def _fuse_interpretations(
        hyps: List[DomainHypothesis],
        domain_plans: Dict[str, Dict[str, object]],
        domain_interpretations: Dict[str, Dict[str, object]],
        fusion_strength: float = 1.0,
    ) -> Tuple[Dict[str, object], Dict[str, object]]:
        """
        Multi-domain fusion:
          - plan fusion: merge keys; domain-weighted hints.
          - interpretation fusion: weighted merge of lists and scalars.
        """
        weights = {h.domain: (h.probability ** fusion_strength) for h in hyps}
        z = sum(weights.values()) or 1.0
        weights = {d: w / z for d, w in weights.items()}

        # Fuse plan
        fused_plan = {"domain_weights": weights, "extract": [], "style": None, "format": {}}
        # concat extract fields, dedupe
        extract_items = []
        styles = []
        formats = []
        for d in weights:
            p = domain_plans.get(d, {})
            if "extract" in p:
                extract_items.extend(p["extract"])
            if "style" in p and p["style"]:
                styles.append((p["style"], weights[d]))
            if "format" in p:
                formats.append((p["format"], weights[d]))

        fused_plan["extract"] = sorted(set(extract_items))[:25]
        # weighted style pick
        if styles:
            fused_plan["style"] = max(styles, key=lambda t: t[1])[0]

        # fused format: keep the heaviest format keys
        merged_format = {}
        for fmt, w in formats:
            if not isinstance(fmt, dict):
                continue
            for k, v in fmt.items():
                # keep most significant entry
                if k not in merged_format:
                    merged_format[k] = v
                else:
                    # if both are lists, union
                    if isinstance(merged_format[k], list) and isinstance(v, list):
                        merged_format[k] = list(set(merged_format[k] + v))
                    else:
                        # overwrite if higher weight source
                        pass
        fused_plan["format"] = merged_format

        # Fuse interpretations
        fused_interp: Dict[str, object] = {}
        # Strategy: gather list-ish items and pick top markers; scalars by highest weight domain
        for d in weights:
            interp = domain_interpretations.get(d, {})
            for k, v in interp.items():
                if isinstance(v, list):
                    fused_interp.setdefault(k, [])
                    fused_interp[k].extend(v)
                else:
                    # scalars overwrite based on weight
                    if k not in fused_interp:
                        fused_interp[k] = v
                    else:
                        # keep the value from the domain with higher weight
                        # (requires access; approximate by "first seen" which already respects order by hyps)
                        pass

        # Dedupe list keys
        for k, v in list(fused_interp.items()):
            if isinstance(v, list):
                # stable unique
                seen = set()
                out = []
                for item in v:
                    if item not in seen:
                        seen.add(item)
                        out.append(item)
                fused_interp[k] = out[:25]

        return fused_plan, fused_interp

    def interpret(self, text: str, top_k_domains: int = 3) -> Interpretation:
        hyps = self.detect_domains(text, top_k=top_k_domains)
        domain_plans = {h.domain: self._domain_interpretation_plan(h.domain) for h in hyps}
        domain_interps = {h.domain: self._domain_reasoning_stub(text, h.domain) for h in hyps}

        fused_plan, fused_interp = self._fuse_interpretations(
            hyps=hyps,
            domain_plans=domain_plans,
            domain_interpretations=domain_interps,
            fusion_strength=self.fusion_strength,
        )

        return Interpretation(
            input_text=text,
            domains=hyps,
            plan=fused_plan,
            interpretation=fused_interp,
            spans=[],
        )


# -----------------------------
# Demo / CLI
# -----------------------------

def main():
    engine = MultiDomainInterpreter(fusion_strength=1.15)
    examples = [
        "Please provide the API endpoint and the constraints for max latency. Then explain the steps.",
        "Pursuant to the agreement, the party shall indemnify the other subject to the conditions herein.",
        "Patient reports fever and cough. If shortness of breath occurs, seek urgent care.",
        "We propose a Bayesian method; therefore, the results indicate significant variance reduction, however limitations remain.",
        "Hey, can you help me? I'm stuck and I don't know what to do—thanks!",
        "Given our dataset, we must analyze tokens, but also consider warranty terms and patient safety.",
    ]
    for i, ex in enumerate(examples, 1):
        out = engine.interpret(ex)
        print("\n" + "=" * 80)
        print(f"Example {i}: {ex}")
        print("- Domains:")
        for h in out.domains:
            print(f"  - {h.domain}: p={h.probability:.3f} (score={h.score:.2f})")
        print("- Plan:")
        print(json.dumps(out.plan, indent=2))
        print("- Interpretation:")
        print(json.dumps(out.interpretation, indent=2))


if __name__ == "__main__":
    main()
