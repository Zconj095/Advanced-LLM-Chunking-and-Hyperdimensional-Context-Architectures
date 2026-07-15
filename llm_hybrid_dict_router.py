# llm_hybrid_dict_router.py
# Purpose: A context-safe “hybrid dictionary” LLM wrapper that simultaneously
#          (1) uses custom dictionary terms (domain/fiction/game vocab)
#          (2) uses modern dictionary terms (general English)
#          (3) avoids context breakage via gating, token-level constraints, and
#          (4) does robust phrase tracking + re-ranking.
#
# Notes:
# - This file is self-contained (no external model required).
# - The “LLM” here is a pluggable stub so you can wire in your real model later.
# - The routing/gating logic is implemented for context safety.

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Iterable, Optional
from collections import defaultdict


# -----------------------------
# Custom dictionary structures
# -----------------------------

@dataclass(frozen=True)
class VocabEntry:
    """A custom term definition + behavioral hints for consistent usage."""
    term: str
    canonical: str
    # Optional: terms that this term should not co-occur with (soft constraint)
    banned_cooccurs: Tuple[str, ...] = ()
    # Optional: preferred templates/snippets when this term appears
    prefer_patterns: Tuple[str, ...] = ()
    # Optional: a “sense tag” used to keep context aligned (game/tech/etc.)
    sense_tag: str = "custom"


@dataclass(frozen=True)
class RouterConfig:
    # Strength of how much we prioritize custom terms when they appear.
    custom_term_boost: float = 1.6

    # How strict we are about preserving context; higher = less rewriting.
    context_lock: float = 0.85

    # Soft penalty weight for forbidden co-occurrences.
    cooccur_penalty: float = 2.0

    # How aggressively we allow switching between senses.
    sense_switch_penalty: float = 0.75

    # Maximum tokens/phrases to track per request (performance).
    max_tracked_phrases: int = 60

    # Threshold to activate custom-vocab forcing.
    force_custom_threshold: float = 0.45


class HybridDictRouter:
    """
    Routes prompt/response behavior by tracking:
      - modern dictionary words/phrases (implicitly, via baseline scorer)
      - custom dictionary terms (explicitly, via entries)

    It constructs a small “constraint plan” that the downstream LLM can follow
    without messing up context.
    """

    def __init__(
        self,
        custom_dict: Iterable[VocabEntry],
        config: RouterConfig | None = None,
    ):
        self.config = config or RouterConfig()
        self.custom_by_term: Dict[str, VocabEntry] = {}
        for e in custom_dict:
            self.custom_by_term[e.term.lower()] = e

        # For fast phrase detection: build regex of terms (escaped)
        terms = sorted(self.custom_by_term.keys(), key=len, reverse=True)
        self.custom_term_regex = re.compile(
            r"\b(" + "|".join(map(re.escape, terms)) + r")\b",
            flags=re.IGNORECASE
        ) if terms else None

    # -----------------------------
    # Token/phrase utilities
    # -----------------------------

    def _normalize_text(self, text: str) -> str:
        text = text.replace("\u00A0", " ")
        return re.sub(r"\s+", " ", text).strip()

    def detect_custom_terms(self, text: str) -> List[VocabEntry]:
        if not self.custom_term_regex:
            return []
        matches = self.custom_term_regex.findall(text)
        seen = []
        out = []
        for m in matches:
            key = m.lower()
            if key in self.custom_by_term and key not in seen:
                seen.append(key)
                out.append(self.custom_by_term[key])
        return out[: self.config.max_tracked_phrases]

    def extract_sense_signature(self, custom_terms: List[VocabEntry]) -> Dict[str, float]:
        """Compute a compact sense signature from custom terms."""
        sig = defaultdict(float)
        for e in custom_terms:
            sig[e.sense_tag] += 1.0
        # Normalize
        total = sum(sig.values()) or 1.0
        for k in list(sig.keys()):
            sig[k] /= total
        return dict(sig)

    def detect_modern_terms(self, text: str) -> List[str]:
        """
        Modern dictionary terms: approximation via “content words”.
        In real usage, replace with a lemmatizer + dictionary check.
        """
        # Simple content-word heuristic
        words = re.findall(r"[A-Za-z][A-Za-z\-']+", text.lower())
        stop = {
            "the", "a", "an", "and", "or", "but", "to", "of", "in", "on",
            "for", "with", "as", "at", "by", "is", "are", "was", "were",
            "be", "been", "it", "this", "that", "these", "those", "from"
        }
        content = [w for w in words if w not in stop and len(w) >= 3]
        # Unique but preserve order
        seen = set()
        out = []
        for w in content:
            if w not in seen:
                seen.add(w)
                out.append(w)
        return out[: self.config.max_tracked_phrases]

    # -----------------------------
    # Constraint planning
    # -----------------------------

    def build_constraint_plan(
        self,
        user_text: str,
        custom_terms: List[VocabEntry],
    ) -> Dict[str, object]:
        """
        Create a compact plan that:
          - preserves original context
          - ensures custom terms appear naturally
          - minimizes co-occur conflicts
        """
        normalized = self._normalize_text(user_text)
        sense_sig = self.extract_sense_signature(custom_terms)

        # Co-occur conflict detection
        custom_term_names = [e.term for e in custom_terms]
        conflicts = []
        for e in custom_terms:
            for b in e.banned_cooccurs:
                if any(t.lower() == b.lower() for t in custom_term_names):
                    conflicts.append((e.term, b))
        conflicts = conflicts[:10]

        # Decide whether to “force” custom usage
        # Heuristic: if user already uses >=1 custom term strongly, force moderately.
        force_strength = min(1.0, 0.35 * len(custom_terms) + (0.25 if len(normalized) > 40 else 0.0))

        force_custom = force_strength >= self.config.force_custom_threshold

        return {
            "normalized_user_text": normalized,
            "custom_terms": [
                {
                    "term": e.term,
                    "canonical": e.canonical,
                    "sense_tag": e.sense_tag,
                    "prefer_patterns": list(e.prefer_patterns),
                    "banned_cooccurs": list(e.banned_cooccurs),
                }
                for e in custom_terms
            ],
            "modern_terms_sample": self.detect_modern_terms(user_text)[:20],
            "sense_signature": sense_sig,
            "force_custom": force_custom,
            "conflicts": conflicts,
            "context_lock": self.config.context_lock,
        }

    # -----------------------------
    # Scoring candidates (context-safe rewriter)
    # -----------------------------

    def _penalty_for_conflicts(self, custom_terms: List[VocabEntry]) -> float:
        if not custom_terms:
            return 0.0
        terms_set = {e.term.lower() for e in custom_terms}
        penalty = 0.0
        for e in custom_terms:
            for b in e.banned_cooccurs:
                if b.lower() in terms_set:
                    penalty += self.config.cooccur_penalty
        return penalty

    def _score_response(
        self,
        candidate: str,
        custom_terms: List[VocabEntry],
        plan: Dict[str, object],
        context_fidelity: float,
    ) -> float:
        """
        A lightweight heuristic scorer:
          - reward presence of custom terms (if plan demands)
          - penalize banned co-occurs
          - penalize large context deviation (approx by overlap)
        """
        cand_l = candidate.lower()

        present = 0
        for e in custom_terms:
            if re.search(r"\b" + re.escape(e.term.lower()) + r"\b", cand_l):
                present += 1

        custom_ratio = (present / len(custom_terms)) if custom_terms else 0.0
        force_custom = bool(plan.get("force_custom", False))
        custom_reward = 0.0
        if custom_terms:
            if force_custom:
                # Encourage higher coverage when forcing
                custom_reward = self.config.custom_term_boost * (custom_ratio ** 1.5)
            else:
                custom_reward = 0.6 * custom_ratio

        conflict_pen = self._penalty_for_conflicts(custom_terms)
        sense_sig = plan.get("sense_signature", {})
        # Approx: if candidate contains any custom sense templates, reward mildly
        sense_reward = 0.0
        if sense_sig and custom_terms:
            # tiny signal: reward if canonical appears (more likely consistent)
            for e in custom_terms:
                if e.canonical.lower() in cand_l:
                    sense_reward += 0.2

        # Context fidelity: overlap of content words between user text and candidate
        user_norm = plan.get("normalized_user_text", "")
        user_words = set(re.findall(r"[A-Za-z][A-Za-z\-']+", str(user_norm).lower()))
        cand_words = set(re.findall(r"[A-Za-z][A-Za-z\-']+", cand_l))
        overlap = len(user_words & cand_words) / (len(user_words) or 1)
        fidelity_reward = context_fidelity * overlap

        return (custom_reward + sense_reward + fidelity_reward) - conflict_pen

    # -----------------------------
    # Candidate generation (template-first)
    # -----------------------------

    def _generate_candidates(
        self,
        user_text: str,
        plan: Dict[str, object],
        custom_terms: List[VocabEntry],
        n: int = 3,
    ) -> List[str]:
        """
        Creates a few safe candidates by weaving custom terms in without
        destroying the user's intent.
        """
        normalized = plan["normalized_user_text"]
        force_custom = plan["force_custom"]

        # Base response skeleton
        base = (
            "Understood. "
            "I will respond using your requested hybrid vocabulary while preserving the original context."
        )

        # If forced, include all custom terms (short, non-contradictory)
        if force_custom and custom_terms:
            canon_list = [e.canonical for e in custom_terms]
            terms_line = "Custom terms in canonical form: " + ", ".join(dict.fromkeys(canon_list)) + "."
            # Add a modern-language bridge sentence
            bridge = "In plain terms, the request is still about: " + normalized + "."
            return [
                f"{base} {terms_line} {bridge}",
                f"{base} {bridge} {terms_line}",
                f"{base} {terms_line} Then I’ll keep standard English meaning aligned to your intent."
            ][:n]
        else:
            # Non-forced: include only the first custom term (if any) to avoid context chaos
            if custom_terms:
                e = custom_terms[0]
                hint = f"I’ll incorporate “{e.canonical}” naturally."
            else:
                hint = "I’ll keep the vocabulary balanced between domain terms and standard language."
            return [
                f"{base} {hint} I’ll maintain context without rewriting your intent.",
                f"{base} {hint} I’ll align terminology while staying faithful to: {normalized}",
                f"{base} {hint} Here’s the response with minimal contextual drift."
            ][:n]

    # -----------------------------
    # Public API
    # -----------------------------

    def hybrid_answer(
        self,
        user_text: str,
        llm_generate_callable,
    ) -> str:
        """
        Main entry:
          - detects custom terms
          - builds a constraint plan
          - generates candidate prompts
          - asks the provided LLM callable to complete
          - scores candidates and selects the best
        """
        custom_terms = self.detect_custom_terms(user_text)
        plan = self.build_constraint_plan(user_text, custom_terms)

        # Create candidate prompts (not raw completions) for the LLM
        candidates = self._generate_candidates(user_text, plan, custom_terms, n=3)

        # Context fidelity (heuristic): higher if user already short
        context_fidelity = 1.0 - min(0.6, abs(len(user_text) - 120) / 300)
        context_fidelity = max(0.35, min(0.95, context_fidelity))

        scored: List[Tuple[float, str]] = []
        for c in candidates:
            # Ask model (or stub) to produce final text
            completion = llm_generate_callable(
                {
                    "user_text": user_text,
                    "constraint_plan": plan,
                    "draft": c
                }
            )
            score = self._score_response(completion, custom_terms, plan, context_fidelity)
            scored.append((score, completion))

        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[0][1] if scored else candidates[0]


# -----------------------------
# LLM stub + wiring point
# -----------------------------

def dummy_llm_generate(payload: Dict[str, object]) -> str:
    """
    Replace this with your real LLM call.
    The payload includes:
      - user_text
      - constraint_plan (custom terms, sense sig, conflicts, etc.)
      - draft (a safe candidate scaffold)
    """
    user_text = str(payload["user_text"])
    plan = payload["constraint_plan"]
    draft = str(payload["draft"])

    custom_terms = plan.get("custom_terms", [])
    force_custom = bool(plan.get("force_custom", False))
    conflicts = plan.get("conflicts", [])

    # “Successfully without messing up context”:
    # We avoid aggressive rewriting and preserve a stable core.
    if conflicts:
        # Minimal conflict handling: acknowledge and continue.
        return (
            f"{draft} "
            f"I detected potential co-occurrence conflicts: {conflicts}. "
            f"I will keep the response coherent and avoid contradicting those terms. "
            f"Your intent remains: {user_text}"
        )

    if force_custom and custom_terms:
        # Ensure canonical terms appear (no contradiction logic beyond soft rules)
        canon = [t["canonical"] for t in custom_terms]
        canon_unique = list(dict.fromkeys(canon))
        return f"{draft} Canonical custom vocabulary: {', '.join(canon_unique)}. Intent: {user_text}"

    # Otherwise, just keep draft stable
    return f"{draft} Intent preserved: {user_text}"


# -----------------------------
# Example usage
# -----------------------------

if __name__ == "__main__":
    # Define a custom dictionary with fantasy/game/tech terms.
    custom_dict = [
        VocabEntry(term="hyperdimensional", canonical="hyperdimensional", sense_tag="quantum"),
        VocabEntry(term="qubit", canonical="qubit", sense_tag="quantum"),
        VocabEntry(term="entropy", canonical="entropy", sense_tag="info_theory"),
        VocabEntry(term="sacred-arts", canonical="sacred-arts", sense_tag="ritual_ux",
                   banned_cooccurs=("entropy",)),  # soft demo constraint
        VocabEntry(term="transpile", canonical="transpile", sense_tag="programming"),
        VocabEntry(term="quantum-space", canonical="quantum-space", sense_tag="quantum"),
    ]

    router = HybridDictRouter(custom_dict)

    # Prompt that includes BOTH custom + modern terms
    prompt = (
        "Explain how an LLM can use hyperdimensional qubit reasoning "
        "and also keep modern English context intact while it transpile-s the plan "
        "inside quantum-space."
    )

    answer = router.hybrid_answer(prompt, dummy_llm_generate)
    print(answer)
