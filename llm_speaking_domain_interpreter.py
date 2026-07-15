# llm_speaking_domain_interpreter.py
"""
Concept: An LLM reading/interpreting a speaking domain.

This file implements a lightweight "speaking domain interpreter" pipeline:
1) Domain schema definition (what the model should pay attention to)
2) Segmentation of spoken text into utterances / spans
3) Feature extraction (intent, entities, constraints, stance)
4) Interpretation into a structured "DomainState"
5) Optional "action planning" step that maps interpretation -> operations

Design goal (game/AI-friendly):
- Keep it domain-driven rather than pure chat.
- Return structured outputs suitable for downstream systems.
"""

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple
import re
import json
import math


# -----------------------------
# 1) Domain Schema
# -----------------------------

@dataclass
class SpeakingDomainSchema:
    """
    A minimal schema describing how to interpret speech for a domain.
    Think of this as: "what counts as meaning here?"
    """
    domain_name: str
    intent_labels: List[str]
    entity_labels: List[str]
    allowed_actions: List[str]
    # constraint patterns: regex -> semantic tag
    constraint_rules: Dict[str, str] = field(default_factory=dict)

    def validate(self, interpretation: "DomainState") -> None:
        if interpretation.intent not in self.intent_labels:
            raise ValueError(f"Intent '{interpretation.intent}' not in schema intent_labels.")
        for ent in interpretation.entities:
            if ent["type"] not in self.entity_labels:
                raise ValueError(f"Entity type '{ent['type']}' not in schema entity_labels.")
        for act in interpretation.proposed_actions:
            if act["action"] not in self.allowed_actions:
                raise ValueError(f"Action '{act['action']}' not in schema allowed_actions.")


# -----------------------------
# 2) Domain State
# -----------------------------

@dataclass
class DomainState:
    """
    Structured interpretation of an utterance in the speaking domain.
    """
    domain: str
    raw_text: str
    utterances: List[str]
    intent: str
    confidence: float
    entities: List[Dict[str, str]]          # e.g. [{"type":"PERSON","value":"Alice"}]
    constraints: Dict[str, Any]             # e.g. {"must_include":"deadline"}
    stance: str                              # e.g. "request", "inform", "question"
    proposed_actions: List[Dict[str, Any]]  # e.g. [{"action":"schedule_meeting","params":{...}}]


# -----------------------------
# 3) Interpreter Core
# -----------------------------

class SpeakingDomainInterpreter:
    """
    This is a deterministic / heuristic "interpreter" scaffold.
    You can swap the scoring/labeling parts with an actual LLM call later,
    while keeping the structured interface stable.
    """

    def __init__(self, schema: SpeakingDomainSchema):
        self.schema = schema

    # --- Text segmentation ---
    def segment_utterances(self, text: str) -> List[str]:
        """
        Split by punctuation and newlines into likely utterances.
        Keeps it intentionally simple for portability.
        """
        text = text.strip()
        if not text:
            return []

        # Normalize whitespace
        text = re.sub(r"\s+", " ", text)

        # Split on sentence-ending punctuation + newline
        parts = re.split(r"(?<=[\.\!\?])\s+|\n+", text)
        utterances = [p.strip() for p in parts if p.strip()]
        return utterances if utterances else [text]

    # --- Lightweight "NLP" helpers ---
    def _detect_stance(self, utterance: str) -> str:
        u = utterance.lower().strip()
        if u.endswith("?") or u.startswith(("how", "what", "why", "when", "where", "who")):
            return "question"
        if any(u.startswith(x) for x in ("please", "can you", "could you", "would you", "i need you")):
            return "request"
        if any(u.startswith(x) for x in ("i think", "i believe", "the plan is", "we will", "it is", "i confirm")):
            return "inform"
        # fallback
        return "inform"

    def _extract_entities(self, utterance: str) -> List[Dict[str, str]]:
        """
        Heuristic entity extractor.
        - PERSON: Capitalized words sequences
        - DATE: yyyy-mm-dd or mm/dd or Month names
        - TIME: patterns like 10:30, 9am, 14:00
        - NUMBER: digits
        """
        ents: List[Dict[str, str]] = []
        u = utterance

        # DATE: yyyy-mm-dd
        for m in re.finditer(r"\b(19|20)\d{2}-\d{2}-\d{2}\b", u):
            ents.append({"type": "DATE", "value": m.group(0)})

        # DATE: mm/dd or dd/mm with /
        for m in re.finditer(r"\b\d{1,2}/\d{1,2}/\d{2,4}\b", u):
            if not any(e["type"] == "DATE" and e["value"] == m.group(0) for e in ents):
                ents.append({"type": "DATE", "value": m.group(0)})

        # TIME: 9am, 10:30pm, 14:00
        for m in re.finditer(r"\b\d{1,2}(:\d{2})?\s?(am|pm)\b", u, flags=re.IGNORECASE):
            ents.append({"type": "TIME", "value": m.group(0)})

        # TIME: HH:MM 24-hour
        for m in re.finditer(r"\b([01]?\d|2[0-3]):[0-5]\d\b", u):
            ents.append({"type": "TIME", "value": m.group(0)})

        # NUMBER
        for m in re.finditer(r"\b\d+(\.\d+)?\b", u):
            ents.append({"type": "NUMBER", "value": m.group(0)})

        # PERSON-like: sequences of Capitalized words (very rough)
        # Example: "Alice" or "Dr. Smith"
        for m in re.finditer(r"\b(?:Dr\.\s+)?[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", u):
            val = m.group(0)
            # Avoid false positives like "Monday"
            if val.lower() in {"monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"}:
                continue
            # Skip if it looks like a date month label already
            if re.match(r"^(January|February|March|April|May|June|July|August|September|October|November|December)$", val):
                continue
            ents.append({"type": "PERSON", "value": val})

        # De-dupe
        dedup = []
        seen = set()
        for e in ents:
            key = (e["type"], e["value"])
            if key not in seen:
                seen.add(key)
                dedup.append(e)
        return dedup

    def _extract_constraints(self, utterance: str) -> Dict[str, Any]:
        """
        Apply constraint rules from schema: regex -> tag.
        Produces a simple dict of constraint tags hit.
        """
        constraints: Dict[str, Any] = {}
        for pattern, tag in self.schema.constraint_rules.items():
            if re.search(pattern, utterance, flags=re.IGNORECASE):
                constraints[tag] = True
        return constraints

    def _score_intent(self, utterance: str) -> Tuple[str, float]:
        """
        Very small intent scoring based on keyword overlap.
        Replace this with an LLM classifier later.
        """
        u = utterance.lower()

        # Map intent label -> keyword hints (domain-agnostic default)
        hint_map = {
            "request": ["please", "can you", "could you", "would you", "i need", "help"],
            "confirm": ["confirm", "confirmed", "yes", "sure", "i agree", "i confirm"],
            "deny": ["no", "not", "don't", "cannot", "can't"],
            "question": ["?", "what", "how", "why", "when", "where", "who"],
            "inform": ["i think", "the plan", "we will", "it is", "update", "details"],
        }

        best_intent = self.schema.intent_labels[0] if self.schema.intent_labels else "inform"
        best_score = -1.0

        for intent in self.schema.intent_labels:
            hints = hint_map.get(intent, [intent])
            score = 0.0
            for h in hints:
                if h.lower() in u:
                    score += 1.0
            # If no hints match, slight prior by stance/punctuation
            if score == 0.0:
                if intent == "question" and utterance.strip().endswith("?"):
                    score = 0.4
                elif intent == "request" and utterance.lower().startswith(("please", "can you", "could you")):
                    score = 0.4
                else:
                    score = 0.1
            if score > best_score:
                best_score = score
                best_intent = intent

        # Convert score to [0,1] confidence
        confidence = 1.0 - math.exp(-best_score)
        return best_intent, float(confidence)

    # --- Action planning ---
    def propose_actions(self, state: DomainState) -> List[Dict[str, Any]]:
        """
        Map interpretation -> actions.
        Here it's heuristic. Later you can drive this with an LLM that outputs JSON.
        """
        actions: List[Dict[str, Any]] = []
        u = state.raw_text.lower()

        # Example patterns
        if "schedule" in u or (state.intent == "request" and "meeting" in u):
            actions.append({"action": "schedule_meeting", "params": {}})
        if "deadline" in u or state.constraints.get("deadline", False):
            actions.append({"action": "set_deadline", "params": {}})
        if "cancel" in u:
            actions.append({"action": "cancel_task", "params": {}})

        # Fallback: if no actions inferred, choose a safe "none" if allowed.
        if not actions:
            if "noop" in self.schema.allowed_actions:
                actions.append({"action": "noop", "params": {}})
        return actions

    # --- Main interpret call ---
    def interpret(self, text: str) -> DomainState:
        utterances = self.segment_utterances(text)
        joined = " ".join(utterances) if utterances else text

        # Use the "most informative" utterance (heuristic: longest)
        if utterances:
            main = max(utterances, key=len)
        else:
            main = text

        stance = self._detect_stance(main)
        entities = self._extract_entities(main)
        constraints = self._extract_constraints(main)
        intent, conf = self._score_intent(main)

        state = DomainState(
            domain=self.schema.domain_name,
            raw_text=joined,
            utterances=utterances,
            intent=intent,
            confidence=conf,
            entities=entities,
            constraints=constraints,
            stance=stance,
            proposed_actions=[]
        )

        state.proposed_actions = self.propose_actions(state)

        # Validate against schema
        self.schema.validate(state)
        return state


# -----------------------------
# 4) Example usage
# -----------------------------

def example():
    schema = SpeakingDomainSchema(
        domain_name="CustomerSupportSpeech",
        intent_labels=["request", "confirm", "deny", "question", "inform"],
        entity_labels=["PERSON", "DATE", "TIME", "NUMBER"],
        allowed_actions=["schedule_meeting", "set_deadline", "cancel_task", "noop"],
        constraint_rules={
            r"\bdeadline\b": "deadline",
            r"\bASAP\b|\bas soon as possible\b": "asap",
        },
    )

    interpreter = SpeakingDomainInterpreter(schema)

    text = """
    Hi, could you please schedule a meeting with Dr. Smith on 2026-07-20 at 14:00?
    We need a deadline too—ASAP.
    """

    state = interpreter.interpret(text)
    print(json.dumps(asdict(state), indent=2))


if __name__ == "__main__":
    example()
