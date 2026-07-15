# llm_conversation_organizer.py
# A lightweight Python module that:
# 1) classifies utterances (messages) into topical categories
# 2) extracts and normalizes key facts
# 3) stores them in a conversation knowledge graph
# 4) produces an organized summary + timeline
#
# NOTE:
# - This file is framework-agnostic: you can plug in your own LLM.
# - For demonstration, it uses simple rule-based fallbacks.
# - Replace `classify_with_llm()` / `extract_with_llm()` with real calls.

from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional, Tuple, Iterable
import re
import json
import uuid
import math
import datetime


# ----------------------------
# Utilities
# ----------------------------

def now_iso() -> str:
    return datetime.datetime.utcnow().replace(microsecond=0).isoformat() + "Z"


def stable_id(prefix: str, text: str) -> str:
    # Deterministic-ish identifier for the same text in a consistent runtime.
    # (Not cryptographic; good for game-design style graph dedup.)
    h = 0
    for ch in text:
        h = (h * 131 + ord(ch)) % (10**12 + 39)
    return f"{prefix}_{h}"


def normalize_text(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s


def sentence_split(text: str) -> List[str]:
    text = normalize_text(text)
    if not text:
        return []
    # Simple sentence boundary detection (good enough for organizer scaffolding)
    parts = re.split(r"(?<=[.!?])\s+", text)
    return [p.strip() for p in parts if p.strip()]


def simple_keywords(text: str) -> List[str]:
    # Extremely simple keyword extraction fallback.
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9_-]{2,}", text.lower())
    stop = {
        "the","and","for","with","that","this","from","into","about","have","has","had","your","you",
        "are","was","were","will","would","should","could","can","may","might","just","like","also",
        "what","when","where","why","how","who","i","we","they","them","their","our","my","me",
        "it","its","or","of","to","in","on","at","as","is","be","by","an","a","i'm","im"
    }
    out = []
    seen = set()
    for t in tokens:
        if t in stop:
            continue
        if t not in seen:
            seen.add(t)
            out.append(t)
    return out[:12]


# ----------------------------
# Data Model
# ----------------------------

@dataclass
class Message:
    id: str
    role: str  # "user" or "assistant" (or system)
    content: str
    timestamp: str = field(default_factory=now_iso)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ClassifiedItem:
    message_id: str
    category: str
    confidence: float
    facts: List[str] = field(default_factory=list)
    topics: List[str] = field(default_factory=list)
    rationale: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class KnowledgeNode:
    node_id: str
    kind: str  # "fact", "topic", "claim", "entity"
    label: str
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class KnowledgeEdge:
    src: str
    dst: str
    relation: str  # "supports", "contrasts", "belongs_to", "mentions", etc.
    weight: float = 1.0
    payload: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class ConversationKnowledgeGraph:
    nodes: Dict[str, KnowledgeNode] = field(default_factory=dict)
    edges: List[KnowledgeEdge] = field(default_factory=list)

    def add_node(self, node: KnowledgeNode) -> None:
        self.nodes[node.node_id] = node

    def add_edge(self, edge: KnowledgeEdge) -> None:
        self.edges.append(edge)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "nodes": {k: v.to_dict() for k, v in self.nodes.items()},
            "edges": [e.to_dict() for e in self.edges],
        }


# ----------------------------
# LLM Adapter (Replace with real LLM)
# ----------------------------

class LLMInterface:
    """
    Plug in your own model.
    You only need to implement classify() and extract() if you want LLM behavior.
    """

    def classify(self, conversation: List[Message], message: Message) -> Dict[str, Any]:
        raise NotImplementedError

    def extract(self, message: Message, category: str) -> Dict[str, Any]:
        raise NotImplementedError


class RuleBasedLLM(LLMInterface):
    """
    Fallback demonstrator:
    - Classifies based on keyword heuristics.
    - Extracts facts as short sentence fragments / normalized sentences.
    """

    CATEGORIES = [
        "question",
        "instruction",
        "request",
        "plan",
        "preference",
        "constraint",
        "definition",
        "idea",
        "error",
        "chitchat",
        "other",
    ]

    KEYWORDS_TO_CATEGORY: List[Tuple[str, str]] = [
        ("how", "question"),
        ("what", "question"),
        ("why", "question"),
        ("when", "question"),
        ("where", "question"),
        ("please", "request"),
        ("could you", "request"),
        ("can you", "request"),
        ("i want", "request"),
        ("should", "constraint"),
        ("must", "constraint"),
        ("require", "constraint"),
        ("define", "definition"),
        ("let's", "plan"),
        ("i will", "plan"),
        ("i think", "idea"),
        ("idea", "idea"),
        ("error", "error"),
        ("no", "constraint"),
        ("because", "plan"),
    ]

    def classify(self, conversation: List[Message], message: Message) -> Dict[str, Any]:
        text = message.content.lower()
        category = "other"
        confidence = 0.35

        for kw, cat in self.KEYWORDS_TO_CATEGORY:
            if kw in text:
                category = cat
                confidence = 0.7
                break

        # If it's short conversational-ish:
        if len(text) < 45 and any(w in text for w in ["hi", "hello", "thanks", "lol", "cool"]):
            category = "chitchat"
            confidence = 0.75

        topics = simple_keywords(message.content)
        return {
            "category": category,
            "confidence": confidence,
            "topics": topics,
            "rationale": "Rule-based heuristic classification (fallback).",
        }

    def extract(self, message: Message, category: str) -> Dict[str, Any]:
        facts: List[str] = []
        sents = sentence_split(message.content)

        # For organizer purposes, we treat sentences as candidate "facts",
        # then filter by length and punctuation.
        for s in sents:
            s_norm = normalize_text(s)
            if not s_norm:
                continue
            if len(s_norm) < 10:
                continue
            if category in {"instruction", "request", "constraint"}:
                # Keep imperative-ish lines
                if re.search(r"\b(please|do|make|generate|classify|extract|organize|use|store|add)\b", s_norm, re.I):
                    facts.append(s_norm)
                else:
                    # Keep anyway if it's meaningful
                    facts.append(s_norm)
            else:
                facts.append(s_norm)

        # Deduplicate by normalized string
        dedup = []
        seen = set()
        for f in facts:
            key = f.lower()
            if key not in seen:
                seen.add(key)
                dedup.append(f)

        return {
            "facts": dedup[:8],
            "rationale": "Rule-based extraction: sentence-level candidates.",
        }


# ----------------------------
# The Organizer / Classifier
# ----------------------------

class ConversationOrganizer:
    """
    Classifies and organizes information within a conversation.

    Pipeline:
      1) classify each message into a category + topics
      2) extract candidate facts
      3) insert into a knowledge graph:
         - topic nodes
         - fact nodes
         - edges: fact -> topic (belongs_to), message -> fact (mentions)
    """

    def __init__(
        self,
        llm: Optional[LLMInterface] = None,
        categories: Optional[List[str]] = None,
        min_confidence: float = 0.45,
    ):
        self.llm = llm or RuleBasedLLM()
        self.categories = categories or RuleBasedLLM.CATEGORIES
        self.min_confidence = min_confidence

    def ingest(self, conversation_turns: Iterable[Dict[str, Any]]) -> List[Message]:
        """
        Input format example:
          [{"role":"user","content":"..."}, {"role":"assistant","content":"..."}]
        """
        messages: List[Message] = []
        for t in conversation_turns:
            role = t.get("role", "user")
            content = t.get("content", "")
            if not content:
                continue
            messages.append(
                Message(
                    id=str(uuid.uuid4()),
                    role=role,
                    content=content,
                )
            )
        return messages

    def classify_message(self, conversation: List[Message], message: Message) -> ClassifiedItem:
        resp = self.llm.classify(conversation, message)
        category = resp.get("category", "other")
        confidence = float(resp.get("confidence", 0.0))
        topics = resp.get("topics", []) or []
        rationale = resp.get("rationale")

        # Extract facts with LLM (or fallback)
        if confidence >= self.min_confidence:
            extracted = self.llm.extract(message, category)
            facts = extracted.get("facts", []) or []
        else:
            # Low confidence: still extract lightly, but keep conservative
            extracted = self.llm.extract(message, category)
            facts = extracted.get("facts", [])[:3]

        return ClassifiedItem(
            message_id=message.id,
            category=category,
            confidence=confidence,
            facts=facts,
            topics=topics,
            rationale=rationale,
        )

    def build_kg(self, conversation: List[Message], classified: List[ClassifiedItem]) -> ConversationKnowledgeGraph:
        kg = ConversationKnowledgeGraph()

        # Create topic nodes + fact nodes and link them.
        for item in classified:
            msg = next((m for m in conversation if m.id == item.message_id), None)
            if msg is None:
                continue

            # Topic nodes
            for topic in item.topics:
                topic_label = normalize_text(topic)
                node_id = stable_id("topic", topic_label)
                kg.add_node(KnowledgeNode(
                    node_id=node_id,
                    kind="topic",
                    label=topic_label,
                    payload={
                        "category_hint": item.category,
                    }
                ))

            # Fact nodes
            for fact in item.facts:
                fact_label = normalize_text(fact)
                if not fact_label:
                    continue
                fact_id = stable_id("fact", fact_label)
                kg.add_node(KnowledgeNode(
                    node_id=fact_id,
                    kind="fact",
                    label=fact_label,
                    payload={
                        "category": item.category,
                        "confidence": item.confidence,
                        "source_message_id": item.message_id,
                        "source_role": msg.role,
                    }
                ))

                # Link fact -> each topic
                for topic in item.topics[:5]:
                    topic_id = stable_id("topic", normalize_text(topic))
                    if topic_id in kg.nodes:
                        kg.add_edge(KnowledgeEdge(
                            src=fact_id,
                            dst=topic_id,
                            relation="belongs_to",
                            weight=max(0.2, item.confidence)
                        ))

                # Link fact -> message
                msg_node_id = stable_id("msg", item.message_id)
                if msg_node_id not in kg.nodes:
                    kg.add_node(KnowledgeNode(
                        node_id=msg_node_id,
                        kind="claim",
                        label=f"Message ({msg.role})",
                        payload={"message_id": item.message_id, "timestamp": msg.timestamp}
                    ))
                kg.add_edge(KnowledgeEdge(
                    src=msg_node_id,
                    dst=fact_id,
                    relation="mentions",
                    weight=1.0
                ))

        return kg

    def organize(self, conversation_turns: Iterable[Dict[str, Any]]) -> Dict[str, Any]:
        conversation = self.ingest(conversation_turns)

        classified: List[ClassifiedItem] = []
        for m in conversation:
            classified.append(self.classify_message(conversation, m))

        kg = self.build_kg(conversation, classified)

        # Produce organized outputs:
        # - category -> messages
        # - topic summaries
        categories_map: Dict[str, List[Dict[str, Any]]] = {}
        for msg, item in zip(conversation, classified):
            categories_map.setdefault(item.category, []).append({
                "message": msg.content,
                "message_id": msg.id,
                "confidence": item.confidence,
                "topics": item.topics,
                "facts": item.facts,
            })

        # Timeline of claims/facts
        timeline_facts = []
        for item in classified:
            msg = next((m for m in conversation if m.id == item.message_id), None)
            if not msg:
                continue
            for fact in item.facts:
                timeline_facts.append({
                    "timestamp": msg.timestamp,
                    "role": msg.role,
                    "category": item.category,
                    "fact": fact,
                    "confidence": item.confidence,
                })
        timeline_facts.sort(key=lambda x: x["timestamp"])

        return {
            "conversation_summary": {
                "message_count": len(conversation),
                "categories": list(categories_map.keys()),
            },
            "categories": categories_map,
            "timeline_facts": timeline_facts,
            "knowledge_graph": kg.to_dict(),
            "raw_classifications": [c.to_dict() for c in classified],
        }


# ----------------------------
# Example usage (remove in production)
# ----------------------------

if __name__ == "__main__":
    demo_turns = [
        {"role": "user", "content": "Can you classify what I’m asking for and organize it into categories?"},
        {"role": "assistant", "content": "Sure. I’ll label each message, extract key facts, and build a knowledge graph."},
        {"role": "user", "content": "Also extract constraints and define the concepts we touch."},
        {"role": "assistant", "content": "Constraints: keep output structured. Concepts: conversation classification and fact extraction."},
    ]

    organizer = ConversationOrganizer(llm=RuleBasedLLM(), min_confidence=0.45)
    out = organizer.organize(demo_turns)
    print(json.dumps(out, indent=2)[:4000])  # truncate for terminal readability
    # Save full output:
    with open("conversation_organized.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)
