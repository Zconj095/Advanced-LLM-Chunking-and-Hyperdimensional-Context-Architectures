#!/usr/bin/env python3
"""
multi_doc_reasoning_speaker.py

Concept: An LLM that performs reasoning across multiple documents internally,
while also "speaking" (emitting an answer) in parallel/while reasoning.

This file is a *game-design / systems* inspired prototype that simulates:
- Internal multi-document reasoning via hidden scratchpads
- A planner that decomposes the task into steps
- A "speaker" that streams partial conclusions while reasoning continues
- A "transpile" layer that turns reasoning steps into a final response

No real LLM calls are made; it’s an algorithmic scaffold you can later plug
into a real model.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Any, Optional, Iterable, Tuple
import re
import time
import uuid
import queue
import threading


# -----------------------------
# Document representation
# -----------------------------

@dataclass
class Document:
    doc_id: str
    title: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)

    def chunks(self, chunk_size: int = 600, overlap: int = 120) -> List[str]:
        """
        Simple chunker to emulate "retrieval across documents".
        """
        text = self.content.strip()
        if not text:
            return []
        chunks: List[str] = []
        i = 0
        while i < len(text):
            j = min(len(text), i + chunk_size)
            chunks.append(text[i:j])
            i = j - overlap
            if i <= 0:
                break
        return [c.strip() for c in chunks if c.strip()]


# -----------------------------
# Internal reasoning structures
# -----------------------------

@dataclass
class ReasoningState:
    """
    Hidden internal state.
    """
    task: str
    doc_ids: List[str]
    scratch: List[str] = field(default_factory=list)
    plan: List[str] = field(default_factory=list)
    evidence_map: Dict[str, List[str]] = field(default_factory=dict)  # claim -> evidence chunks
    unresolved: List[str] = field(default_factory=list)
    completed: bool = False
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))


@dataclass
class SpeakerEvent:
    """
    Streamed events that represent "speaking while reasoning".
    """
    kind: str  # "progress", "draft", "final", "warning"
    text: str
    token_like_ts: float = field(default_factory=lambda: time.time())


# -----------------------------
# "Transpilation": reasoning -> response
# -----------------------------

def simple_claim_extractor(text: str) -> List[str]:
    # Heuristic "claims": sentences or clauses.
    # Replace with better NLP if needed.
    sents = re.split(r"(?<=[.!?])\s+", text.strip())
    return [s.strip() for s in sents if s.strip() and len(s.strip()) > 20]


def score_relevance(query: str, chunk: str) -> float:
    """
    Tiny keyword-overlap relevance score (emulates retrieval).
    """
    q = set(re.findall(r"\w+", query.lower()))
    c = set(re.findall(r"\w+", chunk.lower()))
    if not q or not c:
        return 0.0
    return len(q & c) / max(1, len(q))


def select_evidence(task: str, docs: List[Document], top_k: int = 4) -> Dict[str, List[str]]:
    """
    Build an evidence map keyed by extracted "claims".
    """
    evidence: Dict[str, List[str]] = {}
    claims = simple_claim_extractor(task) or [task]

    # Pool chunks
    all_chunks: List[Tuple[str, str, str]] = []  # (doc_id, title, chunk)
    for d in docs:
        for ch in d.chunks():
            all_chunks.append((d.doc_id, d.title, ch))

    for claim in claims:
        scored = []
        for doc_id, title, ch in all_chunks:
            scored.append((score_relevance(claim, ch), doc_id, title, ch))
        scored.sort(key=lambda x: x[0], reverse=True)
        best = [f"[{doc_id} | {title}] {ch}" for s, doc_id, title, ch in scored[:top_k] if s > 0.05]
        evidence[claim] = best

    return evidence


def transpile_internal_to_speech(
    state: ReasoningState,
    mode: str = "concise",
) -> str:
    """
    Turn internal state into a user-facing response.
    This is the "assembled" layer: evidence + plan -> response.
    """
    plan_str = "\n".join([f"- {p}" for p in state.plan]) if state.plan else ""
    evidence_lines = []
    # Flatten evidence map
    for claim, evs in state.evidence_map.items():
        if not evs:
            continue
        evidence_lines.append(f"Claim: {claim}\nEvidence:")
        for e in evs:
            evidence_lines.append(f"  - {e}")

    # Build final draft
    if mode == "concise":
        body = []
        if evidence_lines:
            body.append("Synthesis (multi-document):")
            body.extend(evidence_lines[: min(10, len(evidence_lines))])
        else:
            body.append("Synthesis (multi-document): No strong evidence overlap found with the given task.")
        if state.unresolved:
            body.append("\nUnresolved:")
            body.extend([f"- {u}" for u in state.unresolved[:5]])
        return "\n".join(body)

    # mode == "detailed"
    body = [
        "Synthesis (multi-document, internally reasoned):",
        "",
        "Plan:",
        plan_str if plan_str else "(none)",
        "",
        "Evidence-backed notes:",
        "\n".join(evidence_lines[:25]) if evidence_lines else "(none)",
    ]
    if state.unresolved:
        body += ["", "Unresolved:", "\n".join([f"- {u}" for u in state.unresolved])]
    return "\n".join(body)


# -----------------------------
# Planner and Reasoner
# -----------------------------

def make_plan(task: str, max_steps: int = 6) -> List[str]:
    """
    Decompose task into steps. Pure heuristic.
    """
    keyphrases = re.findall(r"[A-Za-z0-9][A-Za-z0-9_\- ]{3,}", task)
    base = []
    if "compare" in task.lower():
        base = ["Identify comparison dimensions", "Extract relevant facts from each document", "Normalize definitions", "Contrast points, including edge cases", "Conclude with a ranked synthesis"]
    elif "summarize" in task.lower():
        base = ["Extract key themes", "Find supporting details", "Compress into bullets", "Preserve any caveats/uncertainties", "Produce final summary"]
    else:
        base = ["Extract relevant statements across documents", "Determine what is being asked precisely", "Assemble evidence per sub-claim", "Resolve conflicts or ambiguities", "Draft response", "Check consistency with evidence"]
    if not base:
        base = ["Retrieve relevant spans", "Extract claims", "Link claims to evidence", "Draft answer", "Validate"]
    # Limit
    return base[:max_steps]


def reason_stepwise(state: ReasoningState, docs: List[Document], step_delay: float = 0.35):
    """
    Simulated internal reasoning. Populates state.scratch and evidence_map.
    """
    # Step 1: plan
    state.plan = make_plan(state.task)
    state.scratch.append(f"[{state.run_id}] Plan constructed: {state.plan}")

    # Emit partial speaker updates through scratch entries (handled elsewhere)
    time.sleep(step_delay)

    # Step 2: retrieval/evidence
    state.scratch.append("[evidence] Selecting evidence chunks across documents...")
    ev = select_evidence(state.task, docs, top_k=4)
    state.evidence_map = ev
    time.sleep(step_delay)

    # Step 3: resolve conflicts / uncertainties (heuristic)
    # If evidence overlaps poorly, mark unresolved.
    flat = [e for evs in state.evidence_map.values() for e in evs]
    if len(flat) < 3:
        state.unresolved.append("Low evidence overlap. Response may be speculative without clearer document matches.")

    # Step 4: conclude
    state.scratch.append("[synthesis] Assembling claims + evidence into a coherent answer.")
    state.completed = True
    time.sleep(step_delay)


# -----------------------------
# Speaker loop: "speaks while reasoning"
# -----------------------------

class MultiDocReasonerSpeaker:
    def __init__(self, step_delay: float = 0.35):
        self.step_delay = step_delay
        self._q: "queue.Queue[SpeakerEvent]" = queue.Queue()

    def _speaker_worker(self, state: ReasoningState, docs: List[Document], stream: bool = True):
        """
        While reasoning proceeds, periodically emit drafts.
        This simulates "internal thinking while speaking".
        """
        # We'll draft in phases based on scratch growth.
        last_scratch_len = 0

        while not state.completed or len(state.scratch) != last_scratch_len:
            # Check new scratch items and emit progressively.
            cur = len(state.scratch)
            if cur > last_scratch_len:
                # Emit a progress draft
                if stream:
                    if state.evidence_map:
                        draft = transpile_internal_to_speech(state, mode="concise")
                        self._q.put(SpeakerEvent(kind="draft", text=draft))
                    else:
                        progress = "Thinking internally across documents: building plan and retrieving evidence..."
                        self._q.put(SpeakerEvent(kind="progress", text=progress))
                last_scratch_len = cur

            if state.completed:
                break
            time.sleep(self.step_delay / 2)

        # Final
        final_text = transpile_internal_to_speech(state, mode="detailed")
        self._q.put(SpeakerEvent(kind="final", text=final_text))

    def run(
        self,
        task: str,
        documents: List[Document],
        stream: bool = True,
    ) -> Iterable[SpeakerEvent]:
        """
        Returns an iterator of SpeakerEvents. If stream=False, yields just final.
        """
        state = ReasoningState(task=task, doc_ids=[d.doc_id for d in documents])

        # Start reasoning in one thread; speaking in main thread via queue.
        t_reason = threading.Thread(
            target=reason_stepwise,
            args=(state, documents, self.step_delay),
            daemon=True,
        )

        if stream:
            t_speak = threading.Thread(
                target=self._speaker_worker,
                args=(state, documents, True),
                daemon=True,
            )
            t_speak.start()

        t_reason.start()

        # Stream from queue
        if stream:
            while True:
                ev = self._q.get()
                yield ev
                if ev.kind == "final":
                    break
        else:
            # Wait completion and return final only
            t_reason.join()
            # Produce single final event
            final_text = transpile_internal_to_speech(state, mode="detailed")
            yield SpeakerEvent(kind="final", text=final_text)


# -----------------------------
# Example usage
# -----------------------------

def _demo():
    docs = [
        Document(
            doc_id="D1",
            title="Document A",
            content=(
                "Quantum reasoning benefits from decomposing tasks into subclaims. "
                "Evidence selection improves consistency, while unresolved ambiguities should be flagged."
            ),
        ),
        Document(
            doc_id="D2",
            title="Document B",
            content=(
                "Multi-document synthesis requires aligning definitions and citing relevant spans. "
                "When evidence overlap is low, responses should include uncertainty notes."
            ),
        ),
        Document(
            doc_id="D3",
            title="Document C",
            content=(
                "A planner can construct steps: retrieve evidence, assemble claims, validate against documents. "
                "Streaming drafts while reasoning continues can increase responsiveness."
            ),
        ),
    ]

    task = "Summarize how multi-document reasoning can be performed internally while speaking partial drafts before completion."

    bot = MultiDocReasonerSpeaker(step_delay=0.25)
    for ev in bot.run(task=task, documents=docs, stream=True):
        prefix = {"progress": "[...]", "draft": "[draft]", "final": "[final]", "warning": "[!]"}.get(ev.kind, f"[{ev.kind}]")
        print(prefix, ev.text, "\n")


if __name__ == "__main__":
    _demo()
