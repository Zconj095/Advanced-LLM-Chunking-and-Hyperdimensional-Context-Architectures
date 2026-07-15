"""
spoken_debate_vs_argument.py

A small, game-design-friendly simulation of two dialogue modes:

- Spoken Argument: optimizes for winning by persuasion/strength.
- Spoken Debate: optimizes for adjudication by structured claims, evidence, and rebuttals.

This file includes:
1) Core data structures for utterances and dialogue moves
2) A scoring model for each mode
3) A toy simulator that shows how the same speaker set behaves differently
"""

from __future__ import annotations
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import List, Dict, Tuple
import random


class Mode(Enum):
    ARGUMENT = auto()
    DEBATE = auto()


class MoveType(Enum):
    CLAIM = auto()
    EVIDENCE = auto()
    REBUTTAL = auto()
    CLARIFICATION = auto()
    CONCESSION = auto()
    QUESTION = auto()
    SUMMARIZE = auto()


@dataclass
class Utterance:
    speaker: str
    move: MoveType
    text: str
    # lightweight annotation for scoring; in real systems this could be extracted by NLP
    targets: List[str] = field(default_factory=list)   # who/what is being targeted
    cites_evidence: bool = False
    has_concession: bool = False
    is_structured: bool = False  # debate-style structure cues (e.g., "therefore", "in response", etc.)
    asks_question: bool = False
    summarizes: bool = False


@dataclass
class DialogueState:
    mode: Mode
    topic: str
    participants: List[str]
    moves: List[Utterance] = field(default_factory=list)
    # Track lightweight “truth maintenance” signals
    claim_support: Dict[str, float] = field(default_factory=dict)  # claim_id -> support score
    rebuttal_links: int = 0
    concessions: int = 0
    questions: int = 0


# --- Scoring model (toy) ------------------------------------------------------

def _score_utterance_argument(u: Utterance, st: DialogueState) -> float:
    """
    Argument scoring: rewards rhetorical pressure and countering opponents.
    Debate is more structure- and evidence-aware; argument is more victory- and persuasion-aware.
    """
    base = 0.0
    if u.move == MoveType.CLAIM:
        base += 1.2
    elif u.move == MoveType.EVIDENCE:
        base += 0.9 if u.cites_evidence else 0.2
    elif u.move == MoveType.REBUTTAL:
        base += 1.6
    elif u.move == MoveType.QUESTION:
        base += 0.6 if u.asks_question else 0.2
    elif u.move == MoveType.SUMMARIZE:
        base += 1.0 if u.summarizes else 0.3
    elif u.move == MoveType.CONCESSION:
        # concession can reduce "winning" momentum in argument mode
        base -= 0.8 if u.has_concession else 0.2

    # Structure is optional in argument mode; only mildly rewarded
    base += 0.3 if u.is_structured else 0.0
    base += 0.2 * len(u.targets)

    # Evidence helps persuasion, but not as deterministically as in debate
    base += 0.4 if u.cites_evidence else 0.0

    return base


def _score_utterance_debate(u: Utterance, st: DialogueState) -> float:
    """
    Debate scoring: rewards structured adjudication:
    - claims + evidence
    - explicit rebuttals
    - clarifications
    - concessions
    - questions
    - summaries that reflect both sides
    """
    base = 0.0
    if u.move == MoveType.CLAIM:
        base += 1.0
    elif u.move == MoveType.EVIDENCE:
        # evidence is more decisive in debate
        base += 1.8 if u.cites_evidence else 0.4
    elif u.move == MoveType.REBUTTAL:
        # rebuttals matter, but structure matters too
        base += 1.4 + (0.4 if u.is_structured else 0.0)
    elif u.move == MoveType.CLARIFICATION:
        base += 1.0 if u.is_structured else 0.6
    elif u.move == MoveType.CONCESSION:
        base += 1.2 if u.has_concession else 0.3
    elif u.move == MoveType.QUESTION:
        base += 0.9 if u.asks_question else 0.4
    elif u.move == MoveType.SUMMARIZE:
        base += 1.3 if u.summarizes else 0.6

    # Debate mode highly values structure and evidence
    base += 0.6 if u.is_structured else 0.0
    base += 0.5 if u.cites_evidence else 0.0
    base += 0.2 * len(u.targets)

    return base


def score_dialogue(dialogue: DialogueState) -> Dict[str, float]:
    """
    Returns per-speaker scores (toy model).
    """
    scores: Dict[str, float] = {p: 0.0 for p in dialogue.participants}

    for u in dialogue.moves:
        if dialogue.mode == Mode.ARGUMENT:
            delta = _score_utterance_argument(u, dialogue)
        else:
            delta = _score_utterance_debate(u, dialogue)

        scores[u.speaker] += delta

    return scores


# --- Toy dialogue generation -------------------------------------------------

def generate_candidate_moves(speaker: str, opponent: str, mode: Mode) -> List[Utterance]:
    """
    Produces a small menu of plausible utterances.
    The same "personality" can behave differently depending on mode.
    """
    if mode == Mode.ARGUMENT:
        # Argument: more rebuttals, fewer concessions/clarifications.
        return [
            Utterance(speaker, MoveType.CLAIM, f"I assert that {speaker} is right."),
            Utterance(speaker, MoveType.EVIDENCE, f"Evidence supports my claim.", cites_evidence=True),
            Utterance(speaker, MoveType.REBUTTAL, f"That argument from {opponent} fails.", targets=[opponent], is_structured=False),
            Utterance(speaker, MoveType.QUESTION, f"Why would {opponent} think that?", asks_question=True),
            Utterance(speaker, MoveType.SUMMARIZE, f"Therefore, my conclusion stands.", summarizes=True),
            Utterance(speaker, MoveType.CONCESSION, f"Well, some parts may be true, but...", has_concession=True, is_structured=False),
            Utterance(speaker, MoveType.CLARIFICATION, f"Let me be clear—{speaker} wins on the logic.", is_structured=False),
        ]
    else:
        # Debate: more evidence, explicit rebuttal structure, concessions, clarifications.
        return [
            Utterance(speaker, MoveType.CLAIM, f"My position on {opponent}'s topic is: ...", is_structured=True),
            Utterance(speaker, MoveType.EVIDENCE, f"Supporting evidence: ...", cites_evidence=True, is_structured=True),
            Utterance(speaker, MoveType.REBUTTAL, f"In response to {opponent}, point-by-point: ...",
                      targets=[opponent], is_structured=True),
            Utterance(speaker, MoveType.CLARIFICATION, f"To avoid ambiguity, I define X as ...", is_structured=True),
            Utterance(speaker, MoveType.CONCESSION, f"I concede that {opponent} is correct about part Y.", has_concession=True, is_structured=True),
            Utterance(speaker, MoveType.QUESTION, f"Could you specify the assumptions behind your claim?", asks_question=True, is_structured=True),
            Utterance(speaker, MoveType.SUMMARIZE, f"Summary: both sides agree on ..., and differ on ...", summarizes=True, is_structured=True),
        ]


def simulate(topic: str = "Should we adopt AI-assisted learning in schools?",
             participants: Tuple[str, str] = ("A", "B"),
             turns: int = 10,
             seed: int = 7) -> Tuple[DialogueState, DialogueState]:
    """
    Simulates two separate dialogues on the same topic:
    - one in ARGUMENT mode
    - one in DEBATE mode

    Returns (argument_dialogue, debate_dialogue).
    """
    random.seed(seed)

    A, B = participants
    arg_state = DialogueState(mode=Mode.ARGUMENT, topic=topic, participants=[A, B])
    deb_state = DialogueState(mode=Mode.DEBATE, topic=topic, participants=[A, B])

    def step(state: DialogueState, speaker: str, opponent: str):
        menu = generate_candidate_moves(speaker, opponent, state.mode)
        # Mode-specific "selection bias" to make the difference visible
        # Debate selects structured evidence & concessions more often; argument selects rebuttals more often.
        weights = []
        for u in menu:
            w = 1.0
            if state.mode == Mode.ARGUMENT:
                if u.move == MoveType.REBUTTAL:
                    w *= 1.8
                if u.move == MoveType.CONCESSION:
                    w *= 0.5
                if u.move == MoveType.EVIDENCE and u.cites_evidence:
                    w *= 1.2
            else:
                if u.move in (MoveType.EVIDENCE, MoveType.REBUTTAL, MoveType.CLARIFICATION, MoveType.SUMMARIZE):
                    w *= 1.6
                if u.move == MoveType.CONCESSION:
                    w *= 2.0
                if u.move == MoveType.QUESTION:
                    w *= 1.3
                if u.move == MoveType.EVIDENCE and not u.cites_evidence:
                    w *= 0.5
            if u.is_structured:
                w *= 1.1
            if u.has_concession:
                w *= 1.1
            weights.append(w)

        choice = random.choices(menu, weights=weights, k=1)[0]
        state.moves.append(choice)

    for t in range(turns):
        speaker = A if t % 2 == 0 else B
        opponent = B if speaker == A else A
        step(arg_state, speaker, opponent)
        step(deb_state, speaker, opponent)

    return arg_state, deb_state


# --- Reporting ----------------------------------------------------------------

def pretty_print(dialogue: DialogueState, top_k: int = None):
    print(f"\n=== {dialogue.mode.name} on: {dialogue.topic} ===")
    for i, u in enumerate(dialogue.moves, 1):
        targets = f" -> {','.join(u.targets)}" if u.targets else ""
        meta = []
        if u.cites_evidence:
            meta.append("evidence")
        if u.is_structured:
            meta.append("structured")
        if u.has_concession:
            meta.append("concession")
        if u.asks_question:
            meta.append("question")
        if u.summarizes:
            meta.append("summary")
        meta_str = f" [{', '.join(meta)}]" if meta else ""
        print(f"{i:02d}. {u.speaker}: ({u.move.name}) {u.text}{targets}{meta_str}")


def main():
    topic = "Should we adopt AI-assisted learning in schools?"
    arg_dialogue, deb_dialogue = simulate(topic=topic, turns=12, seed=21)

    pretty_print(arg_dialogue)
    arg_scores = score_dialogue(arg_dialogue)
    print("Argument scores:", {k: round(v, 2) for k, v in arg_scores.items()})

    pretty_print(deb_dialogue)
    deb_scores = score_dialogue(deb_dialogue)
    print("Debate scores:", {k: round(v, 2) for k, v in deb_scores.items()})


if __name__ == "__main__":
    main()
