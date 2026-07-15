"""
many_documents_text_styles.py

Concept:
- Generate MANY documents.
- Each document contains ONLY text.
- Text is produced using many different "styles, methods and intents".
- The system mixes:
  - styles (tone/voice/structure)
  - intents (explain, persuade, summarize, debate, narrate, instruct, etc.)
  - methods (rewrite, constrain, remix, blend, expand, compress)
- Output is deterministic if you set a seed.

This is game-design-friendly: you can treat each document as a "content entity"
with metadata representing the hyper-dimensional intent/style vector.
"""

from __future__ import annotations

import random
import re
import textwrap
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Tuple


# -----------------------------
# Core configuration + metadata
# -----------------------------

@dataclass(frozen=True)
class DocSpec:
    doc_id: int
    style_id: str
    intent_id: str
    method_id: str
    length_id: str
    seed: int


STYLES: Dict[str, Dict[str, object]] = {
    "academic": {
        "register": "formal",
        "sentence_prefixes": ["Therefore", "Moreover", "Consequently", "However", "In summary"],
        "connectors": ["Furthermore", "Additionally", "Nevertheless", "Hence", "Thus"],
        "constraints": ["no slang", "precise terms", "logical flow"],
    },
    "newsletter": {
        "register": "friendly",
        "sentence_prefixes": ["Quick note:", "Today’s theme:", "Here’s the gist:", "Small win:"],
        "connectors": ["and", "also", "so", "because", "plus"],
        "constraints": ["short paragraphs", "clear headings", "bullet-friendly"],
    },
    "noir": {
        "register": "moody",
        "sentence_prefixes": ["I remember", "The night", "Somewhere", "That’s when", "Truth was"],
        "connectors": ["but", "still", "because", "and", "until"],
        "constraints": ["sensory imagery", "short punchy lines", "metaphor-heavy"],
    },
    "mythic": {
        "register": "ritualistic",
        "sentence_prefixes": ["Hear this", "By the old rule", "Mark the omen", "Let it be known"],
        "connectors": ["therefore", "as", "so that", "lest", "within"],
        "constraints": ["refrains", "epithets", "symbolic language"],
    },
    "technical": {
        "register": "engineering",
        "sentence_prefixes": ["Assume", "Given", "In practice", "Observe", "We model"],
        "connectors": ["as a result", "so", "because", "in order to", "thereby"],
        "constraints": ["definitions", "procedural phrasing", "structured lists"],
    },
    "poetic": {
        "register": "lyrical",
        "sentence_prefixes": ["Breath of", "Between", "Where", "I hold", "The way"],
        "connectors": ["and", "yet", "as", "like", "until"],
        "constraints": ["varied rhythm", "metaphor", "line breaks"],
    },
    "legalistic": {
        "register": "formal legal",
        "sentence_prefixes": ["Pursuant to", "It is hereby", "The parties agree that", "Notwithstanding"],
        "connectors": ["provided that", "subject to", "therein", "hereby", "unless"],
        "constraints": ["enumerations", "clauses", "definitions"],
    },
    "coach": {
        "register": "motivational",
        "sentence_prefixes": ["First", "Listen", "Here’s the play", "Remember", "Do this next"],
        "connectors": ["because", "so", "and", "therefore", "next"],
        "constraints": ["direct commands", "encouragement", "action steps"],
    },
}

INTENTS: Dict[str, Dict[str, object]] = {
    "explain": {"targets": ["concept", "mechanism", "why"], "form": "expository"},
    "summarize": {"targets": ["main points"], "form": "compact"},
    "persuade": {"targets": ["decision", "belief"], "form": "argumentative"},
    "instruct": {"targets": ["steps", "procedure"], "form": "imperative"},
    "debate": {"targets": ["pros/cons"], "form": "balanced counterpoints"},
    "narrate": {"targets": ["story beats"], "form": "sequence"},
    "criticize": {"targets": ["flaws", "limitations"], "form": "review"},
    "celebrate": {"targets": ["wins", "gratitude"], "form": "uplifting"},
    "compare": {"targets": ["differences"], "form": "contrastive"},
    "forecast": {"targets": ["future scenarios"], "form": "speculative"},
}

METHODS: Dict[str, Callable[..., str]] = {}


def method_register(name: str):
    def deco(fn: Callable[..., str]):
        METHODS[name] = fn
        return fn
    return deco


# -----------------------------
# Text primitives
# -----------------------------

TOPICS = [
    "attention", "trade-offs", "learning loops", "time management", "risk", "team dynamics",
    "systems thinking", "communication", "creativity", "planning", "memory", "focus",
    "cooperation", "decision latency", "quality assurance", "iteration", "fairness",
    "constraint solving", "tradecraft", "clarity", "momentum", "reflection"
]

ENTITIES = {
    "explain": ["how", "why", "mechanism", "intuition", "assumptions", "trade-offs"],
    "summarize": ["core idea", "high-level", "key points", "takeaway", "essentials"],
    "persuade": ["reason", "evidence", "benefit", "cost", "timing", "shared goal"],
    "instruct": ["steps", "procedure", "checkpoints", "failure modes", "success criteria"],
    "debate": ["counterargument", "boundary", "evidence", "limitations", "rebuttal"],
    "narrate": ["scene", "turn", "choice", "consequence", "reveal", "aftermath"],
    "criticize": ["critique", "risk", "weakness", "gap", "missed opportunity"],
    "celebrate": ["thanks", "progress", "impact", "recognition", "moment"],
    "compare": ["contrast", "difference", "criteria", "outcomes"],
    "forecast": ["scenario", "trend", "uncertainty", "projection", "next steps"],
}


def pick_topic(rng: random.Random) -> str:
    return rng.choice(TOPICS)


def wrap_paragraphs(text: str, width: int) -> str:
    paras = [p.strip() for p in text.split("\n\n") if p.strip()]
    wrapped = []
    for p in paras:
        lines = []
        for line in p.splitlines():
            line = line.strip()
            if not line:
                continue
            lines.append("\n".join(textwrap.fill(line, width=width).splitlines()))
        wrapped.append("\n".join(lines))
    return "\n\n".join(wrapped)


def normalize_spaces(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def sentence_case(s: str) -> str:
    s = s.strip()
    if not s:
        return s
    return s[0].upper() + s[1:]


def join_bullets(items: List[str]) -> str:
    return "\n".join([f"- {i}" for i in items])


# -----------------------------
# Style-aware generators
# -----------------------------

def apply_style_header(rng: random.Random, style_id: str, intent_id: str, topic: str) -> str:
    style = STYLES[style_id]
    form = INTENTS[intent_id]["form"]

    if style_id == "newsletter":
        return f"{sentence_case(intent_id)}: {topic}\n" + "=" * min(28, len(topic) + 12)
    if style_id == "technical":
        return f"{form.upper()} REPORT — {topic}\n" + "-" * min(32, len(topic) + 18)
    if style_id == "legalistic":
        return f"MEMORANDUM OF {intent_id.upper()} — {topic}\n" + "-" * min(34, len(topic) + 18)
    if style_id == "noir":
        return f"{topic}. {rng.choice(['No promises.', 'No mercy.', 'No lies.'])}"
    if style_id == "mythic":
        return f"{rng.choice(['Hear this', 'Mark the omen', 'Let it be known'])}: {topic}"
    if style_id == "poetic":
        return f"{rng.choice(['Where', 'Between', 'Breath of'])} {topic}"
    if style_id == "coach":
        return f"PLAYBOOK — {topic}"
    return f"{intent_id.title()} — {topic}"


def style_sentence_prefix(style_id: str, rng: random.Random) -> str:
    return rng.choice(STYLES[style_id]["sentence_prefixes"])


def style_connectors(style_id: str, rng: random.Random) -> List[str]:
    # connectors used to link ideas inside sentences
    return rng.sample(STYLES[style_id]["connectors"], k=min(3, len(STYLES[style_id]["connectors"])))


# -----------------------------
# Methods (many different "ways" to author text)
# -----------------------------

@method_register("straight")
def method_straight(rng: random.Random, style_id: str, intent_id: str, topic: str, length: int) -> str:
    # Balanced composition: short paragraphs and coherent flow.
    anchors = ENTITIES[intent_id] if intent_id in ENTITIES else [intent_id]
    connectors = style_connectors(style_id, rng)

    p1 = f"{style_sentence_prefix(style_id, rng)}, {topic} matters {rng.choice(['because it shapes outcomes', 'when constraints tighten', 'to reduce confusion'])}. " \
         f"It helps you {rng.choice(anchors)} {rng.choice(['with clarity', 'with fewer regrets', 'under uncertainty'])}."

    p2 = f"{connectors[0]}, focus on the most influential lever first: define the goal, then choose the simplest method that still works. " \
         f"{connectors[1]} you refine: test, observe, and adjust."

    p3 = f"Finally, accept the trade-off. Every decision is a wager on what you value most—time, quality, or risk. " \
         f"{connectors[2]}, keep it moving."

    text = "\n\n".join([p1, p2, p3])
    return text[: max(120, length * 20)]


@method_register("bullet_dense")
def method_bullet_dense(rng: random.Random, style_id: str, intent_id: str, topic: str, length: int) -> str:
    # Dense bullet composition.
    bullets = [
        f"State the intent behind {topic} in one sentence",
        f"List assumptions and how they might fail",
        f"Pick a measurable signal to track progress",
        f"Define a rollback or fallback condition",
        f"Review results and rewrite the plan in plain language",
    ]
    if intent_id == "persuade":
        bullets = [
            f"Name the cost of inaction related to {topic}",
            f"Show evidence or a concrete example",
            f"Address the strongest counterargument",
            f"Propose a low-risk next step",
            f"Clarify what success looks like",
        ]
    if intent_id == "instruct":
        bullets = [
            "Prepare inputs and define constraints",
            "Execute step 1, then verify expectations",
            "Execute step 2, then check failure modes",
            "Tune parameters with feedback",
            "Document results and repeat",
        ]
    text = f"{apply_style_header(rng, style_id, intent_id, topic)}\n\n{join_bullets(bullets)}"
    return text[: max(120, length * 16)]


@method_register("remix_variants")
def method_remix_variants(rng: random.Random, style_id: str, intent_id: str, topic: str, length: int) -> str:
    # Produce "variants" of the same idea using different phrasing.
    # This simulates "many methods" without external models.
    core = [
        f"{topic} is a lever: move it, and behavior changes.",
        f"Treat {topic} as a feedback system rather than a belief.",
        f"{topic} improves when you reduce ambiguity and iterate quickly.",
        f"The real win is alignment: intention, action, and measurement match.",
    ]
    # Remix ordering.
    rng.shuffle(core)

    if intent_id == "compare":
        core = [
            f"{topic} favors speed when uncertainty is high.",
            f"{topic} favors rigor when costs of error are severe.",
            f"Both can be correct; the difference is the risk budget.",
            f"Choose according to what you can afford to be wrong about.",
        ]
    elif intent_id == "summarize":
        core = [
            f"Core: {topic} is best managed via iteration.",
            f"Method: define signals, run small tests, revise quickly.",
            f"Takeaway: reduce ambiguity before scaling effort.",
        ]

    # Make it texty with some style prefixes.
    paragraphs = []
    for i, c in enumerate(core[: max(3, min(5, length // 6 + 2))], start=1):
        prefix = style_sentence_prefix(style_id, rng) if i % 2 == 0 else ""
        line = f"{prefix + ' ' if prefix else ''}{c}"
        paragraphs.append(line.strip())

    return "\n\n".join(paragraphs)[: max(120, length * 20)]


@method_register("constraint_compress")
def method_constraint_compress(rng: random.Random, style_id: str, intent_id: str, topic: str, length: int) -> str:
    # Create short constrained lines (anti-bloat).
    max_lines = max(4, min(10, length // 6 + 4))
    constraints = [
        f"Keep {topic} in the first clause.",
        "Use one verb per sentence.",
        "Avoid adjectives without measurement.",
        "Prefer nouns + verbs over vague metaphors.",
        "End with a decision rule.",
    ]
    # If the style is poetic, relax measurement constraint slightly.
    if style_id == "poetic" or style_id == "mythic":
        constraints[2] = "Use imagery sparingly, but with purpose."

    lines = []
    for i in range(max_lines):
        rule = constraints[i % len(constraints)]
        lead = style_sentence_prefix(style_id, rng) if (i % 3 == 0) else ""
        tail = rng.choice([
            f"so you can act now.",
            f"so errors get smaller each cycle.",
            f"so the system converges.",
            f"so you learn faster than you drift.",
        ])
        lines.append(f"{(lead + ' ') if lead else ''}{rule} {tail}")
    header = apply_style_header(rng, style_id, intent_id, topic)
    return (header + "\n\n" + "\n".join(lines))[: max(140, length * 14)]


@method_register("narrative_scene")
def method_narrative_scene(rng: random.Random, style_id: str, intent_id: str, topic: str, length: int) -> str:
    # Narrative beats with choices and consequences.
    beats = [
        ("Scene opens", f"{style_sentence_prefix(style_id, rng)}: {topic} enters the room like a problem wearing a friendly face."),
        ("Choice", f"Then comes the choice—optimize too early, or wait for signal. In either case, you pay a price."),
        ("Turn", f"Midway, you notice the mismatch: your intention and your measurement disagree."),
        ("Consequence", f"So the next action becomes disciplined: small tests, fast feedback, honest revisions."),
        ("Aftermath", f"And when it finally clicks, it’s not magic—it’s coherence."),
    ]

    if intent_id == "criticize":
        beats = [
            ("Setup", f"{style_sentence_prefix(style_id, rng)}: everyone talks about {topic}, but nobody defines what “good” means."),
            ("Failure", f"Next, the plan ignores failure modes; surprises arrive wearing new names."),
            ("Cost", f"Then the timeline breaks, and you discover too late what was traded away."),
            ("Verdict", f"Bottom line: tighten assumptions, add signals, and stop confusing motion with progress."),
        ]
    if intent_id == "celebrate":
        beats = [
            ("Rising", f"{style_sentence_prefix(style_id, rng)}: {topic} improved—quietly, reliably, unmistakably."),
            ("Moment", f"You noticed the pattern repeating, the way effort turns into outcome."),
            ("Thanks", f"Credit goes to the method, not the luck. You chose patience and kept showing up."),
            ("Future", f"Now you can scale what works without breaking the parts that got you here."),
        ]

    # Compose with optional poetic line breaks.
    para = []
    for title, sentence in beats:
        if style_id in {"poetic", "mythic", "noir"}:
            para.append(f"{title}\n{sentence}")
        else:
            para.append(sentence)
        if len("\n\n".join(para)) > max(120, length * 22):
            break

    header = apply_style_header(rng, style_id, intent_id, topic)
    return (header + "\n\n" + "\n\n".join(para))[: max(160, length * 24)]


# Collect method ids
METHOD_IDS = list(METHODS.keys())


# -----------------------------
# Document generator
# -----------------------------

LENGTHS = {
    "short": (5, 9),     # word-ish units (we map to chars via length heuristics)
    "medium": (10, 16),
    "long": (17, 26),
}


def generate_document(rng: random.Random, doc_id: int, spec: Optional[DocSpec] = None) -> Tuple[str, DocSpec]:
    # Choose spec if not provided
    style_id = spec.style_id if spec else rng.choice(list(STYLES.keys()))
    intent_id = spec.intent_id if spec else rng.choice(list(INTENTS.keys()))
    method_id = spec.method_id if spec else rng.choice(METHOD_IDS)
    length_id = spec.length_id if spec else rng.choice(list(LENGTHS.keys()))
    seed = spec.seed if spec else rng.randint(1, 10**9)

    # Re-seed for stable per-doc generation
    local_rng = random.Random(seed)

    topic = pick_topic(local_rng)
    # approximate length factor
    lo, hi = LENGTHS[length_id]
    length_factor = local_rng.randint(lo, hi)

    generator = METHODS[method_id]
    content = generator(local_rng, style_id, intent_id, topic, length_factor)

    # Optional finishing touches: remove weird double spaces.
    content = normalize_spaces(content.replace(" \n", "\n"))
    content = content.strip()

    final_spec = DocSpec(
        doc_id=doc_id,
        style_id=style_id,
        intent_id=intent_id,
        method_id=method_id,
        length_id=length_id,
        seed=seed,
    )
    return content, final_spec


def many_documents(
    n: int = 12,
    base_seed: int = 42,
    width: int = 88,
    include_metadata_in_text: bool = True,
) -> List[str]:
    rng = random.Random(base_seed)
    docs: List[str] = []

    for i in range(n):
        content, spec = generate_document(rng, doc_id=i)
        if include_metadata_in_text:
            # Still "only text" — metadata is text.
            meta = f"[doc={spec.doc_id} style={spec.style_id} intent={spec.intent_id} method={spec.method_id} length={spec.length_id} seed={spec.seed}]"
            content = meta + "\n" + content

        docs.append(wrap_paragraphs(content, width=width))

    return docs


# -----------------------------
# CLI / demo
# -----------------------------

if __name__ == "__main__":
    # Generate and print a set of documents
    documents = many_documents(n=10, base_seed=7, include_metadata_in_text=True)

    # Print separator between documents
    for idx, doc in enumerate(documents, start=1):
        print(f"\n\n{'#' * 90}\nDOCUMENT {idx}\n{'#' * 90}\n")
        print(doc)
