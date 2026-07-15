# meta_contextual_learning_llm.py
# A toy-but-realistic Python implementation of "Meta-contextual Learning":
# An LLM that learns to choose/construct context (the prompt) based on the user's
# intent, task type, and prior conversation state using a meta-controller.
#
# Core idea:
#   1) Observe -> extract latent task signals from the conversation.
#   2) Plan     -> decide what kind of context to build (summaries, constraints,
#                 exemplars, tool notes, formatting rules, etc.).
#   3) Act      -> generate the final response using the constructed context.
#   4) Update   -> store what worked to improve future context selection.
#
# Note: This file uses a stub "LLM" generator so it's runnable without an API.
# Replace LLMStub.generate(...) with your preferred model call.

from __future__ import annotations

import re
import math
import json
import random
from dataclasses import dataclass, asdict
from typing import Dict, List, Tuple, Optional, Any


# ----------------------------
# Utilities
# ----------------------------

def normalize_text(s: str) -> str:
    s = s.strip()
    s = re.sub(r"\s+", " ", s)
    return s

def cosine_sim(a: List[float], b: List[float]) -> float:
    dot = sum(x*y for x, y in zip(a, b))
    na = math.sqrt(sum(x*x for x in a)) + 1e-12
    nb = math.sqrt(sum(x*x for x in b)) + 1e-12
    return dot / (na * nb)

def softmax(logits: List[float], temp: float = 1.0) -> List[float]:
    m = max(logits)
    exps = [math.exp((x - m) / max(temp, 1e-9)) for x in logits]
    s = sum(exps) + 1e-12
    return [e / s for e in exps]

def bag_of_words(text: str, vocab: List[str]) -> List[float]:
    t = text.lower()
    return [float(tok in t) for tok in vocab]


# ----------------------------
# Meta-context components
# ----------------------------

@dataclass
class Turn:
    role: str  # "user" | "assistant" | "system"
    content: str

@dataclass
class ContextPackage:
    name: str
    description: str
    # A template function that builds extra context from current state
    # (represented by simple keyword signals here).
    def build(self, signals: Dict[str, Any], history: List[Turn]) -> str:
        raise NotImplementedError


class SummaryContext(ContextPackage):
    def build(self, signals: Dict[str, Any], history: List[Turn]) -> str:
        # Extract last exchanges; toy heuristic "summary"
        last = [t for t in history[-6:] if t.role in ("user", "assistant")]
        if not last:
            return "Context: (no prior conversation summary available.)"
        # Simple compress: take first sentence of each user/assistant turn
        lines = []
        for t in last:
            first = re.split(r"[.!?]\s", t.content.strip(), maxsplit=1)[0]
            first = first[:140]
            lines.append(f"- {t.role.capitalize()}: {first}")
        return "Meta-Context (Summary):\n" + "\n".join(lines)

class ConstraintContext(ContextPackage):
    def build(self, signals: Dict[str, Any], history: List[Turn]) -> str:
        constraints = []
        if signals.get("wants_code"):
            constraints.append("Provide code with minimal but correct explanations.")
        if signals.get("wants_short"):
            constraints.append("Keep the response concise; use bullets if needed.")
        if signals.get("wants_steps"):
            constraints.append("Use numbered steps.")
        if signals.get("is_formal"):
            constraints.append("Use formal tone and precise language.")
        if not constraints:
            constraints = ["Match the user's intent and remain consistent with prior turns."]
        return "Meta-Context (Constraints):\n- " + "\n- ".join(constraints)

class StyleContext(ContextPackage):
    def build(self, signals: Dict[str, Any], history: List[Turn]) -> str:
        tone = "Neutral"
        if signals.get("wants_romantic"):
            tone = "Warm and inviting"
        if signals.get("wants_technical"):
            tone = "Technical and rigorous"
        if signals.get("wants_creative"):
            tone = "Creative with clear structure"
        if signals.get("wants_json"):
            return f"Meta-Context (Style):\n- Output JSON only.\n- Tone: {tone}."
        return f"Meta-Context (Style):\n- Tone: {tone}.\n- Use clear formatting."

class ExampleContext(ContextPackage):
    def build(self, signals: Dict[str, Any], history: List[Turn]) -> str:
        # A tiny "few-shot" exemplar set assembled from signals.
        # In real systems, these would be retrieved demonstrations.
        if signals.get("task_type") == "summarize":
            return (
                "Meta-Context (Exemplar):\n"
                "Input: [long text]\n"
                "Output: 3-5 bullet summary + 1 key takeaway."
            )
        if signals.get("task_type") == "code":
            return (
                "Meta-Context (Exemplar):\n"
                "Write concise code. Include a quick usage snippet."
            )
        if signals.get("task_type") == "qa":
            return (
                "Meta-Context (Exemplar):\n"
                "Answer directly. If uncertain, state assumptions and ask 1 clarifying question."
            )
        return "Meta-Context (Exemplar):\n- Follow the user's format requirements."

@dataclass
class MetaPolicy:
    """
    A meta-controller that chooses which ContextPackages to include.
    It learns weights based on a lightweight reinforcement-like update.
    """
    packages: List[ContextPackage]
    # persistent preference weights per package
    weights: Dict[str, float]
    # stored "context outcomes" for online improvement
    memory: List[Dict[str, Any]]

    @staticmethod
    def default() -> "MetaPolicy":
        pkgs: List[ContextPackage] = [
            SummaryContext(name="summary", description="Conversation summary"),
            ConstraintContext(name="constraints", description="Task constraints"),
            StyleContext(name="style", description="Tone/format style"),
            ExampleContext(name="exemplars", description="Few-shot guidance"),
        ]
        weights = {p.name: 0.0 for p in pkgs}
        return MetaPolicy(packages=pkgs, weights=weights, memory=[])

    def extract_signals(self, conversation: List[Turn]) -> Dict[str, Any]:
        """
        Very lightweight intent inference.
        Replace with a trained classifier in real deployments.
        """
        text = " ".join(t.content for t in conversation if t.role == "user").lower()
        signals: Dict[str, Any] = {}

        signals["wants_code"] = bool(re.search(r"\bpython\b|\bcode\b|\bimplement\b|\bfunction\b|\bclass\b", text))
        signals["wants_short"] = bool(re.search(r"\bbrief\b|\bshort\b|\bno fluff\b|\bconcise\b", text))
        signals["wants_steps"] = bool(re.search(r"\bsteps?\b|\bhow to\b|\bprocedure\b", text))
        signals["is_formal"] = bool(re.search(r"\bformally\b|\bin a formal\b|\btherefore\b", text))
        signals["wants_romantic"] = bool(re.search(r"\bro(n|m)ance\b|\bliam\b|\bsweet\b|\binvite\b", text))
        signals["wants_technical"] = bool(re.search(r"\btechnical\b|\bmathematical\b|\bderivation\b|\bproof\b", text))
        signals["wants_creative"] = bool(re.search(r"\bcreative\b|\bstory\b|\bworld\b|\bscene\b", text))
        signals["wants_json"] = bool(re.search(r"\bjson\b|\byou should output\b.*\bjson\b", text))

        if "summarize" in text or "summary" in text:
            signals["task_type"] = "summarize"
        elif signals["wants_code"]:
            signals["task_type"] = "code"
        else:
            # crude QA detection
            signals["task_type"] = "qa" if re.search(r"\bhow\b|\bwhat\b|\bwhy\b|\bwho\b", text) else "general"
        signals["recent_len"] = len(conversation)

        return signals

    def choose_packages(self, signals: Dict[str, Any], k: int = 3) -> List[ContextPackage]:
        """
        Choose top-k packages using a learned preference over signal embeddings.
        Here we approximate embeddings via simple keyword-bags to keep it runnable.
        """
        # Build a tiny vocab for a "pseudo embedding" to drive preferences.
        vocab = ["summary", "constraint", "tone", "style", "code", "json", "steps", "exemplar", "how", "why"]
        convo_text = signals.get("task_type", "") + " " + " ".join(map(str, signals.values()))
        pseudo_embed = bag_of_words(convo_text, vocab)

        # Each package gets a heuristic "package embedding"
        pkg_embeds: Dict[str, List[float]] = {}
        for p in self.packages:
            # encode package name into vocab bag for similarity
            pkg_embeds[p.name] = bag_of_words(p.name, vocab)

        # logits = preference_weight + similarity
        logits = []
        for p in self.packages:
            w = self.weights.get(p.name, 0.0)
            sim = cosine_sim(pseudo_embed, pkg_embeds[p.name])
            # add a small bias from task type to encourage diversity
            task = signals.get("task_type")
            bonus = 0.0
            if task == "code" and p.name == "constraints":
                bonus = 0.25
            if task in ("qa", "general") and p.name == "style":
                bonus = 0.15
            if p.name == "summary":
                bonus = 0.1
            logits.append(w + sim + bonus)

        probs = softmax(logits, temp=1.0)
        # Sample without replacement-ish: do a ranked sample
        idxs = list(range(len(self.packages)))
        chosen = []
        for _ in range(min(k, len(idxs))):
            i = random.choices(idxs, weights=[probs[j] for j in idxs], k=1)[0]
            chosen.append(self.packages[i])
            idxs.remove(i)
        return chosen

    def build_context(self, conversation: List[Turn], k: int = 3) -> Tuple[List[ContextPackage], str]:
        signals = self.extract_signals(conversation)
        chosen = self.choose_packages(signals, k=k)
        pieces = []
        for p in chosen:
            pieces.append(p.build(signals, conversation))
        meta_context = "\n\n".join(pieces)
        return chosen, meta_context

    def update(self, chosen: List[ContextPackage], reward: float, lr: float = 0.15) -> None:
        """
        Online preference update:
          weights[p] += lr * reward
        For real systems, you'd do credit assignment (e.g., per action).
        """
        for p in chosen:
            self.weights[p.name] = self.weights.get(p.name, 0.0) + lr * reward
        self.memory.append({"chosen": [p.name for p in chosen], "reward": reward})


# ----------------------------
# LLM stub + Response loop
# ----------------------------

class LLMStub:
    """
    A deterministic-ish "LLM" placeholder. Replace with real model generation.
    """
    def __init__(self, seed: int = 0):
        self.rng = random.Random(seed)

    def generate(self, system_prompt: str, user_prompt: str, meta_context: str) -> str:
        # Simple behavior: echo intent and show structured response.
        # This is purely for demonstration that the pipeline works.
        u = normalize_text(user_prompt)
        # Heuristic output style
        if "json" in u.lower():
            return json.dumps({
                "answer": "Here is a JSON-formatted response (stub).",
                "meta_context_used": True,
                "user_intent": "detected (toy)"
            }, indent=2)

        if any(x in u.lower() for x in ["step", "how to"]):
            return (
                f"{u}\n\n"
                "1) Identify the task.\n"
                "2) Choose meta-context packages.\n"
                "3) Generate the final answer using the assembled context."
            )

        # default: short answer + mention meta-context
        return (
            f"Answer (stub) to: {u}\n\n"
            f"[Meta-context incorporated]\n"
            f"{meta_context[:800]}{'...' if len(meta_context) > 800 else ''}"
        )


@dataclass
class MetaContextualLearner:
    policy: MetaPolicy
    llm: LLMStub
    system_prompt: str = (
        "You are an LLM with meta-contextual learning. "
        "You must construct the best response using the provided meta-context. "
        "No magic—just context assembly and reasoning."
    )

    def respond(
        self,
        conversation: List[Turn],
        user_query: str,
        k: int = 3,
        reward: Optional[float] = None
    ) -> Dict[str, Any]:
        """
        Returns:
          - final_response
          - meta_context
          - chosen_packages
          - updated_weights (if reward provided)
        """
        user_turn = Turn(role="user", content=user_query)
        full_convo = conversation + [user_turn]

        chosen, meta_context = self.policy.build_context(full_convo, k=k)

        # Generate response (stub)
        resp = self.llm.generate(
            system_prompt=self.system_prompt,
            user_prompt=user_query,
            meta_context=meta_context
        )

        out = {
            "final_response": resp,
            "meta_context": meta_context,
            "chosen_packages": [p.name for p in chosen],
            "signals": self.policy.extract_signals(full_convo),
            "weights_before": dict(self.policy.weights),
        }

        # Optional online learning signal
        if reward is not None:
            self.policy.update(chosen, reward=reward)
            out["reward"] = reward
            out["weights_after"] = dict(self.policy.weights)

        return out


# ----------------------------
# Example usage
# ----------------------------

def demo():
    learner = MetaContextualLearner(policy=MetaPolicy.default(), llm=LLMStub(seed=42))
    conversation: List[Turn] = [
        Turn(role="assistant", content="Sure. What would you like to do next?"),
    ]

    queries = [
        "Give a concise summary of the conversation and output JSON.",
        "How to implement a meta-contextual learning loop in Python?",
        "Write code steps with technical tone and constraints."
    ]

    for i, q in enumerate(queries, start=1):
        # Reward toy signal: pretend we liked the 2nd attempt more
        reward = 1.0 if i == 2 else (0.3 if i == 1 else 0.6)

        result = learner.respond(conversation, q, k=3, reward=reward)
        print("\n" + "="*80)
        print(f"Query {i}: {q}")
        print("Chosen packages:", result["chosen_packages"])
        print("Response:\n", result["final_response"])
        print("Reward:", reward)
        print("Weights (after):")
        if "weights_after" in result:
            print(result["weights_after"])

        # Update conversation with assistant response for subsequent turns
        conversation.append(Turn(role="user", content=q))
        conversation.append(Turn(role="assistant", content=result["final_response"]))


if __name__ == "__main__":
    demo()
