# quantum_timeline_llm.py
"""
Concept: An LLM "doing" over timelines of code it has made/generated.

This file implements a simulation of a model that:
- Generates code proposals (actions) with uncertainty.
- Branches across a timeline tree (time-travel / multiverse style).
- Evaluates each branch using deterministic + "LLM-like" scorers.
- Recombines branches via a quantum-like amplitude update.
- Tracks provenance: which code was generated in which timeline.

No external deps; pure Python.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any
import math
import random
import textwrap
import hashlib
import copy
import time


# -----------------------------
# Utilities
# -----------------------------

def stable_hash(s: str) -> int:
    h = hashlib.sha256(s.encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big", signed=False)


def clamp(x: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, x))


def softmax(xs: List[float], tau: float = 1.0) -> List[float]:
    # numerical stable
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp((x - m) / max(1e-9, tau)) for x in xs]
    z = sum(exps) + 1e-12
    return [e / z for e in exps]


# -----------------------------
# "Quantum-ish" amplitude model
# -----------------------------

@dataclass
class QuantumState:
    """
    A minimal amplitude/weight abstraction:
    - amplitude is complex-valued conceptually, but we store magnitude as weight
    - we still keep a phase for flavor/provenance mixing
    """
    weight: float = 1.0
    phase: float = 0.0  # radians

    def normalize_with(self, others: List["QuantumState"]) -> List["QuantumState"]:
        # Normalize weights to sum to 1 (like probabilities)
        ws = [o.weight for o in others]
        s = sum(ws) + 1e-12
        out = []
        for o in others:
            out.append(QuantumState(weight=o.weight / s, phase=o.phase))
        return out

    def combine(self, other: "QuantumState") -> "QuantumState":
        # Toy recombination: weights add, phases partially cancel
        # This is intentionally game-design flavored, not physics-accurate.
        # "Interference" effect via cosine of phase difference.
        w = self.weight + other.weight
        phase_diff = other.phase - self.phase
        interference = 0.5 + 0.5 * math.cos(phase_diff)
        return QuantumState(weight=max(1e-9, w * interference), phase=(self.phase + other.phase) * 0.5)


# -----------------------------
# Timeline Branching Structures
# -----------------------------

@dataclass
class CodeArtifact:
    """
    Represents code produced at some step within some timeline branch.
    """
    content: str
    created_by: str  # e.g. "LLM"
    prompt: str
    step_id: int
    artifact_id: str = field(init=False)

    def __post_init__(self):
        key = f"{self.created_by}|{self.prompt}|{self.step_id}|{self.content}"
        self.artifact_id = hex(stable_hash(key))


@dataclass
class TimelineEvent:
    """
    An event within a branch: create or modify code artifacts, or propose actions.
    """
    t: int  # discrete "time"
    description: str
    action_type: str  # "generate" | "modify" | "evaluate" | "recombine"
    artifact: Optional[CodeArtifact] = None
    meta: Dict[str, Any] = field(default_factory=dict)


@dataclass
class TimelineNode:
    """
    A node in the timeline tree:
    - state: current "codebase" snapshot (string for simplicity)
    - history: events leading here
    - quantum: amplitude/weight/phase for probabilistic branching & recombination
    """
    node_id: str
    depth: int
    state: str
    history: List[TimelineEvent]
    quantum: QuantumState
    parent_id: Optional[str] = None


# -----------------------------
# "LLM" Proposal Engine (Simulated)
# -----------------------------

class TimelineLLMSimulator:
    """
    Simulates an LLM that operates across timelines:
    - Each generation step proposes multiple code continuations.
    - Branches evaluated by scorers (style, correctness proxy, runtime proxy).
    - Recombines branches by amplitude-weighting.
    """

    def __init__(
        self,
        seed: int = 1337,
        beam_width: int = 3,
        max_depth: int = 6,
        branch_factor: int = 3,
        recombination_topk: int = 2,
    ):
        self.rng = random.Random(seed)
        self.beam_width = beam_width
        self.max_depth = max_depth
        self.branch_factor = branch_factor
        self.recombination_topk = recombination_topk

    # --------- Scorers (Game-design proxies) ---------

    def score_code(self, code: str, target_spec: str) -> Dict[str, float]:
        """
        Returns multiple components; final score is weighted sum.
        For demo: use heuristics, string overlap, and "complexity" penalty.
        """
        # "Correctness proxy": token overlap between spec and code
        spec_tokens = set(target_spec.replace("\n", " ").split())
        code_tokens = set(code.replace("\n", " ").split())
        overlap = len(spec_tokens & code_tokens)
        overlap_norm = overlap / (len(spec_tokens) + 1e-9)

        # "Style proxy": indentation + presence of functions
        style = 0.0
        if "def " in code:
            style += 0.35
        if "\n    " in code or "\n\t" in code:
            style += 0.25
        # reward bounded length
        length_penalty = clamp(len(code) / 2000.0, 0.0, 2.0)  # higher is worse

        # "Runtime proxy": penalize overly long loops (heuristic)
        runtime = 1.0
        if "for " in code:
            runtime -= min(0.5, 0.05 * code.count("for "))
        if "while " in code:
            runtime -= 0.15 * code.count("while ")

        runtime = max(0.0, runtime)

        # "Provenance coherence proxy": includes a stable marker of timeline step
        coherence = 0.1 if "timeline" in code.lower() else 0.0
        coherence += 0.1 if "artifact" in code.lower() else 0.0

        return {
            "overlap": overlap_norm,
            "style": clamp(style, 0.0, 1.0),
            "runtime": clamp(runtime, 0.0, 1.0),
            "coherence": clamp(coherence, 0.0, 1.0),
            "length_penalty": length_penalty,
        }

    def aggregate_score(self, parts: Dict[str, float]) -> float:
        # Weighted sum; tune for game feel
        return (
            3.5 * parts["overlap"]
            + 1.2 * parts["style"]
            + 1.5 * parts["runtime"]
            + 1.0 * parts["coherence"]
            - 1.1 * parts["length_penalty"]
        )

    # --------- Code Generation Proposals (Toy) ---------

    def propose_code(self, current_code: str, prompt: str, t: int, branch_idx: int) -> str:
        """
        Generates a "continuation" string by applying templated transformations.
        This is not an actual LLM—just a faithful structure to model branching timelines.
        """
        # Variation knobs
        mode = branch_idx % 3
        spice = self.rng.random()

        # Ensure we keep some continuity
        header = f"# timeline_step={t} branch={branch_idx} prompt_hash={hex(stable_hash(prompt))}\n"
        if "def main" in current_code:
            base = current_code
        else:
            base = current_code + "\n\n" + "def main():\n    pass\n"

        if mode == 0:
            # Insert a helper function
            addition = textwrap.dedent(
                f"""
                def timeline_transform(code: str) -> str:
                    # "quantum-like" transformation: add small deterministic perturbations
                    seed = {stable_hash(prompt) % 9973} + {t} * 17 + {branch_idx} * 31
                    # simple reversible-ish edit
                    if len(code) > 5 and (seed % 2 == 0):
                        return code[:5] + "timeline_" + code[5:]
                    return code + "\\n# edited by branch {branch_idx} (spice={spice:.3f})"
                """
            )
        elif mode == 1:
            # Add scoring stub
            addition = textwrap.dedent(
                f"""
                def score_artifact(artifact: str, spec: str) -> float:
                    # Proxy scoring for branch selection
                    spec_tokens = set(spec.replace("\\n"," ").split())
                    code_tokens = set(artifact.replace("\\n"," ").split())
                    overlap = len(spec_tokens & code_tokens)
                    overlap_norm = overlap / (len(spec_tokens) + 1e-9)
                    # bounded complexity penalty
                    penalty = min(2.0, len(artifact) / 2000.0)
                    return 3.5*overlap_norm - 1.1*penalty
                """
            )
        else:
            # Add recombination stub
            addition = textwrap.dedent(
                f"""
                def recombine(base: str, other: str) -> str:
                    # Toy recombination:
                    # keep the longer shared prefix and merge comments
                    i = 0
                    while i < min(len(base), len(other)) and base[i] == other[i]:
                        i += 1
                    shared = base[:i]
                    merged = shared + "\\n# recombined (branch={branch_idx})\\n" + other[i:]
                    return merged
                """
            )

        # Minimal "state evolution": append header + addition
        # In a real system, code would be more structured (AST), but we keep it string-based.
        return base + "\n\n" + header + addition

    # --------- Timeline Step ---------

    def step(self, node: TimelineNode, prompt: str, target_spec: str) -> List[TimelineNode]:
        """
        From a node, branch into multiple proposed next states, evaluate, and assign quantum weights.
        """
        children: List[TimelineNode] = []
        for b in range(self.branch_factor):
            t = node.depth + 1
            new_code = self.propose_code(node.state, prompt, t, b)

            parts = self.score_code(new_code, target_spec)
            score = self.aggregate_score(parts)

            # Convert score into an amplitude-like weight:
            # Use temperature to keep diversity.
            # weight ∝ exp(score / tau)
            tau = 1.5
            w = math.exp(score / tau)

            phase = (stable_hash(new_code + str(t)) % 1000) / 1000.0 * 2.0 * math.pi

            artifact = CodeArtifact(
                content=new_code,
                created_by="LLM[timeline]",
                prompt=prompt,
                step_id=t,
            )

            event = TimelineEvent(
                t=t,
                description=f"Generated branch proposal (b={b})",
                action_type="generate",
                artifact=artifact,
                meta={**parts, "score": score, "branch_idx": b},
            )

            child_id = hex(stable_hash(artifact.artifact_id + "|" + str(t) + "|" + str(node.node_id)))
            child = TimelineNode(
                node_id=child_id,
                depth=t,
                state=new_code,
                history=node.history + [event],
                quantum=QuantumState(weight=w, phase=phase),
                parent_id=node.node_id,
            )
            children.append(child)

        # Normalize weights among children (local normalization)
        normed = node.quantum.normalize_with([c.quantum for c in children]) if children else []
        if normed:
            for c, qs in zip(children, normed):
                c.quantum = qs

        return children

    # --------- Recombination / Beam Selection ---------

    def recombine_and_select(self, nodes: List[TimelineNode]) -> List[TimelineNode]:
        """
        Recombine top candidates and keep a beam.
        Recombination is simulated as:
        - pick top-k by weight
        - create one or more merged nodes
        """
        if not nodes:
            return []

        # Sort by quantum weight descending
        nodes_sorted = sorted(nodes, key=lambda n: n.quantum.weight, reverse=True)
        topk = nodes_sorted[: max(1, self.recombination_topk)]

        # Keep beam candidates directly as well
        keep = nodes_sorted[: self.beam_width]

        # Produce optional recombined nodes
        recombined: List[TimelineNode] = []
        if len(topk) >= 2:
            a, b = topk[0], topk[1]
            merged_code = self._merge_codes(a.state, b.state)

            t = max(a.depth, b.depth)
            parts = self.score_code(merged_code, target_spec=self._last_target_spec)
            score = self.aggregate_score(parts)
            w = math.exp(score / 1.5)
            phase = (stable_hash(merged_code) % 1000) / 1000.0 * 2.0 * math.pi

            artifact = CodeArtifact(
                content=merged_code,
                created_by="LLM[timeline:recombine]",
                prompt=self._last_prompt,
                step_id=t,
            )
            ev = TimelineEvent(
                t=t,
                description="Recombined two high-amplitude branches",
                action_type="recombine",
                artifact=artifact,
                meta={**parts, "score": score},
            )

            node_id = hex(stable_hash(a.node_id + "|" + b.node_id + "|" + str(t)))
            # Merge histories by choosing the higher-weight parent history + append recombination
            base_hist = (a.history if a.quantum.weight >= b.quantum.weight else b.history)
            recombined.append(
                TimelineNode(
                    node_id=node_id,
                    depth=t,
                    state=merged_code,
                    history=base_hist + [ev],
                    quantum=QuantumState(weight=w, phase=phase),
                    parent_id=None,
                )
            )

        all_nodes = keep + recombined
        # Final normalize (so beam behaves like probabilities)
        s = sum(n.quantum.weight for n in all_nodes) + 1e-12
        for n in all_nodes:
            n.quantum.weight /= s

        # Beam select by weight
        all_nodes_sorted = sorted(all_nodes, key=lambda n: n.quantum.weight, reverse=True)
        return all_nodes_sorted[: self.beam_width]

    def _merge_codes(self, code_a: str, code_b: str) -> str:
        """
        Toy merge: keep common prefix, then append unique suffixes.
        """
        i = 0
        limit = min(len(code_a), len(code_b))
        while i < limit and code_a[i] == code_b[i]:
            i += 1
        shared = code_a[:i]
        merged = shared + "\n# -- timeline recombination --\n" + code_b[i:]
        # Avoid runaway duplication: cap length
        return merged[: min(len(merged), 6000)]

    # --------- Run ---------

    def run(self, prompt: str, target_spec: str) -> Dict[str, Any]:
        self._last_prompt = prompt
        self._last_target_spec = target_spec

        # Initial state
        root_code = textwrap.dedent(
            f"""
            # root_timeline_state
            # prompt: {prompt}
            # spec: {target_spec}
            timeline_artifact_registry = []
            def build_initial_code():
                return "# initial baseline\\n"
            """
        ).strip()

        root_artifact = CodeArtifact(
            content=root_code,
            created_by="LLM[init]",
            prompt=prompt,
            step_id=0,
        )
        root_event = TimelineEvent(
            t=0,
            description="Initialized timeline root",
            action_type="generate",
            artifact=root_artifact,
            meta={"seed": stable_hash(prompt) % 10**9},
        )

        root = TimelineNode(
            node_id="root",
            depth=0,
            state=root_code,
            history=[root_event],
            quantum=QuantumState(weight=1.0, phase=0.0),
            parent_id=None,
        )

        frontier = [root]

        for _ in range(self.max_depth):
            next_frontier: List[TimelineNode] = []
            for node in frontier:
                children = self.step(node, prompt=prompt, target_spec=target_spec)
                next_frontier.extend(children)

            # Beam + recombination
            frontier = self.recombine_and_select(next_frontier)

        # Choose best by weight (proxy for posterior)
        best = max(frontier, key=lambda n: n.quantum.weight)

        # Summarize
        return {
            "prompt": prompt,
            "target_spec": target_spec,
            "best_node_id": best.node_id,
            "best_quantum": {"weight": best.quantum.weight, "phase": best.quantum.phase},
            "best_depth": best.depth,
            "best_state_snippet": best.state[:800] + ("..." if len(best.state) > 800 else ""),
            "timeline_events": [
                {
                    "t": ev.t,
                    "action_type": ev.action_type,
                    "description": ev.description,
                    "artifact_id": ev.artifact.artifact_id if ev.artifact else None,
                    "meta": ev.meta,
                }
                for ev in best.history
            ],
        }


# -----------------------------
# Example usage
# -----------------------------

if __name__ == "__main__":
    prompt = "Design a tiny library that simulates timeline branching for code generation."
    target_spec = "Functions: propose_code score_code aggregate_score recombine_and_select with beam search."

    sim = TimelineLLMSimulator(
        seed=2026,
        beam_width=3,
        max_depth=5,
        branch_factor=3,
        recombination_topk=2,
    )

    result = sim.run(prompt=prompt, target_spec=target_spec)

    print("\n=== BEST TIMELINE RESULT ===")
    print("best_node_id:", result["best_node_id"])
    print("best_depth:", result["best_depth"])
    print("best_quantum:", result["best_quantum"])
    print("\n--- best_state_snippet ---")
    print(result["best_state_snippet"])

    print("\n=== TIMELINE EVENTS (condensed) ===")
    for ev in result["timeline_events"]:
        t = ev["t"]
        at = ev["action_type"]
        desc = ev["description"]
        score = ev["meta"].get("score", None)
        if score is None:
            print(f"t={t:02d} [{at}] {desc}")
        else:
            print(f"t={t:02d} [{at}] {desc} | score={score:.4f}")
