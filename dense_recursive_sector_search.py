# dense_recursive_sector_search.py
# Concept: an LLM-like agent searching through dense recursion layers and "sectors".
# This is not a real LLM—it's a quantum-flavored, game-design style simulator for
# "LLM inference trajectories" across hyperdense recursion depth and sector partitions.

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple
import math
import random
import time


# -----------------------------
# Core math helpers
# -----------------------------

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + math.exp(-x))


def softmax(xs: List[float], temperature: float = 1.0) -> List[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp((x - m) / max(1e-9, temperature)) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]


# -----------------------------
# “Quantum-ish” amplitude container
# -----------------------------

@dataclass
class AmplitudeState:
    """
    Interprets each hypothesis path as an 'amplitude' in a toy space.
    We update amplitudes by recursive scoring and sector constraints,
    then "measure" to pick a next action.
    """
    # path_id -> complex amplitude (we store as (re, im))
    amps: Dict[str, Tuple[float, float]] = field(default_factory=dict)

    def normalize(self) -> None:
        norm_sq = 0.0
        for re, im in self.amps.values():
            norm_sq += re * re + im * im
        norm = math.sqrt(max(norm_sq, 1e-12))
        for k, (re, im) in list(self.amps.items()):
            self.amps[k] = (re / norm, im / norm)

    def apply_phase(self, path_id: str, phase: float) -> None:
        re, im = self.amps.get(path_id, (1e-3, 0.0))
        # multiply by exp(i*phase)
        c = math.cos(phase)
        s = math.sin(phase)
        self.amps[path_id] = (re * c - im * s, re * s + im * c)

    def prob(self, path_id: str) -> float:
        re, im = self.amps.get(path_id, (0.0, 0.0))
        return re * re + im * im

    def sample(self, rng: random.Random) -> Optional[str]:
        if not self.amps:
            return None
        keys = list(self.amps.keys())
        probs = [self.prob(k) for k in keys]
        # Normalize probs
        s = sum(probs)
        if s <= 0:
            return rng.choice(keys)
        probs = [p / s for p in probs]
        r = rng.random()
        cum = 0.0
        for k, p in zip(keys, probs):
            cum += p
            if r <= cum:
                return k
        return keys[-1]


# -----------------------------
# Search model
# -----------------------------

@dataclass
class Sector:
    """
    "Sectors" represent disjoint regions of the hypothesis space.
    Each sector has:
      - a relevance prior,
      - a constraint strength (how strongly recursion paths get penalized/filtered).
    """
    name: str
    prior: float
    constraint_strength: float


@dataclass
class RecursionLayer:
    """
    A dense recursion layer is a refinement stage.
    Depth grows; uncertainty shrinks; exploration-exploitation shifts.
    """
    depth: int
    temperature: float          # controls exploration
    contraction: float          # controls how sharply we narrow the hypothesis distribution


@dataclass
class Hypothesis:
    """
    A hypothesis is a "candidate chain-of-thought state" compressed into:
      - content embedding proxy (vector length surrogate),
      - score potential,
      - sector membership.
    """
    sector: str
    node_id: str
    value: float                 # score proxy
    novelty: float              # how new/unseen
    coherence: float            # internal consistency proxy


@dataclass
class LLMRecursiveSectorSearcher:
    """
    Simulates an LLM-like search:
      - starts from root "prompt state"
      - expands hypotheses across recursion layers
      - uses sector gating and dense recursion scoring
      - applies a toy quantum amplitude evolution
      - "measures" to choose the next state and continues
    """
    sectors: List[Sector]
    layers: List[RecursionLayer]
    max_candidates_per_layer: int = 48
    beam_width: int = 10
    seed: int = 1337

    # optional heuristic: how likely a hypothesis is to lead to answer
    heuristic: Optional[Callable[[Hypothesis, int], float]] = None

    rng: random.Random = field(init=False)

    def __post_init__(self) -> None:
        self.rng = random.Random(self.seed)

    def sector_by_name(self, name: str) -> Sector:
        for s in self.sectors:
            if s.name == name:
                return s
        raise KeyError(name)

    def generate_root(self) -> Hypothesis:
        # Pick sector roughly by prior
        priors = [max(1e-9, s.prior) for s in self.sectors]
        sec_probs = softmax([math.log(p) for p in priors], temperature=1.0)
        sector = self.rng.choices([s.name for s in self.sectors], weights=sec_probs, k=1)[0]

        # Root value: mild uncertainty + coherence baseline
        return Hypothesis(
            sector=sector,
            node_id="root",
            value=self.rng.uniform(-0.2, 0.2),
            novelty=self.rng.uniform(0.2, 0.6),
            coherence=self.rng.uniform(0.3, 0.7),
        )

    def expand(self, h: Hypothesis, layer_idx: int) -> List[Hypothesis]:
        """
        Dense recursive expansion:
        - create multiple child hypotheses
        - each is a perturbation of score and structure
        - sector membership can stay or drift (but drift is constrained)
        """
        layer = self.layers[layer_idx]

        children: List[Hypothesis] = []
        # Determine sector drift likelihood: deeper layers drift less
        # (contraction narrows sector movement)
        drift_chance = sigmoid((0.5 - layer.depth / max(1, len(self.layers))) * 6.0)

        for i in range(self.max_candidates_per_layer):
            # sector gating
            stay = (self.rng.random() > drift_chance)
            if stay:
                sector_name = h.sector
            else:
                # drift to another sector biased by priors
                priors = [s.prior for s in self.sectors]
                # Slightly discourage drifting away from current sector as depth increases
                weights = []
                for s, p in zip(self.sectors, priors):
                    w = p
                    if s.name == h.sector:
                        w *= (1.0 - 0.5 * sigmoid(layer.contraction * 2.0))
                    weights.append(max(1e-9, w))
                sector_name = self.rng.choices([s.name for s in self.sectors], weights=weights, k=1)[0]

            # Perturb score:
            # - value gets nudged by coherence and novelty
            # - deeper layers reduce randomness (contraction)
            noise_scale = (1.0 / (1.0 + layer.depth)) * (0.7 / max(1e-6, layer.contraction))
            noise_scale *= max(0.15, layer.temperature)

            sector = self.sector_by_name(sector_name)

            # sector constraint penalty/boost
            # (If we drift into a less relevant sector, score tends to suffer.)
            sector_bias = math.log(max(1e-9, sector.prior))
            sector_penalty = -sector.constraint_strength * abs(h.value) * 0.1

            # Construct children proxies
            coherence = min(1.0, max(0.0, h.coherence + self.rng.uniform(-0.1, 0.1) * (1.0 / (1 + layer.depth))))
            novelty = min(1.0, max(0.0, h.novelty * (0.85 + self.rng.uniform(-0.15, 0.15)) ))

            # "Dense recursion" refinement:
            # - value tends to move toward a latent target when coherence high
            # - deeper layers contract around improved paths
            refine = (coherence - 0.5) * (1.0 + layer.depth * 0.15)
            target_pull = 0.25 * refine + 0.08 * (novelty - 0.5)

            child_value = (
                h.value
                + target_pull
                + sector_penalty
                + 0.05 * sector_bias
                + self.rng.uniform(-1, 1) * noise_scale
            )

            children.append(
                Hypothesis(
                    sector=sector_name,
                    node_id=f"{h.node_id}.{layer.depth}.{i}",
                    value=child_value,
                    novelty=novelty,
                    coherence=coherence,
                )
            )

        return children

    def score(self, h: Hypothesis, layer_idx: int) -> float:
        """
        Score combines:
          - value (task fitness),
          - coherence (reasoning consistency),
          - novelty (exploration utility),
          - sector relevance (gating),
          - optional heuristic callback.
        """
        layer = self.layers[layer_idx]
        s = self.sector_by_name(h.sector)

        # Base scoring
        base = (
            1.15 * h.value
            + 0.75 * (h.coherence - 0.5)
            + 0.40 * (h.novelty - 0.5)
            + 0.25 * math.log(max(1e-9, s.prior))
        )

        # Sector constraint penalty: penalize low prior sectors stronger at deeper layers
        depth_factor = sigmoid((layer.depth / max(1, len(self.layers))) * 5.0)
        base -= s.constraint_strength * (1.0 - s.prior) * depth_factor * 0.15

        # Optional heuristic override / shaping
        if self.heuristic is not None:
            base += self.heuristic(h, layer_idx)

        # "Quantum-like" contraction: sharpen differences with depth
        # Equivalent to narrowing distribution in later recursion layers.
        base = math.tanh(base / max(1e-6, layer.contraction))  # compress to [-1,1]

        return base

    def run(self) -> Dict[str, object]:
        """
        Returns:
          - best hypothesis found
          - trajectory of measured states across layers
          - log of sector distributions
        """
        start_time = time.time()

        root = self.generate_root()
        measured_path: List[str] = []
        measured_hypotheses: List[Hypothesis] = []
        sector_mass_over_time: List[Dict[str, float]] = []

        # Current frontier: list of hypotheses
        frontier: List[Hypothesis] = [root]

        for layer_idx in range(len(self.layers)):
            # Expand all frontier hypotheses
            expanded: List[Hypothesis] = []
            for h in frontier:
                expanded.extend(self.expand(h, layer_idx))

            # Keep top candidates by quick scoring
            scored = [(self.score(h, layer_idx), h) for h in expanded]
            scored.sort(key=lambda x: x[0], reverse=True)

            top = [h for _, h in scored[: self.beam_width * 6]]
            if not top:
                break

            # Build amplitude state over candidates
            state = AmplitudeState()
            layer = self.layers[layer_idx]
            # Initialize amplitudes from scores: amplitude ~ exp(score/temperature)
            # plus a phase term from novelty (purely for toy dynamics).
            for rank, h in enumerate(top):
                sc = self.score(h, layer_idx)
                phase = (h.novelty - 0.5) * 2.0 + 0.15 * rank
                mag = math.exp(sc / max(1e-6, layer.temperature))

                # Convert to complex-like amplitude (re, im) via phase
                re = mag * math.cos(phase)
                im = mag * math.sin(phase)
                state.amps[h.node_id] = (re, im)

            state.normalize()

            # Track sector "mass" (probability mass per sector) before measurement
            mass: Dict[str, float] = {s.name: 0.0 for s in self.sectors}
            for h in top:
                mass[h.sector] += state.prob(h.node_id)
            sector_mass_over_time.append(mass)

            # Measurement selects one hypothesis to "collapse" into
            chosen_id = state.sample(self.rng)

            # Get chosen hypothesis object
            chosen = next((h for h in top if h.node_id == chosen_id), None)
            if chosen is None:
                # fallback to best scored if sampling fails
                chosen = top[0]

            # Create new frontier around chosen for next layer
            frontier = []
            # Expand chosen and select best subset (dense recursion refinement loop)
            candidate_children = self.expand(chosen, layer_idx)
            scored2 = [(self.score(h, layer_idx), h) for h in candidate_children]
            scored2.sort(key=lambda x: x[0], reverse=True)
            frontier = [h for _, h in scored2[: self.beam_width]]
            # record
            measured_path.append(chosen.node_id)
            measured_hypotheses.append(chosen)

        # Final best among last frontier
        if frontier:
            best = max(frontier, key=lambda h: self.score(h, len(self.layers) - 1))
        else:
            best = root

        elapsed = time.time() - start_time
        return {
            "best_hypothesis": {
                "sector": best.sector,
                "node_id": best.node_id,
                "value": best.value,
                "novelty": best.novelty,
                "coherence": best.coherence,
                "final_score": self.score(best, len(self.layers) - 1),
            },
            "measured_path": measured_path,
            "measured_sectors": [h.sector for h in measured_hypotheses],
            "sector_mass_over_time": sector_mass_over_time,
            "elapsed_sec": elapsed,
        }


# -----------------------------
# Example usage
# -----------------------------

if __name__ == "__main__":
    sectors = [
        Sector(name="Sector-A", prior=0.45, constraint_strength=0.55),
        Sector(name="Sector-B", prior=0.30, constraint_strength=0.70),
        Sector(name="Sector-C", prior=0.25, constraint_strength=0.90),
    ]

    layers = [
        RecursionLayer(depth=1, temperature=1.25, contraction=0.90),
        RecursionLayer(depth=2, temperature=1.05, contraction=1.00),
        RecursionLayer(depth=3, temperature=0.90, contraction=1.10),
        RecursionLayer(depth=4, temperature=0.80, contraction=1.25),
        RecursionLayer(depth=5, temperature=0.70, contraction=1.40),
    ]

    searcher = LLMRecursiveSectorSearcher(
        sectors=sectors,
        layers=layers,
        max_candidates_per_layer=36,
        beam_width=8,
        seed=42,
        # Optional heuristic: encourage "better-than-average coherence"
        heuristic=lambda h, li: 0.15 * (h.coherence - 0.55) + 0.05 * (li / max(1, len(layers) - 1)),
    )

    result = searcher.run()
    print("=== Best Hypothesis ===")
    for k, v in result["best_hypothesis"].items():
        print(f"{k}: {v}")
    print("\nMeasured path (collapsed nodes):")
    print(result["measured_path"])
    print("\nMeasured sectors:")
    print(result["measured_sectors"])
    print("\nSector probability mass over time:")
    for t, mass in enumerate(result["sector_mass_over_time"]):
        print(f"layer {t}: {mass}")
