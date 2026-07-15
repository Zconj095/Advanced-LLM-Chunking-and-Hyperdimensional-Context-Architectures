# quantum_hyperprog.py
# Concept: “Transpiling + assembling” executable *program scripts/extensions*
# into a hyperdimensional quantum state-space, for game-design-grade AI tooling.
#
# This is an *equation-first* scaffold that you can extend into:
# - transpilers (AST -> IR)
# - linkers (IR modules -> executable graphs)
# - “extensions” (capability plugins -> typed quantum operators)
# - quantum-consistent scheduling (amplitude-weighted execution plans)
#
# Note: This file is intentionally symbolic/structural (not a real quantum runtime),
# but it uses PhD-style abstractions: operators, unitaries, amplitudes, embeddings,
# and assembly pipelines.
#
# If you want, I can also generate a matching TypeScript version.

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple
import math
import hashlib
import json
import random


# -----------------------------
# Utilities: stable hashing
# -----------------------------

def _stable_hash(x: str) -> int:
    # Deterministic hash for reproducible “quantum identifiers”
    h = hashlib.sha256(x.encode("utf-8")).hexdigest()
    return int(h[:16], 16)  # 64-bit-ish


# -----------------------------
# Hyperdimensional state model
# -----------------------------

@dataclass(frozen=True)
class HDVector:
    """
    Hyperdimensional embedding:
      |h> in a distributed basis of dimension D, represented by a sparse-ish map.
    """
    dim: int
    coeffs: Tuple[Tuple[int, complex], ...]

    @staticmethod
    def basis(dim: int, idx: int, amp: complex = 1.0 + 0.0j) -> "HDVector":
        idx = idx % dim
        return HDVector(dim=dim, coeffs=((idx, amp),))

    def normalize(self) -> "HDVector":
        n2 = sum((abs(a) ** 2) for _, a in self.coeffs)
        if n2 == 0:
            return self
        inv = 1.0 / math.sqrt(n2)
        return HDVector(self.dim, tuple((i, a * inv) for i, a in self.coeffs))

    def inner(self, other: "HDVector") -> complex:
        """
        <h|g> = sum_i conj(h_i) g_i (sparse).
        """
        a = dict(self.coeffs)
        b = dict(other.coeffs)
        keys = set(a.keys()) | set(b.keys())
        s = 0.0 + 0.0j
        for k in keys:
            ha = a.get(k, 0.0 + 0.0j)
            gb = b.get(k, 0.0 + 0.0j)
            s += (ha.conjugate() * gb)
        return s

    def scale(self, c: complex) -> "HDVector":
        return HDVector(self.dim, tuple((i, a * c) for i, a in self.coeffs))

    def add(self, other: "HDVector") -> "HDVector":
        assert self.dim == other.dim
        m: Dict[int, complex] = {}
        for i, a in self.coeffs:
            m[i] = m.get(i, 0.0 + 0.0j) + a
        for i, a in other.coeffs:
            m[i] = m.get(i, 0.0 + 0.0j) + a
        coeffs = tuple((i, a) for i, a in m.items() if abs(a) != 0.0)
        return HDVector(self.dim, coeffs)

    def approx_to_dense(self, seed: int = 0) -> List[complex]:
        """
        For visualization/debug only (fills unspecified dims with 0).
        """
        dense = [0.0 + 0.0j] * self.dim
        for i, a in self.coeffs:
            dense[i] = a
        return dense


# -----------------------------
# Quantum operator abstraction
# -----------------------------

@dataclass
class QOperator:
    """
    Operator acting on hyperdimensional program states.
    We keep it symbolic: (name, action) where action returns a new HDVector.
    """
    name: str
    action: Callable[[HDVector, "ProgramArtifact"], HDVector]

    def apply(self, state: HDVector, artifact: "ProgramArtifact") -> HDVector:
        return self.action(state, artifact)


@dataclass
class UnitaryFamily:
    """
    A “unitary-ish” family U_theta parameterized by theta.
    In a real quantum simulator we'd ensure unitarity; here we keep the
    amplitude flow consistent via normalization.
    """
    dim: int
    seed: int = 0

    def embed(self, key: str) -> HDVector:
        d = self.dim
        h = _stable_hash(key)
        idx = h % d
        # deterministic phase
        phase = 2 * math.pi * ((h // d) % 1000) / 1000.0
        amp = complex(math.cos(phase), math.sin(phase))
        return HDVector.basis(d, idx, amp=amp).normalize()

    def controlled_mix(self, a: HDVector, b: HDVector, alpha: float) -> HDVector:
        """
        |ψ> = normalize( α|a> + sqrt(1-α^2)|b> )
        """
        alpha = max(-1.0, min(1.0, alpha))
        beta = math.sqrt(max(0.0, 1.0 - alpha * alpha))
        return a.scale(alpha).add(b.scale(beta)).normalize()

    def apply_parameterized(self, state: HDVector, artifact: "ProgramArtifact", theta: float) -> HDVector:
        """
        A generic “assembly transform” that perturbs amplitude distribution
        deterministically from (artifact, theta).
        """
        key = f"{artifact.id}|{artifact.kind}|theta={theta}"
        e = self.embed(key)
        # Controlled mixing between current state and embedding
        alpha = math.tanh(theta)  # maps R -> (-1,1)
        return self.controlled_mix(state, e, alpha)


# -----------------------------
# Program artifacts: scripts & extensions
# -----------------------------

@dataclass(frozen=True)
class ProgramArtifact:
    """
    A “document replacement”: instead of writing specs as prose,
    we represent scripts/extensions as executable-ish artifacts.
    """
    kind: str  # "script" | "extension"
    name: str
    source: Any  # str | AST | bytecode | dict
    version: str = "0.1"

    @property
    def id(self) -> str:
        payload = json.dumps(
            {"kind": self.kind, "name": self.name, "version": self.version, "source": str(self.source)},
            sort_keys=True
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


@dataclass
class TranspilationIR:
    """
    Intermediate representation for program assembly.
    """
    artifact_id: str
    ir: Dict[str, Any]
    graph: Dict[str, List[str]] = field(default_factory=dict)


@dataclass
class AssembledExecutable:
    """
    Final “assembled” artifact, composed from many IR graphs and extensions.
    """
    executable_id: str
    entry: str
    dependency_graph: Dict[str, List[str]]
    bundle: Dict[str, Any]


# -----------------------------
# Transpiler / assembler / extension system
# -----------------------------

@dataclass
class ExtensionSpec:
    """
    Extension contributes an operator set: (capability -> operator)
    e.g. optimizer, safety gate, scheduler, sandbox wrapper.
    """
    name: str
    version: str
    provides: Dict[str, QOperator]  # capability -> operator

    def id(self) -> str:
        return hashlib.sha256(f"{self.name}:{self.version}".encode("utf-8")).hexdigest()[:16]


class QuantumHyperProgramCompiler:
    """
    Core pipeline:
      (1) Embed scripts/extensions into hyperdimensional state
      (2) Apply operator pipeline = transpile / optimize / link / assemble
      (3) Produce an execution plan weighted by amplitudes (selection)
    """
    def __init__(self, dim: int = 8192, seed: int = 42):
        self.dim = dim
        self.U = UnitaryFamily(dim=dim, seed=seed)
        self.seed = seed

        # Default operator set: transpile/assemble transforms
        self.operators: Dict[str, QOperator] = {}

        # Register baseline operators
        self._register_baseline_operators()

    def _register_baseline_operators(self) -> None:
        def op_transpile(state: HDVector, artifact: ProgramArtifact) -> HDVector:
            # Symbolic “transpilation”: we perturb amplitude keyed to artifact metadata.
            t = float(len(str(artifact.source))) / 200.0
            return self.U.apply_parameterized(state, artifact, theta=+t)

        def op_optimize(state: HDVector, artifact: ProgramArtifact) -> HDVector:
            # Symbolic “optimization”: perturb using version and a pseudo-metric.
            v = sum(ord(c) for c in artifact.version) % 137
            t = (v / 137.0) * 2.0 - 1.0
            return self.U.apply_parameterized(state, artifact, theta=+3.0 * t)

        def op_link(state: HDVector, artifact: ProgramArtifact) -> HDVector:
            # Symbolic linking step
            t = (int(_stable_hash(artifact.name) % 10_000) / 10_000.0) * 2.0 - 1.0
            return self.U.apply_parameterized(state, artifact, theta=-2.0 * t)

        def op_assemble(state: HDVector, artifact: ProgramArtifact) -> HDVector:
            # Symbolic assembly step
            t = float(len(artifact.name)) / 10.0
            return self.U.apply_parameterized(state, artifact, theta=+0.5 * t)

        self.operators["transpile"] = QOperator("transpile", op_transpile)
        self.operators["optimize"] = QOperator("optimize", op_optimize)
        self.operators["link"] = QOperator("link", op_link)
        self.operators["assemble"] = QOperator("assemble", op_assemble)

    # ----- classic “compile” functions (symbolic) -----

    def transpile(self, artifact: ProgramArtifact, hyper_state: HDVector) -> TranspilationIR:
        """
        We output IR: a tiny graph + normalized metadata that you can map to
        real AST/CFG/SSA later.
        """
        h = _stable_hash(artifact.id)
        # pseudo “complexity”
        complexity = 1 + (h % 9)
        blocks = [f"b{i}" for i in range(complexity)]
        entry = blocks[0]
        graph = {blocks[i]: [blocks[i + 1]] for i in range(len(blocks) - 1)}
        graph[blocks[-1]] = []

        ir = {
            "entry": entry,
            "kind": artifact.kind,
            "name": artifact.name,
            "version": artifact.version,
            "complexity": complexity,
            "hyper_signature": {
                "dim": hyper_state.dim,
                "inner_normish": float(abs(hyper_state.inner(hyper_state)))  # should be ~1 if normalized
            }
        }
        return TranspilationIR(artifact_id=artifact.id, ir=ir, graph=graph)

    def assemble(self, inputs: List[TranspilationIR], hyper_state: HDVector) -> AssembledExecutable:
        """
        Link multiple IR graphs into one dependency graph.
        """
        dep: Dict[str, List[str]] = {}
        entry = "entry"
        dep[entry] = []

        bundle: Dict[str, Any] = {
            "hyper_dim": hyper_state.dim,
            "hyper_energy": float(abs(hyper_state.inner(hyper_state))),
            "modules": []
        }

        for ir in inputs:
            mod_entry = ir.ir["entry"]
            module_tag = f"mod_{ir.artifact_id[:6]}"
            bundle["modules"].append({"id": ir.artifact_id, "tag": module_tag, "ir": ir.ir})

            # map each block into a namespace
            for src, dsts in ir.graph.items():
                src_k = f"{module_tag}:{src}"
                dep.setdefault(src_k, [])
                for d in dsts:
                    dep[src_k].append(f"{module_tag}:{d}")

            # link entry to module entry
            dep[entry].append(f"{module_tag}:{mod_entry}")

        executable_id = hashlib.sha256(
            (str([i.artifact_id for i in inputs]) + f"|{hyper_state.dim}").encode("utf-8")
        ).hexdigest()[:16]

        return AssembledExecutable(
            executable_id=executable_id,
            entry=entry,
            dependency_graph=dep,
            bundle=bundle
        )

    # ----- quantum-weighted scheduling (symbolic selection) -----

    def amplitude_weight(self, state: HDVector, artifact: ProgramArtifact) -> float:
        """
        Weight = |<embed(artifact)|state>|^2 (Born rule style, symbolic).
        """
        emb = self.U.embed(f"artifact:{artifact.id}")
        amp = state.inner(emb)
        return float(abs(amp) ** 2)

    def pick_plan_order(self, state: HDVector, artifacts: List[ProgramArtifact]) -> List[ProgramArtifact]:
        """
        Choose an order based on amplitude weights.
        """
        weights = [(self.amplitude_weight(state, a), a) for a in artifacts]
        weights.sort(key=lambda x: x[0], reverse=True)

        # add a deterministic tie-break (no randomness by default)
        maxw = weights[0][0] if weights else 0.0
        eps = 1e-12
        near = [a for w, a in weights if abs(w - maxw) < eps]
        if len(near) <= 1:
            return [a for _, a in weights]
        # stable deterministic selection
        near.sort(key=lambda a: a.id)
        # append rest as already sorted
        chosen = near[0]
        rest = [a for a in [a for _, a in weights] if a.id != chosen.id]
        return [chosen] + rest

    # ----- main compile pipeline -----

    def compile(
        self,
        scripts: List[ProgramArtifact],
        extensions: Optional[List[ExtensionSpec]] = None,
        theta_schedule: Optional[List[float]] = None
    ) -> AssembledExecutable:
        """
        Pipeline:
          1) initial hyper-state = superposition over scripts/extensions
          2) apply operator sequence (transpile/optimize/link/assemble)
          3) transpile each artifact -> IR
          4) assemble IR graphs -> executable
        """
        extensions = extensions or []
        theta_schedule = theta_schedule or [0.7, -0.3, 1.2]

        # 1) initial embedding
        state = HDVector.basis(self.dim, _stable_hash("init") % self.dim, 1.0 + 0.0j).normalize()

        # incorporate scripts into the hyper-state
        for s in scripts:
            state = self.U.controlled_mix(state, self.U.embed(s.id), alpha=0.45)

        # incorporate extensions into the hyper-state
        for ext in extensions:
            state = self.U.controlled_mix(state, self.U.embed(f"ext:{ext.id()}"), alpha=0.35)

        # 2) apply operator family per artifact (symbolic “sacred arts”, no magic)
        order = self.pick_plan_order(state, scripts)
        ir_list: List[TranspilationIR] = []

        for idx, art in enumerate(order):
            # apply global parameterized transforms
            for t in theta_schedule:
                state = self.U.apply_parameterized(state, art, theta=t)

            # apply baseline operators + extension-provided operators
            for cap in ["transpile", "optimize", "link", "assemble"]:
                if cap in self.operators:
                    state = self.operators[cap].apply(state, art)

                # extensions can contribute extra operators for matching capability
                for ext in extensions:
                    if cap in ext.provides:
                        state = ext.provides[cap].apply(state, art)

            # transpile into IR using current hyper-state
            ir_list.append(self.transpile(art, hyper_state=state))

        # 3) assemble all IRs
        final_state = state.normalize()
        exe = self.assemble(ir_list, hyper_state=final_state)
        return exe


# -----------------------------
# Example usage scaffold
# -----------------------------

def demo() -> None:
    compiler = QuantumHyperProgramCompiler(dim=2048, seed=7)

    scripts = [
        ProgramArtifact(kind="script", name="rune_scheduler.py", source={"ast": "Scheduler", "ops": 12}),
        ProgramArtifact(kind="script", name="ir_linker.py", source={"ast": "Linker", "ops": 9}),
        ProgramArtifact(kind="extension", name="safety_gate_ext", source={"rules": ["taint", "bounds"]}, version="0.3"),
    ]

    # Example extension that injects an operator into "optimize"
    def ext_opt_action(state: HDVector, artifact: ProgramArtifact) -> HDVector:
        # push state towards artifact embedding with a different theta signature
        t = (len(artifact.name) % 11) / 10.0
        return compiler.U.apply_parameterized(state, artifact, theta=+5.0 * t)

    ext = ExtensionSpec(
        name="pragmaQuantumSafety",
        version="1.0",
        provides={
            "optimize": QOperator("ext_optimize", ext_opt_action),
        }
    )

    exe = compiler.compile(scripts=scripts, extensions=[ext], theta_schedule=[0.6, -0.1, 1.0])
    print("Executable ID:", exe.executable_id)
    print("Entry:", exe.entry)
    print("Bundle keys:", list(exe.bundle.keys()))
    print("Modules:", [m["tag"] for m in exe.bundle["modules"]])


if __name__ == "__main__":
    demo()
