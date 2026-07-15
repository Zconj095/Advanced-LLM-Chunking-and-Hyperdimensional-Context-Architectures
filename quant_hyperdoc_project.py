"""
quant_hyperdoc_project.py

A single-file Python “blueprint” for doing the concept in TWO lanes:
1) Programming scripts (code generation + quantum/hyperdimensional runtime scaffolding)
2) Documents (structured, transpilable document graphs that compile to readable artifacts)

Core idea:
- Represent both code and documents as the same mathematical object:
  a shared hyperdimensional “Intent Tensor” that can be transpiled/assembled
  into:
    (a) executable scripts
    (b) compiled document outputs

No magic, no vibes—just particle-like symbols and disciplined compilation.

How to use:
  python quant_hyperdoc_project.py
"""

from __future__ import annotations

import json
import math
import hashlib
from dataclasses import dataclass, asdict
from typing import Dict, Any, List, Optional, Tuple


# -----------------------------
# Utility: small, condensed hashes -> “state IDs”
# -----------------------------

def _hash_state(s: str, nbytes: int = 16) -> str:
    h = hashlib.blake2b(s.encode("utf-8"), digest_size=nbytes).hexdigest()
    return h


# -----------------------------
# Hyperdimensional Intent Model (shared by code + docs)
# -----------------------------

@dataclass(frozen=True)
class IntentState:
    """
    IntentState is a compressed representation of "what to build".

    Think of it as a compact manifold coordinate:
    z = z_script ⊕ z_doc, with cross-term coupling.

    In game-design terms: it’s a recipe key used by assemblers/transpilers.
    """
    intent_name: str
    embedding_dim: int
    latent_seed: str
    tags: Tuple[str, ...] = ()

    def state_id(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True)
        return _hash_state(payload)

    def basis_signature(self) -> str:
        # A deterministic “basis signature” for coupling code+doc.
        z = f"{self.intent_name}|{self.embedding_dim}|{self.latent_seed}|{','.join(self.tags)}"
        return _hash_state(z, nbytes=12)


@dataclass
class IntentTensor:
    """
    Hyperdimensional assembly tensor.

    We keep it numeric but symbolic-friendly for game pipelines.

    We'll represent:
      T = Σ_k w_k * B_k
    where B_k is a basis vector derived deterministically from state signatures.
    """
    dim: int
    state: IntentState
    weights: Dict[str, float]  # basis_signature -> weight

    def normalize(self) -> None:
        norm = math.sqrt(sum(w * w for w in self.weights.values())) or 1.0
        for k in list(self.weights.keys()):
            self.weights[k] /= norm

    def to_feature_vector(self) -> List[float]:
        """
        Convert the sparse “intent tensor” to a dense feature vector deterministically.

        Note: for a real system you'd do bipolar HD vectors or superposition encodings.
        Here we do a stable mapping for reproducible compilation.
        """
        vec = [0.0] * self.dim
        for sig, w in self.weights.items():
            # Map sig hash -> index(es)
            h = int(sig, 16)
            idx = h % self.dim
            # Inject weight with a subtle sign from another hash slice
            sign = -1.0 if ((h >> 3) & 1) else 1.0
            vec[idx] += sign * w
        return vec


# -----------------------------
# “Quantum-like” composition (deterministic scaffolding)
# -----------------------------

def phase(x: float) -> float:
    """A smooth phase function."""
    return math.atan2(math.sin(x), math.cos(x))

def interference(a: float, b: float, coupling: float) -> float:
    """
    Deterministic interference:
      i(a,b) = a + b + 2c*sqrt(|ab|)*cos(phase(a)-phase(b))

    Used to couple code+doc outputs.
    """
    sa = math.copysign(1.0, a) if a != 0 else 1.0
    sb = math.copysign(1.0, b) if b != 0 else 1.0
    ab = abs(a * b)
    root = math.sqrt(ab) if ab > 0 else 0.0
    return a + b + 2.0 * coupling * root * math.cos(phase(a) - phase(b)) * sa * sb


# -----------------------------
# Transpilers / Assemblers: code + document
# -----------------------------

@dataclass
class CompileArtifact:
    kind: str                  # "script" or "document"
    intent_id: str
    content: str              # compiled source text
    metadata: Dict[str, Any]


class QuantumHyperAssembler:
    """
    This class “assembles” a final artifact from an IntentTensor.
    It performs deterministic coupling and transpilation.

    In a full system, you'd:
      - parse ASTs for scripts
      - build document section graphs
      - compile with templates + constraints
    Here we do a compact, reproducible scaffold.
    """

    def __init__(self, dim: int = 256, coupling: float = 0.42):
        self.dim = dim
        self.coupling = coupling

    def _basis_from_tensor(self, t: IntentTensor) -> List[Tuple[str, float]]:
        items = list(t.weights.items())
        # Take top-k weights to drive templating
        items.sort(key=lambda kv: abs(kv[1]), reverse=True)
        return items[: min(12, len(items))]

    def compile_script(self, intent: IntentState, t: IntentTensor, spec: Dict[str, Any]) -> CompileArtifact:
        """
        Compile a programming script artifact.

        spec examples:
          {
            "language": "python",
            "entrypoint": "run",
            "features": ["hd_encode", "quant_superpose", "transpile_docs"]
          }
        """
        t.normalize()
        basis = self._basis_from_tensor(t)
        intent_id = t.state.state_id()

        lang = spec.get("language", "python")
        entry = spec.get("entrypoint", "run")
        features = spec.get("features", ["hd_encode", "assemble", "transpile"])

        # Derive a deterministic “module signature”
        basis_text = "|".join(f"{k}:{round(v,6)}" for k, v in basis)
        module_sig = _hash_state(basis_text, nbytes=10)

        # Interference-driven tuning parameters (deterministic)
        a = sum(v for _, v in basis)
        b = sum((i+1) * v for i, (_, v) in enumerate(basis)) / (len(basis) or 1)
        coupling = interference(a, b, self.coupling)

        template = f'''\
# Auto-generated by QuantumHyperAssembler
# intent_id: {intent_id}
# module_sig: {module_sig}
# coupling: {coupling:.8f}

from __future__ import annotations
import math
import hashlib

def _hash_state(s: str, nbytes: int = 16) -> str:
    h = hashlib.blake2b(s.encode("utf-8"), digest_size=nbytes).hexdigest()
    return h

def phase(x: float) -> float:
    return math.atan2(math.sin(x), math.cos(x))

def interference(a: float, b: float, c: float) -> float:
    ab = abs(a*b)
    root = math.sqrt(ab) if ab > 0 else 0.0
    return a + b + 2.0*c*root*math.cos(phase(a)-phase(b))

class HyperIntentRuntime:
    def __init__(self, basis_items):
        self.basis_items = basis_items

    def encode(self, data):
        # HD-like encoding scaffold (deterministic):
        #   u = Σ w_k * φ_k(data)
        # Here φ_k is a stable hash projection.
        acc = 0.0
        for k, w in self.basis_items:
            h = int(_hash_state(str(k)+":"+str(data), nbytes=8), 16)
            proj = (h % 1000) / 1000.0
            acc += w * proj
        return acc

    def compose(self, code_vector, doc_vector):
        # Code/doc coupling via interference:
        return interference(code_vector, doc_vector, {self.coupling:.6f})

def {entry}(input_data):
    basis_items = {basis!r}

    rt = HyperIntentRuntime(basis_items)
    # "code" and "doc" channels are assembled from the same intent basis:
    code_vector = rt.encode(("code", input_data))
    doc_vector  = rt.encode(("doc",  input_data))

    coupled = rt.compose(code_vector, doc_vector)

    # Return coupled state and trace:
    return {{
        "coupled_state": coupled,
        "trace": {{
            "basis_count": len(basis_items),
            "features": {features!r},
        }}
    }}

if __name__ == "__main__":
    print({entry}({{"demo": True, "intent": {intent_id!r}}}))
'''
        return CompileArtifact(
            kind="script",
            intent_id=intent_id,
            content=template,
            metadata={
                "language": lang,
                "features": features,
                "entrypoint": entry,
                "basis": basis,
                "module_sig": module_sig,
                "coupling": coupling,
            },
        )

    def compile_document(self, intent: IntentState, t: IntentTensor, spec: Dict[str, Any]) -> CompileArtifact:
        """
        Compile a document artifact.

        spec examples:
          {
            "format": "md",
            "title": "Quantum-Linked Intent Blueprint",
            "sections": ["Overview", "Equations", "Build Pipeline"]
          }
        """
        t.normalize()
        basis = self._basis_from_tensor(t)
        intent_id = t.state.state_id()

        fmt = spec.get("format", "md")
        title = spec.get("title", "Quantum-Hyper Intent Document")
        sections = spec.get("sections", ["Overview", "Assembly Rules", "Compilation Outputs"])

        basis_text = "|".join(f"{k}:{round(v,6)}" for k, v in basis)
        doc_sig = _hash_state(basis_text, nbytes=10)

        a = sum(v for _, v in basis)
        b = sum((i+1) * v for i, (_, v) in enumerate(basis)) / (len(basis) or 1)
        coupling = interference(a, b, self.coupling)

        # Condensed “equation blocks” (game-design friendly)
        eq1 = r"z=\mathrm{Transpile}\left(T,\ \mathcal{S}_{code}\right)\oplus \mathrm{Transpile}\left(T,\ \mathcal{S}_{doc}\right)"
        eq2 = r"U=\sum_{k}w_k\,B_k,\quad B_k=\mathrm{Proj}(\mathrm{hash}(k))"
        eq3 = r"I(a,b)=a+b+2c\sqrt{|ab|}\cos(\phi(a)-\phi(b))"

        # A compact document skeleton; stable and machine-readable-ish
        if fmt.lower() == "md":
            content = f'''\
# {title}

**intent_id:** `{intent_id}`  
**doc_sig:** `{doc_sig}`  
**coupling:** `{coupling:.8f}`  

## Intent
We define a shared hyperdimensional intent tensor \(T\) that compiles into both:
- an executable script channel \(\mathcal{{S}}_{{code}}\)
- a document channel \(\mathcal{{S}}_{{doc}}\)

### Core assembly equations
- {eq1}
- {eq2}
- {eq3}

## Sections
'''
            for s in sections:
                # Section “beats” driven by top basis
                beat = basis[0][0] if basis else "none"
                content += f'### {s}\n- Basis focus: `{beat}`\n- Channel: code+doc coupled\n\n'
            content += "\n---\nGenerated by QuantumHyperAssembler.\n"
        else:
            # JSON “document” format
            content = json.dumps(
                {
                    "format": fmt,
                    "title": title,
                    "intent_id": intent_id,
                    "doc_sig": doc_sig,
                    "coupling": coupling,
                    "equations": {"z": eq1, "U": eq2, "I": eq3},
                    "sections": [
                        {"name": s, "basis_focus": basis[0][0] if basis else "none", "channel": "code+doc coupled"}
                        for s in sections
                    ],
                },
                indent=2
            )

        return CompileArtifact(
            kind="document",
            intent_id=intent_id,
            content=content,
            metadata={
                "format": fmt,
                "title": title,
                "sections": sections,
                "basis": basis,
                "doc_sig": doc_sig,
                "coupling": coupling,
            },
        )


# -----------------------------
# Demonstration: generate BOTH artifacts
# -----------------------------

def build_demo_intent() -> Tuple[IntentState, IntentTensor]:
    state = IntentState(
        intent_name="HyperLinked_ScriptDoc_Assembler",
        embedding_dim=256,
        latent_seed="rin-leon-yin-coupling-v1",
        tags=("HD", "QuantumLike", "Transpile", "Assemble"),
    )

    # Create sparse weights for basis signatures
    # Basis signatures come from state and tags; here we fake a few deterministic keys.
    base_sig = state.basis_signature()
    wkeys = [
        _hash_state(base_sig + "|B0", nbytes=8),
        _hash_state(base_sig + "|B1", nbytes=8),
        _hash_state(base_sig + "|B2", nbytes=8),
        _hash_state(base_sig + "|B3", nbytes=8),
        _hash_state(base_sig + "|B4", nbytes=8),
    ]
    weights = {wkeys[0]: 0.82, wkeys[1]: -0.43, wkeys[2]: 0.31, wkeys[3]: 0.19, wkeys[4]: -0.12}

    t = IntentTensor(dim=state.embedding_dim, state=state, weights=weights)
    return state, t


def main(write_files: bool = False) -> None:
    assembler = QuantumHyperAssembler(dim=256, coupling=0.42)
    intent, tensor = build_demo_intent()

    script_spec = {
        "language": "python",
        "entrypoint": "run_quant_hyper",
        "features": ["hd_encode", "quant_superpose", "transpile_docs", "assemble_code_doc"],
    }
    doc_spec = {
        "format": "md",
        "title": "Quantum-Hyper Intent Compiler: Script ↔ Document Twin Transpilation",
        "sections": ["Overview", "Assembly Rules", "Equations", "Compilation Outputs", "Runtime Contract"],
    }

    script_art = assembler.compile_script(intent, tensor, script_spec)
    doc_art = assembler.compile_document(intent, tensor, doc_spec)

    # Print results to console
    print("\n=== SCRIPT ARTIFACT (preview) ===")
    print(script_art.content[:800] + ("...\n" if len(script_art.content) > 800 else "\n"))

    print("=== DOCUMENT ARTIFACT (preview) ===")
    print(doc_art.content[:800] + ("...\n" if len(doc_art.content) > 800 else "\n"))

    if write_files:
        script_path = f"{script_art.kind}_{script_art.intent_id[:10]}.py"
        doc_path = f"{doc_art.kind}_{doc_art.intent_id[:10]}.md" if doc_spec["format"].lower() == "md" else f"{doc_art.kind}_{doc_art.intent_id[:10]}.json"
        with open(script_path, "w", encoding="utf-8") as f:
            f.write(script_art.content)
        with open(doc_path, "w", encoding="utf-8") as f:
            f.write(doc_art.content)
        print(f"\nWrote: {script_path}")
        print(f"Wrote: {doc_path}")

    # Always emit a machine-readable build manifest
    manifest = {
        "intent": asdict(intent),
        "tensor_dim": tensor.dim,
        "intent_id": script_art.intent_id,
        "artifacts": [
            {"kind": script_art.kind, "filename_suggestion": f"{script_art.kind}_{script_art.intent_id[:10]}.py", "metadata": script_art.metadata},
            {"kind": doc_art.kind, "filename_suggestion": f"{doc_art.kind}_{doc_art.intent_id[:10]}.md", "metadata": doc_art.metadata},
        ],
    }
    print("\n=== BUILD MANIFEST ===")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    # Set to True if you want actual files written
    main(write_files=False)
