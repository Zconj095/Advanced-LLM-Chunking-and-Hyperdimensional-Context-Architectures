# llm_text_and_code.py
# A minimal, game-design / quantum-inspired framework concept:
# - Text + Code generation in one model interface
# - Shared "state" (latent) with separate decoders (text/code heads)
# - Constrained decoding hooks (linting / unit tests)
#
# NOTE: This is a *conceptual* scaffold. It does not ship a full training stack.
# It shows how you would structure a unified LLM for both modalities.

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple
import re
import json
import textwrap
import random
import hashlib

Role = Literal["user", "assistant", "system", "tool"]
Modal = Literal["text", "code"]


@dataclass
class Message:
    role: Role
    content: str


@dataclass
class GenerationRequest:
    prompt: str
    mode: Modal  # "text" or "code" or you can run both with a pipeline
    max_tokens: int = 256
    temperature: float = 0.7
    top_p: float = 0.95
    seed: Optional[int] = None
    metadata: Optional[Dict[str, Any]] = None


class QuantumState:
    """
    Quantum-ish state container (conceptual).
    Think of it as a latent "superposition" vector with routing keys
    that decide which head (text vs code) decodes it.

    This is not real quantum computation—it's a game-friendly abstraction:
    - 'amplitude' simulates uncertainty across tokens
    - 'phase' represents stylistic/semantic bias
    - 'routing' selects a decoding head
    """

    def __init__(self, dim: int = 128):
        self.dim = dim
        self.amplitude = [0.0] * dim
        self.phase = [0.0] * dim
        self.routing_logits = [0.0, 0.0]  # [text_head, code_head]
        self._init_random()

    def _init_random(self):
        # stable-ish initialization
        s = random.random()
        for i in range(self.dim):
            self.amplitude[i] = (random.random() - 0.5) * 0.02 + s * 0.01
            self.phase[i] = (random.random() - 0.5) * 0.02

    def route(self, mode: Modal) -> None:
        # soft selection between heads
        # text -> [1,0], code -> [0,1] with some "quantum uncertainty"
        if mode == "text":
            self.routing_logits = [2.5, 0.2]
        else:
            self.routing_logits = [0.2, 2.5]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "dim": self.dim,
            "routing_logits": self.routing_logits,
            "amp_head_preview": self.amplitude[:6],
            "phase_head_preview": self.phase[:6],
        }


class UnifiedTextCodeLLM:
    """
    A unified interface:
    - a single prompt encoder (conceptual)
    - two heads: text_head and code_head (conceptual)
    - optional validation loop for code: lint + unit tests

    Replace generate_stub() with a real model call (OpenAI, local LLM, etc.).
    """

    def __init__(self, seed: Optional[int] = None):
        self.seed = seed
        self.state = QuantumState(dim=96)

    # ---------------------------
    # Prompt / routing utilities
    # ---------------------------
    def _hash(self, s: str) -> str:
        return hashlib.sha256(s.encode("utf-8")).hexdigest()[:16]

    def _build_messages(self, req: GenerationRequest) -> List[Message]:
        sys_text = (
            "You are a unified text+code assistant. "
            "When generating code: output only valid code unless asked otherwise. "
            "When generating text: be concise, structured, and accurate."
        )
        return [
            Message(role="system", content=sys_text),
            Message(role="user", content=req.prompt),
        ]

    def _detect_intent(self, prompt: str) -> Modal:
        p = prompt.lower()
        # heuristic intent routing for demo purposes
        if any(k in p for k in ["write code", "python", "typescript", "implement", "function", "class", "regex", "sql"]):
            return "code"
        return "text"

    # ---------------------------
    # Generation (stub + hooks)
    # ---------------------------
    def generate_stub(self, messages: List[Message], mode: Modal, req: GenerationRequest) -> str:
        """
        Replace this stub with a call to your actual LLM.
        The goal here: show the *architecture* for text+code.
        """
        user = next((m.content for m in messages if m.role == "user"), "")
        intent_tag = self._hash(user)

        if mode == "text":
            # Produce structured explanation
            return textwrap.dedent(f"""
            [TEXT MODE | trace={intent_tag}]
            Here’s a clean plan:
            1) Clarify inputs/outputs.
            2) Choose a minimal interface (single request, mode routing).
            3) Add constraints for code (lint/tests) and retry loop.
            4) Keep one shared latent state, two decoding heads.
            If you share your target environment (OpenAI API? local model?), I can wire it in.
            """).strip()

        # code mode
        # Return a small, realistic code sample template
        # (This is just a demonstrative snippet.)
        return textwrap.dedent(f'''
        # [CODE MODE | trace={intent_tag}]
        def generate_text_and_code(prompt: str) -> dict:
            """
            Simple facade that decides which modality to generate.
            This is where you'd call your actual LLM(s).
            """
            p = prompt.lower()
            if any(k in p for k in ["python", "implement", "function", "class", "typescript"]):
                return {{"mode": "code", "content": "<call your code head here>"}}
            return {{"mode": "text", "content": "<call your text head here>"}}

        if __name__ == "__main__":
            print(generate_text_and_code("Write Python code to compute factorial."))
        ''').strip()

    # ---------------------------
    # Code validation hooks
    # ---------------------------
    def lint_python(self, code: str) -> List[str]:
        """
        Lightweight linter: structural checks without external deps.
        Replace with ruff/flake8 in real use.
        """
        issues = []
        if "def " not in code and "class " not in code:
            issues.append("No function/class definition found.")
        if "\t" in code:
            issues.append("Tab characters detected; use spaces.")
        if re.search(r"\bTODO\b", code, re.I):
            issues.append("Contains TODO; ensure it's implemented.")
        return issues

    def unit_test_code(self, code: str) -> Tuple[bool, str]:
        """
        Ultra-minimal exec-based smoke test.
        In real systems, run in a sandbox.
        """
        try:
            ns: Dict[str, Any] = {}
            exec(code, ns, ns)
            return True, "Smoke test passed (exec succeeded)."
        except Exception as e:
            return False, f"Smoke test failed: {type(e).__name__}: {e}"

    def validate_code(self, code: str, retry: int = 1) -> str:
        """
        If lint/test fails, ask for regeneration (conceptually).
        Here: we just append a safe note and return.
        """
        issues = self.lint_python(code)
        ok, detail = self.unit_test_code(code)
        if issues or not ok:
            # Conceptual retry strategy:
            # In a real loop you'd call the model again with the error context.
            return code + "\n\n# NOTE: Validation triggered:\n# " + (
                "\n# ".join(issues + [detail])
            )
        return code

    # ---------------------------
    # Public API
    # ---------------------------
    def generate(self, req: GenerationRequest) -> Dict[str, Any]:
        # route
        mode = req.mode
        if req.metadata and "auto_intent" in req.metadata and req.metadata["auto_intent"]:
            mode = self._detect_intent(req.prompt)

        self.state.route(mode)

        messages = self._build_messages(req)
        raw = self.generate_stub(messages, mode=mode, req=req)

        if mode == "code":
            raw = self.validate_code(raw)

        return {
            "mode": mode,
            "state": self.state.to_dict(),  # shows routing/latent preview
            "output": raw,
        }

    def generate_both(self, prompt: str, **kwargs) -> Dict[str, Any]:
        """
        Pipeline: produce text explanation + code artifact from one prompt.
        You can refine this so code references the explanation.
        """
        text_req = GenerationRequest(prompt=prompt, mode="text", **kwargs)
        code_req = GenerationRequest(prompt=prompt, mode="code", **kwargs)

        text_out = self.generate(text_req)
        code_out = self.generate(code_req)

        # Optional: stitch outputs
        stitched = {
            "explanation": text_out["output"],
            "code": code_out["output"],
        }
        return stitched


# ---------------------------
# Example usage
# ---------------------------
if __name__ == "__main__":
    llm = UnifiedTextCodeLLM(seed=42)

    prompt1 = "Explain how to design an LLM that generates both text and code."
    print(json.dumps(llm.generate_both(prompt1, max_tokens=180, temperature=0.6), indent=2))

    prompt2 = "Write Python code for factorial with input validation."
    print(json.dumps(llm.generate_both(prompt2, max_tokens=180, temperature=0.4), indent=2))
