# dynamic_memory_speech_llm.py
# -*- coding: utf-8 -*-

"""
Dynamic Memory Model Reasoning with Speech (Toy Framework)

Concept:
- The "LLM" is represented by a generator stub (plug in your real LLM later).
- Reasoning is done in a loop: PLAN -> RETRIEVE MEMORY -> GENERATE -> STORE.
- Dynamic memory:
    - Working memory (short-term, recency-based)
    - Vector memory (long-term, similarity-based) using simple embeddings placeholder
      (replace with real embeddings for production).

Speech:
- Optional microphone input (speech_recognition)
- Optional text-to-speech output (pyttsx3)

This file is game-design/agent-design flavored but fully functional as a local prototype.
"""

from __future__ import annotations

import os
import time
import json
import math
import queue
import threading
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple

import numpy as np

# ----------------------------
# Optional speech dependencies
# ----------------------------
try:
    import pyttsx3  # text-to-speech
except Exception:
    pyttsx3 = None

try:
    import speech_recognition as sr  # speech-to-text
except Exception:
    sr = None


# ----------------------------
# Utilities
# ----------------------------
def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    denom = (np.linalg.norm(a) * np.linalg.norm(b)) + 1e-12
    return float(np.dot(a, b) / denom)


def simple_hash_embedding(text: str, dim: int = 384) -> np.ndarray:
    """
    Toy embedding: deterministic random-ish vector based on character hashing.
    Replace with a real embedding model for better memory retrieval.
    """
    v = np.zeros(dim, dtype=np.float32)
    # Very small "semantic" signal: hash n-grams buckets
    for i in range(max(0, len(text) - 2)):
        tri = text[i:i+3]
        h = hash(tri) % dim
        v[h] += 1.0
    # normalize
    norm = np.linalg.norm(v) + 1e-12
    return (v / norm).astype(np.float32)


# ----------------------------
# Dynamic Memory Model
# ----------------------------
@dataclass
class MemoryItem:
    mem_id: str
    role: str  # "user" / "assistant" / "system" / "fact" / etc.
    content: str
    embedding: np.ndarray
    created_at: float
    importance: float = 1.0
    tags: List[str] = field(default_factory=list)

    # "Dynamic recall weight" for retrieval.
    def score_with(self, query_emb: np.ndarray, now: float) -> float:
        sim = cosine_sim(self.embedding, query_emb)
        age = now - self.created_at
        # Recency decay (exponential)
        recency = math.exp(-age / 3600.0)  # 1 hour half-ish scale
        # Importance boost
        return sim * (0.35 + 0.65 * recency) + 0.1 * self.importance


class DynamicMemory:
    """
    - Working memory: recent turns kept in RAM.
    - Long-term memory: stored as embeddings in a local JSONL file.
    """

    def __init__(self, store_path: str = "memory_store.jsonl", dim: int = 384):
        self.store_path = store_path
        self.dim = dim

        # In-memory caches
        self.working: List[Dict[str, Any]] = []
        self.long_term: List[MemoryItem] = []
        self._load_long_term()

    def _load_long_term(self) -> None:
        if not os.path.exists(self.store_path):
            return
        try:
            with open(self.store_path, "r", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    emb = np.array(obj["embedding"], dtype=np.float32)
                    self.long_term.append(
                        MemoryItem(
                            mem_id=obj["mem_id"],
                            role=obj["role"],
                            content=obj["content"],
                            embedding=emb,
                            created_at=obj["created_at"],
                            importance=obj.get("importance", 1.0),
                            tags=obj.get("tags", []),
                        )
                    )
        except Exception as e:
            print(f"[Memory] Failed to load memory store: {e}")

    def _persist_item(self, item: MemoryItem) -> None:
        obj = {
            "mem_id": item.mem_id,
            "role": item.role,
            "content": item.content,
            "embedding": item.embedding.tolist(),
            "created_at": item.created_at,
            "importance": item.importance,
            "tags": item.tags,
        }
        with open(self.store_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    def add_working(self, role: str, content: str, tags: Optional[List[str]] = None) -> None:
        self.working.append({"role": role, "content": content, "tags": tags or [], "t": time.time()})
        # keep working small
        if len(self.working) > 20:
            self.working = self.working[-20:]

    def add_long_term(
        self,
        role: str,
        content: str,
        importance: float = 1.0,
        tags: Optional[List[str]] = None,
    ) -> MemoryItem:
        tags = tags or []
        emb = simple_hash_embedding(content, dim=self.dim)
        item = MemoryItem(
            mem_id=f"m_{int(time.time()*1000)}_{np.random.randint(0, 99999)}",
            role=role,
            content=content,
            embedding=emb,
            created_at=time.time(),
            importance=importance,
            tags=tags,
        )
        self.long_term.append(item)
        self._persist_item(item)
        return item

    def retrieve(
        self,
        query: str,
        k: int = 6,
        tag_filter: Optional[List[str]] = None,
    ) -> List[MemoryItem]:
        now = time.time()
        q_emb = simple_hash_embedding(query, dim=self.dim)

        scored: List[Tuple[float, MemoryItem]] = []
        for item in self.long_term:
            if tag_filter:
                if not any(t in item.tags for t in tag_filter):
                    continue
            scored.append((item.score_with(q_emb, now), item))

        scored.sort(key=lambda x: x[0], reverse=True)
        top = [item for _, item in scored[:k]]
        return top


# ----------------------------
# LLM Stub (Plug-in point)
# ----------------------------
class LLMEngine:
    """
    Toy "LLM" interface.
    Replace generate() with a call to a real model (OpenAI, local, etc.).
    """

    def __init__(self, style: str = "neutral"):
        self.style = style

    def generate(self, messages: List[Dict[str, str]], temperature: float = 0.6) -> str:
        """
        Very small deterministic-ish response using last user content.
        Replace with actual LLM call.
        """
        last_user = None
        for m in reversed(messages):
            if m["role"] == "user":
                last_user = m["content"]
                break

        # A "reasoning-like" response structure.
        if last_user is None:
            return "I didn't catch that. Could you repeat?"
        # Toy: reflect + ask a clarifying question.
        return (
            "Plan: I will consult your dynamic memories, then respond.\n"
            f"Answer: You said: {last_user!r}\n"
            "Clarify: What outcome do you want—more detail, a shorter version, or code?"
        )


# ----------------------------
# Dynamic Memory Reasoning Agent
# ----------------------------
@dataclass
class AgentConfig:
    memory_k: int = 6
    working_context_turns: int = 6
    store_threshold_tokens: int = 60  # store longer user/assistant messages
    temperature: float = 0.6


class DynamicMemoryAgent:
    def __init__(
        self,
        llm: LLMEngine,
        memory: DynamicMemory,
        config: AgentConfig = AgentConfig(),
    ):
        self.llm = llm
        self.memory = memory
        self.config = config

    def _make_plan(self, user_text: str, retrieved: List[MemoryItem]) -> str:
        # Toy plan: use retrieved memory tags/content.
        mem_summ = " | ".join([m.content[:80] for m in retrieved]) if retrieved else "none"
        return (
            "Plan:\n"
            "- Interpret intent\n"
            "- Retrieve relevant long-term memories\n"
            "- Synthesize response consistent with stored facts\n"
            f"- Retrieved: {mem_summ}\n"
        )

    def _messages_for_generation(
        self,
        user_text: str,
        retrieved: List[MemoryItem],
    ) -> List[Dict[str, str]]:
        # Working context
        working_tail = self.memory.working[-self.config.working_context_turns :]

        system_prompt = (
            "You are a dynamic-memory reasoning agent.\n"
            "You must use retrieved memories when relevant.\n"
            "Keep responses coherent and practical.\n"
        )

        retrieved_block = "\n".join(
            [f"- ({m.role}) {m.content}" for m in retrieved]
        ) or "- none"

        messages: List[Dict[str, str]] = [{"role": "system", "content": system_prompt}]

        messages.append(
            {"role": "system", "content": f"Retrieved Memories:\n{retrieved_block}"}
        )

        # Working turns
        for t in working_tail:
            messages.append({"role": "user" if t["role"] == "user" else "assistant", "content": t["content"]})

        # User
        messages.append({"role": "user", "content": user_text})
        return messages

    def _should_store(self, text: str) -> bool:
        # crude token approximation: 1 token ~ 4 chars
        approx_tokens = max(1, len(text) // 4)
        return approx_tokens >= self.config.store_threshold_tokens

    def respond(self, user_text: str) -> str:
        # 1) Working update
        self.memory.add_working("user", user_text)

        # 2) Retrieve long-term memories dynamically
        retrieved = self.memory.retrieve(user_text, k=self.config.memory_k)

        # 3) Plan (kept internal, but can be included to the model if you want)
        plan = self._make_plan(user_text, retrieved)

        # 4) Generate
        messages = self._messages_for_generation(user_text, retrieved)
        messages.insert(1, {"role": "system", "content": plan})

        answer = self.llm.generate(messages, temperature=self.config.temperature)

        # 5) Store working/long-term
        self.memory.add_working("assistant", answer)

        if self._should_store(user_text):
            # Store user intent/fact-like content
            self.memory.add_long_term(
                role="user",
                content=user_text.strip(),
                importance=1.2,
                tags=["user_pref", "context"],
            )

        if self._should_store(answer):
            # Store useful assistant responses as future retrieval fuel
            self.memory.add_long_term(
                role="assistant",
                content=answer.strip(),
                importance=1.0,
                tags=["answer", "knowledge"],
            )

        return answer


# ----------------------------
# Speech I/O
# ----------------------------
class SpeechIO:
    def __init__(self, enable_tts: bool = True, enable_stt: bool = True, tts_rate: int = 175):
        self.enable_tts = enable_tts and (pyttsx3 is not None)
        self.enable_stt = enable_stt and (sr is not None)

        self._tts_engine = None
        if self.enable_tts:
            self._tts_engine = pyttsx3.init()
            self._tts_engine.setProperty("rate", tts_rate)
            self._tts_engine.setProperty("volume", 1.0)

        self._recognizer = None
        self._mic = None
        if self.enable_stt:
            self._recognizer = sr.Recognizer()
            self._mic = sr.Microphone()

    def speak(self, text: str) -> None:
        if not self.enable_tts:
            return
        try:
            self._tts_engine.say(text)
            self._tts_engine.runAndWait()
        except Exception as e:
            print(f"[TTS] failed: {e}")

    def listen(self, timeout: int = 5, phrase_time_limit: int = 10) -> Optional[str]:
        if not self.enable_stt:
            return None
        with self._mic as source:
            self._recognizer.adjust_for_ambient_noise(source, duration=0.3)
            try:
                audio = self._recognizer.listen(source, timeout=timeout, phrase_time_limit=phrase_time_limit)
                text = self._recognizer.recognize_google(audio)
                return text
            except Exception:
                return None


# ----------------------------
# Main loop
# ----------------------------
def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--memory", type=str, default="memory_store.jsonl", help="Long-term memory store path")
    parser.add_argument("--no-speech", action="store_true", help="Disable speech I/O entirely")
    parser.add_argument("--k", type=int, default=6, help="Number of memories to retrieve")
    args = parser.parse_args()

    enable_speech = not args.no_speech
    speech = SpeechIO(enable_tts=enable_speech, enable_stt=enable_speech)

    memory = DynamicMemory(store_path=args.memory, dim=384)
    llm = LLMEngine(style="rin/Leon-ish")
    agent = DynamicMemoryAgent(
        llm=llm,
        memory=memory,
        config=AgentConfig(memory_k=args.k),
    )

    print("DynamicMemoryAgent ready.")
    print("Type a message, or speak (if speech enabled).")
    print("Commands: /quit, /clear_memory")

    while True:
        user_text = None

        # If speech enabled, try to listen briefly; otherwise use text input.
        if speech.enable_stt:
            print("\n[Listening...] (or type instead)")
            # Simple: allow either typed input or fallback if speech fails
            typed = input("(press Enter to listen, or type your text): ").strip()
            if typed:
                user_text = typed
            else:
                user_text = speech.listen(timeout=5, phrase_time_limit=10)

        if not user_text:
            user_text = input("\nYou: ").strip()

        if not user_text:
            continue

        if user_text.strip().lower() in ["/quit", "quit", "exit"]:
            break

        if user_text.strip().lower() == "/clear_memory":
            # Clear memory store + working memory
            try:
                if os.path.exists(args.memory):
                    os.remove(args.memory)
            except Exception as e:
                print(f"[Memory] clear failed: {e}")
            memory.working.clear()
            memory.long_term.clear()
            print("Memory cleared.")
            continue

        answer = agent.respond(user_text)
        print(f"\nAssistant:\n{answer}")

        if speech.enable_tts:
            speech.speak(answer)

    print("Bye.")


if __name__ == "__main__":
    main()
