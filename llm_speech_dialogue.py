#!/usr/bin/env python3
"""
A minimal “LLM using a speech dialogue” concept demo.

This is NOT a real LLM implementation. It models:
- turn-based dialogue
- a lightweight “language model” stub that generates text
- optional text-to-speech hooks (purely optional / placeholder)
- clean, game-dev friendly structure

Run:
  python llm_speech_dialogue.py
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Iterable
import time
import textwrap


# -----------------------------
# Data structures
# -----------------------------

@dataclass
class Message:
    role: str  # "user" | "assistant" | "system"
    content: str
    ts: float = field(default_factory=time.time)


@dataclass
class DialogueState:
    system_prompt: str
    messages: List[Message] = field(default_factory=list)

    def add(self, role: str, content: str) -> None:
        self.messages.append(Message(role=role, content=content))

    def transcript(self) -> List[Dict[str, str]]:
        return [{"role": m.role, "content": m.content} for m in self.messages]


# -----------------------------
# “LLM” stub (conceptual)
# -----------------------------

class ConceptualLLM:
    """
    A tiny conceptual language model:
    - Reads dialogue context
    - Produces a response using simple heuristics
    - Designed to be replaced by a real LLM API later
    """

    def __init__(self, name: str = "ConceptualLLM"):
        self.name = name

    def _extract_last_user_utterance(self, dialogue: DialogueState) -> str:
        for m in reversed(dialogue.messages):
            if m.role == "user":
                return m.content.strip()
        return ""

    def _detect_intent(self, user_text: str) -> str:
        t = user_text.lower()
        if any(k in t for k in ["hello", "hi", "hey"]):
            return "greeting"
        if any(k in t for k in ["help", "what can you do", "commands"]):
            return "help"
        if any(k in t for k in ["time", "date"]):
            return "time"
        if any(k in t for k in ["joke", "funny"]):
            return "joke"
        return "general"

    def generate(self, dialogue: DialogueState) -> str:
        user_text = self._extract_last_user_utterance(dialogue)
        intent = self._detect_intent(user_text)

        # A few “speech dialogue” style outputs with brevity + clarity.
        if intent == "greeting":
            return "Hi—what would you like to talk about today?"
        if intent == "help":
            return (
                "I can hold a conversation. Try asking a question, giving a prompt, "
                "or saying what you want to accomplish."
            )
        if intent == "time":
            now = time.strftime("%H:%M")
            return f"It’s currently around {now}. Want the full date too?"
        if intent == "joke":
            return "Why did the developer go broke? Because they used up all their cache."
        # General response: echo + guide.
        # (Replace this with a real model later.)
        return (
            f"I heard you: “{user_text}”. "
            "Tell me what outcome you want—answer, summary, or next steps?"
        )


# -----------------------------
# Speech dialogue “driver”
# -----------------------------

def speak(text: str, enabled: bool = False) -> None:
    """
    Optional placeholder text-to-speech.
    For real TTS, integrate pyttsx3, gTTS, or OS TTS.
    """
    print(f"\nAssistant (speech): {text}")
    if enabled:
        # Placeholder: implement TTS in your environment if desired.
        # Example with pyttsx3:
        #   import pyttsx3; engine.say(text); engine.runAndWait()
        pass


def wrap_print(prefix: str, text: str, width: int = 78) -> None:
    wrapped = "\n".join(textwrap.wrap(text, width=width))
    print(f"{prefix}{wrapped}")


def run_dialogue(
    system_prompt: str = "You are a helpful conversational assistant.",
    tts_enabled: bool = False,
) -> None:
    llm = ConceptualLLM()
    state = DialogueState(system_prompt=system_prompt)

    # Add system prompt as internal context (conceptually)
    state.add("system", system_prompt)

    wrap_print("System: ", system_prompt)
    print("\nStart speaking (type). Commands: /exit, /reset")

    while True:
        user = input("\nYou: ").strip()

        if not user:
            continue
        if user.lower() == "/exit":
            print("\nConversation ended.")
            break
        if user.lower() == "/reset":
            state = DialogueState(system_prompt=system_prompt)
            state.add("system", system_prompt)
            print("\nState reset.")
            continue

        state.add("user", user)

        # “Generate” assistant response
        assistant_text = llm.generate(state)
        state.add("assistant", assistant_text)

        # Display + optional speech
        wrap_print("Assistant: ", assistant_text)
        speak(assistant_text, enabled=tts_enabled)


# -----------------------------
# Entry point
# -----------------------------

if __name__ == "__main__":
    # Set True if you add a real TTS backend
    run_dialogue(tts_enabled=False)
