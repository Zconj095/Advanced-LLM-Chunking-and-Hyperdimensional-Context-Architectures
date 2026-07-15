"""
spoken_llm.py

A minimal “spoken-form communication” LLM concept prototype.

What it does:
- Captures spoken audio (microphone) -> transcribes to text
- Feeds text to an LLM (stubbed here; plug in your provider)
- Produces a spoken response (text -> speech)
- Keeps simple conversation state

Notes:
- This is a concept file: the LLM portion is intentionally abstract.
- Install dependencies (optional, based on your I/O choices):
    pip install openai speechrecognition pyttsx3 pyaudio
  (SpeechRecognition/pyaudio installation varies by OS.)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Dict, Optional, Callable
import os
import time

# ----------------------------
# Conversation “spoken protocol”
# ----------------------------

@dataclass
class Turn:
    speaker: str  # "user" | "assistant"
    text: str
    ts: float = field(default_factory=time.time)


@dataclass
class ConversationState:
    turns: List[Turn] = field(default_factory=list)
    system_prompt: str = (
        "You are a helpful spoken assistant. Keep responses concise and conversational."
    )

    def add(self, speaker: str, text: str) -> None:
        self.turns.append(Turn(speaker=speaker, text=text))

    def build_messages(self) -> List[Dict[str, str]]:
        messages = [{"role": "system", "content": self.system_prompt}]
        for t in self.turns[-20:]:
            role = "user" if t.speaker == "user" else "assistant"
            messages.append({"role": role, "content": t.text})
        return messages


# ----------------------------
# Speech-to-text (STT)
# ----------------------------

class SpeechRecognizer:
    """
    Conceptual STT interface.
    Implementations can use:
    - Google Speech via speech_recognition
    - Whisper
    - Offline engines
    """

    def __init__(self):
        try:
            import speech_recognition as sr  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "speech_recognition is required for microphone input. "
                "Install: pip install speechrecognition pyaudio"
            ) from e
        self.sr = sr
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()

    def listen_and_transcribe(
        self,
        phrase_time_limit: Optional[int] = 8,
        language: str = "en-US",
    ) -> str:
        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=0.5)
            audio = self.recognizer.listen(source, phrase_time_limit=phrase_time_limit)
        # Use Google Web Speech as a default example
        return self.recognizer.recognize_google(audio, language=language)


# ----------------------------
# Text-to-speech (TTS)
# ----------------------------

class Speaker:
    """
    Conceptual TTS interface.
    This uses pyttsx3 (offline-ish). Swap with a neural TTS if desired.
    """

    def __init__(self, rate: int = 185):
        try:
            import pyttsx3  # type: ignore
        except Exception as e:
            raise RuntimeError(
                "pyttsx3 is required for TTS. Install: pip install pyttsx3"
            ) from e
        self.engine = pyttsx3.init()
        self.engine.setProperty("rate", rate)

    def speak(self, text: str) -> None:
        self.engine.say(text)
        self.engine.runAndWait()


# ----------------------------
# LLM “spoken” core
# ----------------------------

class SpokenLLM:
    """
    The LLM core transforms transcribed user speech text -> assistant text.
    Replace `_call_llm` with your actual model/provider call.
    """

    def __init__(self, state: Optional[ConversationState] = None,
                 llm_callable: Optional[Callable[[List[Dict[str, str]]], str]] = None):
        self.state = state or ConversationState()
        self.llm_callable = llm_callable or self._call_llm_stub

    def _call_llm_stub(self, messages: List[Dict[str, str]]) -> str:
        """
        Stub response generator.
        Replace with a real LLM call.

        Example:
        - return messages[-1]["content"] ... (not smart, just placeholder)
        """
        user_text = messages[-1]["content"] if messages else ""
        return (
            "I heard you say: "
            f"{user_text!r}. "
            "If you want, ask a clearer question and I’ll respond."
        )

    def respond(self, user_speech_text: str) -> str:
        self.state.add("user", user_speech_text)
        messages = self.state.build_messages()
        assistant_text = self.llm_callable(messages)
        self.state.add("assistant", assistant_text)
        return assistant_text


# ----------------------------
# Orchestrator: speech in -> text -> LLM -> speech out
# ----------------------------

def main():
    """
    Run a simple spoken loop:
      (mic) user speaks -> (STT) text -> (LLM) -> (TTS) assistant speaks
    """
    # Choose whichever I/O you can support.
    # If you don't have microphone support, you can replace STT with input().
    stt = SpeechRecognizer()
    tts = Speaker()
    core = SpokenLLM()

    print("SpokenLLM is running. Speak into the mic. Press Ctrl+C to exit.")
    while True:
        try:
            user_text = stt.listen_and_transcribe(phrase_time_limit=10)
            if not user_text.strip():
                continue
            print(f"[USER-TEXT] {user_text}")

            assistant_text = core.respond(user_text)
            print(f"[ASSISTANT-TEXT] {assistant_text}")

            tts.speak(assistant_text)

        except KeyboardInterrupt:
            print("\nExiting.")
            break
        except Exception as e:
            # Conceptually: degrade gracefully
            print(f"[ERROR] {e}")
            tts.speak("Sorry, I had trouble hearing that. Please repeat.")


if __name__ == "__main__":
    # Tip: For a quick concept test without mic/TTS, swap main() with a text loop.
    main()
