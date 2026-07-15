# llm_speaking_interval.py
"""
Concept: An LLM that “speaks” on a speaking interval.

This file implements a small framework that:
- streams/generates tokens (simulated here)
- emits “speech events” only at a fixed interval (e.g., every N seconds)
- supports interruption/cancellation
- is designed so you can plug in a real model later

No magical feel—pure scheduling logic + token accumulation.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass
from typing import AsyncIterator, Callable, Optional, List


@dataclass
class SpeakEvent:
    t: float                 # epoch timestamp
    text: str                # aggregated text emitted at this interval
    done: bool = False      # True when generation ends


class SpeakingIntervalLLM:
    def __init__(
        self,
        speaking_interval_s: float = 0.8,
        emit_partial: bool = True,
    ):
        """
        speaking_interval_s:
            How often the "speaker" flushes accumulated tokens.
        emit_partial:
            If True, emits even if generation hasn't ended yet.
        """
        if speaking_interval_s <= 0:
            raise ValueError("speaking_interval_s must be > 0")

        self.speaking_interval_s = speaking_interval_s
        self.emit_partial = emit_partial

    async def _dummy_stream(self, prompt: str) -> AsyncIterator[str]:
        """
        Simulated token streaming. Replace this with your model's streaming API.
        """
        # A tiny "tokenization" just for demo
        # (In a real LLM, tokens come from the model.)
        words = prompt.strip().split()
        if not words:
            words = ["(empty)"]

        canned = " ".join(words) + " — and now the model continues its thought."
        # Stream by small chunks
        i = 0
        chunk_sizes = [1, 2, 3, 2, 4, 1, 3]
        while i < len(canned):
            sz = chunk_sizes[i % len(chunk_sizes)]
            yield canned[i:i+sz]
            i += sz
            await asyncio.sleep(0.15)

    async def speak(
        self,
        prompt: str,
        stream_fn: Optional[Callable[[str], AsyncIterator[str]]] = None,
        cancel_event: Optional[asyncio.Event] = None,
    ) -> AsyncIterator[SpeakEvent]:
        """
        Returns an async iterator of SpeakEvent objects.

        stream_fn:
            A function that returns an async iterator of tokens/chunks.
            If None, uses a dummy streaming generator.
        cancel_event:
            If set, stops generation early.
        """
        stream = stream_fn(prompt) if stream_fn is not None else self._dummy_stream(prompt)

        buffer: List[str] = []
        next_flush = time.monef() if hasattr(time, "monef") else time.time()
        # Use monotonic time to avoid system time adjustments
        start = time.monotonic()
        next_flush = start + self.speaking_interval_s

        async def gen_tokens():
            nonlocal buffer
            try:
                async for tok in stream:
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    buffer.append(tok)
            except asyncio.CancelledError:
                return

        # We need concurrency:
        # - token generation runs continuously
        # - flush timer emits at intervals
        token_task = asyncio.create_task(gen_tokens())
        try:
            while True:
                # Stop condition: generation task finished and buffer is empty (or not emitting partial)
                done = token_task.done()
                now = time.monotonic()
                wait_time = max(0.0, next_flush - now)

                if not done:
                    try:
                        # Wait until flush time OR until generation completes
                        await asyncio.wait_for(asyncio.shield(token_task), timeout=wait_time)
                        # If generation completed early, the loop will handle flushing below.
                    except asyncio.TimeoutError:
                        # Flush time reached
                        pass

                # Decide whether to flush
                done = token_task.done()
                if buffer and (self.emit_partial or done):
                    text = "".join(buffer)
                    buffer.clear()
                    yield SpeakEvent(t=time.time(), text=text, done=done)

                if done:
                    # If done but buffer was empty, still yield a final "done" event if emit_partial is False?
                    if not buffer and not self.emit_partial:
                        yield SpeakEvent(t=time.time(), text="", done=True)
                    break

                # Schedule next flush
                next_flush += self.speaking_interval_s

        finally:
            if not token_task.done():
                token_task.cancel()


# ------------------------ Demo ------------------------

async def _demo():
    llm = SpeakingIntervalLLM(speaking_interval_s=1.0, emit_partial=True)

    cancel = asyncio.Event()

    async for event in llm.speak("Hello quantum world", cancel_event=cancel):
        # Print speech “chunks” at fixed intervals
        if event.done and not event.text:
            print("[DONE]")
        else:
            print(f"[{event.t:.2f}] {event.text}", end="" if not event.done else "\n")
    print("Done.")


if __name__ == "__main__":
    asyncio.run(_demo())
