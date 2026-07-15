"""
llm_vocal_wavelength.py

Concept: an LLM "emits" an output as a spoken waveform whose
spectral content is treated as a "vocal wavelength encoding"
of tokens in a latent quantum-like space.

This is a *game/creative* simulation:
- We map tokens -> target frequencies (wavelengths).
- We synthesize a waveform (time-domain audio buffer).
- We optionally "decode" by analyzing the spectrum.

No external models are used. Replace the toy tokenization/
mapping with a real LLM later.

Run:
    python llm_vocal_wavelength.py
Optional:
    python llm_vocal_wavelength.py --save out.wav
"""

from __future__ import annotations

import argparse
import math
import numpy as np

# Optional audio export
try:
    import wave
except ImportError:
    wave = None


# ----------------------------
# Utilities
# ----------------------------

def hz_to_wavelength(hz: float, c: float = 343.0) -> float:
    """Wavelength (meters) from frequency (Hz), using speed of sound."""
    return c / max(hz, 1e-9)


def tokenize(text: str) -> list[str]:
    """
    Toy tokenizer: splits into "words" and "characters".
    Replace with your actual LLM tokenizer.
    """
    text = text.strip()
    if not text:
        return []
    # Simple mixed strategy
    parts = []
    for word in text.split():
        parts.append(word)
    return parts


# ----------------------------
# Core: Vocal Wavelength Encoder/Decoder (Toy)
# ----------------------------

class VocalWavelengthLLM:
    """
    A conceptual model where "LLM tokens" correspond to a spectral set
    of vocal frequencies/wavelengths.
    """

    def __init__(
        self,
        sample_rate: int = 48_000,
        duration_s: float = 1.2,
        base_hz: float = 180.0,
        hz_span: float = 900.0,
        window: str = "hann",
        seed: int = 1337,
    ):
        self.sample_rate = sample_rate
        self.duration_s = duration_s
        self.base_hz = base_hz
        self.hz_span = hz_span
        self.window = window
        self.rng = np.random.default_rng(seed)

    def _token_to_latent_index(self, token: str) -> int:
        """
        Convert token to a stable index. Uses hashing for determinism.
        """
        # Deterministic-ish hash: stable across runs (within Python process),
        # but Python's built-in hash is randomized per process by default.
        # We'll use a simple stable hash.
        h = 2166136261
        for ch in token:
            h = (h ^ ord(ch)) * 16777619
            h &= 0xFFFFFFFF
        return h

    def _index_to_frequency(self, idx: int) -> float:
        """
        Map a token index to a "vocal frequency" in [base_hz, base_hz+hz_span].
        """
        # Use modular arithmetic to fold index into a spectral band
        band = self.base_hz + (idx % 10_000) / 10_000.0 * self.hz_span
        # Add slight nonlinearity so adjacent tokens feel different
        return band * (1.0 + 0.03 * math.sin(2 * math.pi * (idx % 997) / 997.0))

    def encode_to_waveform(self, text: str) -> tuple[np.ndarray, dict]:
        """
        Produce a waveform whose spectral peaks encode the token frequencies.
        """
        tokens = tokenize(text)

        N = int(self.sample_rate * self.duration_s)
        t = np.arange(N) / self.sample_rate
        y = np.zeros_like(t, dtype=np.float64)

        # If no tokens, return silence
        if not tokens:
            return y.astype(np.float32), {
                "tokens": [],
                "token_freqs_hz": [],
                "token_wavelengths_m": [],
            }

        # Spread token durations across the full clip
        # (toy time-division multiplexing)
        K = len(tokens)
        seg_len = N // K

        token_freqs = []
        token_wavelengths = []

        for i, tok in enumerate(tokens):
            idx = self._token_to_latent_index(tok)
            f = self._index_to_frequency(idx)
            wl = hz_to_wavelength(f)

            token_freqs.append(f)
            token_wavelengths.append(wl)

            start = i * seg_len
            end = (i + 1) * seg_len if i < K - 1 else N
            tt = t[start:end]

            # Add a simple "vocal-like" form:
            # fundamental + a couple harmonics, with amplitude decay
            amp = 0.55 / (1.0 + i)
            env = np.exp(-3.0 * (tt - tt[0]) / max(tt[-1] - tt[0] + 1e-9, 1e-9))

            # A deterministic "phase" derived from token index
            phi = 2 * math.pi * ((idx % 10_000) / 10_000.0)

            # Mixture: fundamental + harmonics (keeps it speech-ish)
            y[start:end] += amp * env * (
                0.70 * np.sin(2 * np.pi * f * tt + phi) +
                0.22 * np.sin(2 * np.pi * 2 * f * tt + 0.7 * phi) +
                0.08 * np.sin(2 * np.pi * 3 * f * tt + 1.3 * phi)
            )

        # Normalize
        max_abs = np.max(np.abs(y)) + 1e-12
        y = y / max_abs * 0.9
        return y.astype(np.float32), {
            "tokens": tokens,
            "token_freqs_hz": token_freqs,
            "token_wavelengths_m": token_wavelengths,
        }

    def decode_from_waveform(self, waveform: np.ndarray, k_peaks: int = 8) -> dict:
        """
        Toy decoder: detect spectral peaks and convert them back to wavelengths.
        """
        x = waveform.astype(np.float64)
        N = len(x)

        if N < 32:
            return {"peak_freqs_hz": [], "peak_wavelengths_m": []}

        # Window & FFT
        if self.window == "hann":
            w = np.hanning(N)
        else:
            w = np.ones(N)

        X = np.fft.rfft(x * w)
        mag = np.abs(X)

        freqs = np.fft.rfftfreq(N, d=1.0 / self.sample_rate)

        # Ignore DC and very low frequencies
        valid = freqs > 50.0
        freqs_valid = freqs[valid]
        mag_valid = mag[valid]

        # Find top peaks
        if len(mag_valid) == 0:
            return {"peak_freqs_hz": [], "peak_wavelengths_m": []}

        # Simple peak selection by top magnitude
        peak_idx = np.argsort(mag_valid)[-k_peaks:]
        peak_freqs = freqs_valid[peak_idx]
        peak_freqs = np.sort(peak_freqs)

        peak_wavelengths = [hz_to_wavelength(f) for f in peak_freqs]

        return {
            "peak_freqs_hz": peak_freqs.tolist(),
            "peak_wavelengths_m": peak_wavelengths,
        }


# ----------------------------
# Audio Export (optional)
# ----------------------------

def save_wav(path: str, waveform: np.ndarray, sample_rate: int = 48_000):
    if wave is None:
        raise RuntimeError("wave module not available; cannot save WAV.")
    x = waveform
    x16 = np.clip(x, -1.0, 1.0)
    x16 = (x16 * 32767.0).astype(np.int16)

    with wave.open(path, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)  # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(x16.tobytes())


# ----------------------------
# CLI Demo
# ----------------------------

def main():
    parser = argparse.ArgumentParser(description="Conceptual LLM vocal wavelength encoder.")
    parser.add_argument("--text", type=str, default="I speak in wavelengths, and tokens become harmonics.")
    parser.add_argument("--save", type=str, default="", help="Optional path to save WAV, e.g., out.wav")
    parser.add_argument("--duration", type=float, default=1.2, help="Clip duration in seconds.")
    args = parser.parse_args()

    model = VocalWavelengthLLM(duration_s=args.duration)

    waveform, info = model.encode_to_waveform(args.text)

    print("=== Encoded Tokens ===")
    print(info["tokens"])
    print("\n=== Token Frequencies (Hz) & Wavelengths (m) ===")
    for tok, f, wl in zip(info["tokens"], info["token_freqs_hz"], info["token_wavelengths_m"]):
        print(f"token={tok!r:>12}  freq={f:8.2f} Hz  wavelength={wl:7.4f} m")

    decoded = model.decode_from_waveform(waveform, k_peaks=10)
    print("\n=== Decoded Peak Frequencies (Toy) ===")
    for f, wl in zip(decoded["peak_freqs_hz"], decoded["peak_wavelengths_m"]):
        print(f"peak={f:8.2f} Hz  wavelength={wl:7.4f} m")

    if args.save:
        save_wav(args.save, waveform, sample_rate=model.sample_rate)
        print(f"\nSaved WAV to: {args.save}")

if __name__ == "__main__":
    main()
