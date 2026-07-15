# temporal_vowel_llm.py
"""
Concept: An "LLM" that can recognize and understand a *temporal vowel sound*.
This is a game-design / research-prototype style implementation:
- It turns audio into log-mel features
- It learns temporal patterns and classifies vowel targets
- It also estimates a "phonetic timeline" (when vowel events occur)
- It includes a tiny "temporal recognition attention" module to emphasize
  temporal vowel dynamics rather than only static frames.

No magic: purely signal-processing + sequence modeling.
"""

from dataclasses import dataclass
from typing import Optional, Dict, Tuple, List

import math
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------
# Config
# ----------------------------
@dataclass
class VowelTemporalConfig:
    sample_rate: int = 16000
    n_mels: int = 80
    frame_ms: float = 25.0
    hop_ms: float = 10.0
    win_ms: float = 25.0

    # Model dims
    d_model: int = 256
    n_heads: int = 8
    num_layers: int = 6
    dim_ff: int = 1024
    dropout: float = 0.1

    # Temporal vowel segmentation / event heads
    # (e.g., probability of "vowel core" happening at each frame)
    event_head_temperature: float = 1.0

    # Classification targets (example: 5 vowels)
    # In real projects, expand/adjust based on dataset labels.
    num_vowel_classes: int = 5  # {a, e, i, o, u}


# ----------------------------
# Utility: differentiable-ish log-mel extractor
# (No torchaudio dependency; simple STFT + mel filterbank)
# ----------------------------
def hz_to_mel(hz: torch.Tensor) -> torch.Tensor:
    return 2595.0 * torch.log10(1.0 + hz / 700.0)


def mel_to_hz(mel: torch.Tensor) -> torch.Tensor:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def mel_filterbank(
    n_mels: int, n_fft: int, sample_rate: int, f_min: float = 0.0, f_max: Optional[float] = None
) -> torch.Tensor:
    if f_max is None:
        f_max = sample_rate / 2.0

    # Mel points
    m_min = hz_to_mel(torch.tensor(f_min))
    m_max = hz_to_mel(torch.tensor(f_max))
    m_pts = torch.linspace(m_min.item(), m_max.item(), n_mels + 2)
    f_pts = mel_to_hz(m_pts)

    # FFT bins
    freqs = torch.linspace(0, sample_rate / 2.0, n_fft // 2 + 1)

    fb = torch.zeros(n_mels, n_fft // 2 + 1)
    for i in range(n_mels):
        f_left, f_center, f_right = f_pts[i], f_pts[i + 1], f_pts[i + 2]
        # Triangular filters
        left = (freqs - f_left) / (f_center - f_left + 1e-9)
        right = (f_right - freqs) / (f_right - f_center + 1e-9)
        fb[i] = torch.clamp(torch.min(left, right), min=0.0)
    return fb


class LogMelExtractor(nn.Module):
    def __init__(self, cfg: VowelTemporalConfig):
        super().__init__()
        self.cfg = cfg

        n_fft = int(sample_rate_from_cfg(cfg) * (cfg.win_ms / 1000.0))
        # Ensure a reasonable minimum size; typical n_fft ~ 400 for 25ms @16k.
        n_fft = max(256, int(round(n_fft / 16.0)) * 16)
        self.n_fft = n_fft

        self.hop_length = int(round((cfg.hop_ms / 1000.0) * cfg.sample_rate))
        self.win_length = int(round((cfg.win_ms / 1000.0) * cfg.sample_rate))

        window = torch.hann_window(self.win_length)
        self.register_buffer("window", window, persistent=False)

        fb = mel_filterbank(cfg.n_mels, n_fft, cfg.sample_rate)
        self.register_buffer("mel_fb", fb, persistent=False)

    def forward(self, wav: torch.Tensor) -> torch.Tensor:
        """
        wav: (B, T) float32 audio
        returns: (B, F, t_frames) log-mel spectrogram
        """
        # STFT
        spec = torch.stft(
            wav,
            n_fft=self.n_fft,
            hop_length=self.hop_length,
            win_length=self.win_length,
            window=self.window,
            center=True,
            return_complex=True,
        )
        # Power
        power = (spec.abs() ** 2)  # (B, F, frames)

        # Mel projection
        mel = torch.einsum("mf,bft->bmt", self.mel_fb, power)

        # log compression
        log_mel = torch.log(mel + 1e-6)  # (B, n_mels, frames)
        return log_mel


def sample_rate_from_cfg(cfg: VowelTemporalConfig) -> int:
    return cfg.sample_rate


# ----------------------------
# Temporal vowel recognition module
# ----------------------------
class TemporalVowelAttention(nn.Module):
    """
    Emphasizes *temporal* vowel dynamics:
    - computes attention that can attend differently to early/middle/late frames
    - produces a temporally weighted representation
    """
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.1):
        super().__init__()
        self.n_heads = n_heads
        self.d_model = d_model

        assert d_model % n_heads == 0
        self.d_head = d_model // n_heads

        self.q = nn.Linear(d_model, d_model)
        self.k = nn.Linear(d_model, d_model)
        self.v = nn.Linear(d_model, d_model)

        self.out = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # Learnable temporal bias (temporal prior): encourages attention to "vowel core"
        # while allowing adaptation.
        self.temporal_bias = nn.Parameter(torch.zeros(n_heads))

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        x: (B, T, D)
        mask: (B, T) with 1 for valid positions else 0
        """
        B, T, D = x.shape

        Q = self.q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)  # (B, H, T, d)
        K = self.k(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        V = self.v(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)

        # scaled dot-product attention
        scores = (Q @ K.transpose(-2, -1)) / math.sqrt(self.d_head)  # (B, H, T, T)

        # Temporal prior bias: add head-dependent bias to encourage temporal selectivity.
        # (Game/prototype: not physically-mandatory, but helps "temporal vowel core" behavior.)
        scores = scores + self.temporal_bias.view(1, self.n_heads, 1, 1)

        if mask is not None:
            # mask invalid keys
            key_mask = (mask == 0).unsqueeze(1).unsqueeze(2)  # (B,1,1,T)
            scores = scores.masked_fill(key_mask, -1e9)

        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)

        y = attn @ V  # (B, H, T, d)
        y = y.transpose(1, 2).contiguous().view(B, T, D)  # (B, T, D)
        return self.out(y)


class TransformerEncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dim_ff: int, dropout: float):
        super().__init__()
        self.attn = TemporalVowelAttention(d_model, n_heads, dropout=dropout)
        self.ln1 = nn.LayerNorm(d_model)
        self.ln2 = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        h = self.attn(x, mask=mask)
        x = self.ln1(x + self.drop(h))
        h = self.ff(x)
        x = self.ln2(x + self.drop(h))
        return x


class TemporalVowelLLM(nn.Module):
    """
    "LLM" in the sense of a transformer-based sequence model:
    - recognizes vowel class from temporal acoustic evidence
    - understands when vowel events occur (event head)
    """
    def __init__(self, cfg: VowelTemporalConfig):
        super().__init__()
        self.cfg = cfg

        self.extractor = LogMelExtractor(cfg)

        self.input_proj = nn.Linear(cfg.n_mels, cfg.d_model)

        self.pos_emb = PositionalEncoding(cfg.d_model, dropout=cfg.dropout)

        self.blocks = nn.ModuleList(
            [
                TransformerEncoderBlock(cfg.d_model, cfg.n_heads, cfg.dim_ff, cfg.dropout)
                for _ in range(cfg.num_layers)
            ]
        )
        self.final_ln = nn.LayerNorm(cfg.d_model)

        # Temporal event head: probability of "vowel core" at each frame
        self.event_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, 1),
        )

        # Vowel classification head:
        self.class_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model, cfg.num_vowel_classes),
        )

    def forward(self, wav: torch.Tensor, wav_mask: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        wav: (B, T_audio)
        wav_mask: (B, T_audio) optional; if provided, used to zero out padding.
                  NOTE: For simplicity, we currently derive frame masks heuristically.
        """
        log_mel = self.extractor(wav)  # (B, n_mels, frames)
        x = log_mel.transpose(1, 2)   # (B, frames, n_mels)
        x = self.input_proj(x)        # (B, frames, d_model)

        # Positional encoding (temporal)
        x = self.pos_emb(x)

        # Heuristic frame mask from wav_mask (if any)
        mask = None
        if wav_mask is not None:
            # Create an approximate frame mask by downsampling the audio mask.
            # This is intentionally simple for a prototype.
            B, Ta = wav_mask.shape
            frames = x.shape[1]
            # map each frame to audio region (uniform)
            idx = torch.linspace(0, Ta - 1, frames, device=wav_mask.device).long()
            mask = wav_mask[:, idx]  # (B, frames)
            mask = (mask > 0.5).float()

        for blk in self.blocks:
            x = blk(x, mask=mask)

        x = self.final_ln(x)  # (B, frames, d_model)

        # Event probabilities per frame
        event_logits = self.event_head(x).squeeze(-1)  # (B, frames)
        event_probs = torch.sigmoid(event_logits / max(self.cfg.event_head_temperature, 1e-6))

        # Temporal pooling guided by event probabilities:
        # Use event_probs as a soft attention mask over time.
        attn_weights = event_probs / (event_probs.sum(dim=1, keepdim=True) + 1e-9)  # (B, frames)
        pooled = torch.einsum("bt,btd->bd", attn_weights, x)  # (B, d_model)

        # Classification
        class_logits = self.class_head(pooled)  # (B, num_vowel_classes)
        return {
            "class_logits": class_logits,
            "event_probs": event_probs,
            "pooled": pooled,
            "log_mel": log_mel,
        }


class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 2000):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))

        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe, persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: (B, T, D)
        """
        T = x.size(1)
        x = x + self.pe[:, :T, :]
        return self.dropout(x)


# ----------------------------
# Training helpers (losses)
# ----------------------------
def vowel_loss(
    out: Dict[str, torch.Tensor],
    vowel_targets: torch.Tensor,
    event_targets: Optional[torch.Tensor] = None,
    event_weight: float = 0.5,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    """
    vowel_targets: (B,) long class ids
    event_targets: (B, frames) float labels (0/1) for vowel-core timing
    """
    class_logits = out["class_logits"]
    class_loss = F.cross_entropy(class_logits, vowel_targets)

    losses = {"class_loss": class_loss.detach()}

    if event_targets is not None:
        event_probs = out["event_probs"]
        # Binary cross entropy for event timing
        bce = F.binary_cross_entropy(event_probs, event_targets)
        total = class_loss + event_weight * bce
        losses["event_loss"] = bce.detach()
        losses["total_loss"] = total.detach()
        return total, losses

    losses["total_loss"] = class_loss.detach()
    return class_loss, losses


# ----------------------------
# Minimal demo with synthetic data
# ----------------------------
def synth_vowel_wave(
    vowel_class: int,
    cfg: VowelTemporalConfig,
    duration_s: float = 0.5,
    seed: Optional[int] = None,
) -> torch.Tensor:
    """
    Toy synthesizer:
    - creates a "vowel-like" signal by mixing harmonics at class-dependent formant centers
    - purely for demonstration; real datasets should supply recorded audio.
    """
    if seed is not None:
        torch.manual_seed(seed)
        np.random.seed(seed)

    B = 1
    T = int(cfg.sample_rate * duration_s)
    t = torch.linspace(0, duration_s, T)

    # crude formant centers (toy)
    formants = {
        0: (800, 1150),  # a
        1: (500, 1500),  # e
        2: (350, 1700),  # i
        3: (450, 800),   # o
        4: (325, 700),   # u
    }
    f1, f2 = formants.get(vowel_class, (800, 1150))

    # amplitude envelope (vowel onset -> core -> offset)
    onset = int(0.15 * T)
    core_start = onset
    core_end = int(0.75 * T)
    env = torch.zeros(T)
    env[:core_start] = torch.linspace(0, 1, core_start)
    env[core_start:core_end] = 1.0
    env[core_end:] = torch.linspace(1, 0, T - core_end).clamp(min=0)

    # glottal-ish fundamental
    f0 = 110.0 + 10.0 * vowel_class
    signal = torch.zeros(T)

    # Mix harmonics with formant weighting (toy)
    for k in range(1, 12):
        fk = k * f0
        w1 = math.exp(-((fk - f1) ** 2) / (2 * (180 ** 2)))
        w2 = math.exp(-((fk - f2) ** 2) / (2 * (220 ** 2)))
        w = 0.7 * w1 + 0.3 * w2
        signal += (w / k) * torch.sin(2 * math.pi * fk * t)

    # Add slight noise
    noise = 0.02 * torch.randn_like(signal)

    wav = (signal + noise) * env
    wav = wav.unsqueeze(0)  # (B, T)
    return wav


def demo():
    cfg = VowelTemporalConfig()
    model = TemporalVowelLLM(cfg)

    # Synthetic batch
    B = 6
    wavs = []
    vowel_targets = []
    event_targets = []

    # Create per-sample "vowel core" timing labels (toy):
    # We'll define the core region relative to audio duration.
    for b in range(B):
        vc = b % cfg.num_vowel_classes
        vowel_targets.append(vc)
        wav = synth_vowel_wave(vc, cfg, duration_s=0.6, seed=42 + b)
        wavs.append(wav)

    wav_batch = torch.cat(wavs, dim=0)  # (B, T_audio)

    # Forward to get frames so we can fabricate event targets with correct shape
    with torch.no_grad():
        tmp = model(wav_batch)
        frames = tmp["event_probs"].shape[1]

    # event_targets: vowel core likely between 20% and 70% of frames
    start = int(0.2 * frames)
    end = int(0.7 * frames)
    for b in range(B):
        et = torch.zeros(frames)
        et[start:end] = 1.0
        # slight blur
        et = torch.clamp(et + 0.1 * torch.rand(frames), 0.0, 1.0)
        event_targets.append(et)

    vowel_targets = torch.tensor(vowel_targets, dtype=torch.long)
    event_targets = torch.stack(event_targets, dim=0)  # (B, frames)

    out = model(wav_batch)
    loss, logs = vowel_loss(out, vowel_targets, event_targets=event_targets, event_weight=0.3)

    print("Demo loss:", float(loss))
    print("Logs:", {k: float(v) for k, v in logs.items()})
    print("Pred class logits shape:", tuple(out["class_logits"].shape))
    print("Event probs shape:", tuple(out["event_probs"].shape))


if __name__ == "__main__":
    demo()
