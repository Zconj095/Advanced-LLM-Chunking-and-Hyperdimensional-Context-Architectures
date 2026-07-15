"""
LLM / Dialogue-Stream Pattern Recognizer (Python)

Concept:
- Many concurrent vocal dialogues arrive as time-aligned frames (audio features + transcripts).
- For each dialogue stream, we extract vocal pattern embeddings and spoken-word embeddings.
- We fuse them into a dialogue representation.
- A classifier (or retrieval system) assigns which user the system is speaking to.
- We do this in a way that can scale to many streams at once.

Note:
This file is a *game-design / prototype* architecture (not a production ASR/VAD pipeline).
It uses:
- lightweight text embeddings via a hashing trick (no external model required)
- simplistic “vocal pattern embeddings” from numeric feature vectors provided by the caller
- sklearn for training/evaluation

You can swap the embedding parts with real models (e.g., wav2vec2 for audio, sentence-transformers for text).
"""

from __future__ import annotations

import dataclasses
import numpy as np
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import hashlib

# Optional ML dependencies
try:
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import Pipeline
    from sklearn.metrics import classification_report
except Exception as e:
    raise ImportError("Please install scikit-learn: pip install scikit-learn") from e


# -----------------------------
# Data structures
# -----------------------------

@dataclasses.dataclass
class DialogueFrame:
    """
    One time-slice of vocal dialogue.
    - vocal_features: numeric features derived from audio (pitch, energy, MFCC summary, etc.)
    - transcript: spoken words recognized for that segment (ASR output)
    """
    vocal_features: np.ndarray  # shape: (F,)
    transcript: str


@dataclasses.dataclass
class DialogueStream:
    """
    A stream of multiple frames belonging to one concurrent dialogue.
    """
    stream_id: str
    frames: List[DialogueFrame]


# -----------------------------
# Embeddings (toy but functional)
# -----------------------------

def stable_hash(text: str) -> int:
    """
    Deterministic hash (cross-run stable) for reproducible feature mapping.
    """
    h = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return int(h[:16], 16)


class HashingTextEmbedder:
    """
    Text embedding without external models:
    - map tokens to a fixed-size bag-of-hashed-words vector
    - L2 normalize
    """
    def __init__(self, dim: int = 512, lowercase: bool = True):
        self.dim = dim
        self.lowercase = lowercase

    def _tokenize(self, s: str) -> List[str]:
        s = s.strip()
        if self.lowercase:
            s = s.lower()
        # Simple tokenization; replace as desired
        return [t for t in "".join([c if c.isalnum() or c.isspace() else " " for c in s]).split() if t]

    def embed(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        for tok in self._tokenize(text):
            idx = stable_hash(tok) % self.dim
            # sign hashing trick
            sign = 1.0 if (stable_hash(tok + "#") % 2 == 0) else -1.0
            vec[idx] += sign
        # normalize
        norm = np.linalg.norm(vec) + 1e-12
        return vec / norm


class VocalPatternEmbedder:
    """
    Embeds vocal pattern features.
    In a real system, you'd use a neural encoder (e.g., wav2vec2 embeddings).
    Here, we simply aggregate per-frame features into:
    - mean vector
    - std vector
    - energy-weighted mean (optional)
    """
    def __init__(self, feature_dim: int):
        self.feature_dim = feature_dim

    def embed_stream(self, frames: List[DialogueFrame]) -> np.ndarray:
        if not frames:
            return np.zeros(2 * self.feature_dim, dtype=np.float32)

        feats = np.stack([f.vocal_features for f in frames], axis=0)  # (T, F)

        mean = feats.mean(axis=0)
        std = feats.std(axis=0)  # capture vocal dynamics

        # Optional: if feature 0 is "energy", we can do weighted mean.
        # We won't assume; just do uniform weights unless you define energy.
        weighted_mean = mean  # placeholder for more advanced weighting

        out = np.concatenate([weighted_mean, std], axis=0).astype(np.float32)
        # normalize
        out /= (np.linalg.norm(out) + 1e-12)
        return out


class DialogueFusionEmbedder:
    """
    Fuse:
    - vocal embedding (aggregated)
    - text embedding (aggregated)
    into a single vector.
    """
    def __init__(
        self,
        text_dim: int = 512,
        vocal_feature_dim: int = 8,
        text_weight: float = 0.55,
        vocal_weight: float = 0.45
    ):
        self.text_embedder = HashingTextEmbedder(dim=text_dim)
        self.vocal_embedder = VocalPatternEmbedder(feature_dim=vocal_feature_dim)
        self.text_weight = text_weight
        self.vocal_weight = vocal_weight

    def embed_stream(self, stream: DialogueStream) -> np.ndarray:
        # Vocal embedding
        v = self.vocal_embedder.embed_stream(stream.frames)

        # Text embedding: aggregate transcripts across frames
        # You can use recency weighting or chunk pooling.
        full_text = " ".join([f.transcript for f in stream.frames if f.transcript.strip()])
        t = self.text_embedder.embed(full_text)

        # Ensure comparable scaling
        v = v / (np.linalg.norm(v) + 1e-12)
        t = t / (np.linalg.norm(t) + 1e-12)

        # Fuse: concat is common; weighted sum is also possible if dims match.
        # Here dims differ, so concat is robust.
        # We scale each part before concat.
        fused = np.concatenate([self.vocal_weight * v, self.text_weight * t], axis=0)
        fused /= (np.linalg.norm(fused) + 1e-12)
        return fused.astype(np.float32)


# -----------------------------
# Pattern recognition / user ID
# -----------------------------

class UserSpeakerRecognizer:
    """
    Trainable classifier that maps fused dialogue embeddings -> user_id.
    """
    def __init__(self, embedder: DialogueFusionEmbedder):
        self.embedder = embedder
        self.model: Optional[Pipeline] = None

    def _make_dataset(self, labeled_streams: List[Tuple[DialogueStream, str]]):
        X = []
        y = []
        for stream, user_id in labeled_streams:
            X.append(self.embedder.embed_stream(stream))
            y.append(user_id)
        X = np.stack(X, axis=0)
        y = np.array(y)
        return X, y

    def fit(self, labeled_streams: List[Tuple[DialogueStream, str]]):
        X, y = self._make_dataset(labeled_streams)

        # Simple, strong baseline classifier
        clf = LogisticRegression(max_iter=2000, n_jobs=None)
        self.model = Pipeline([
            ("scaler", StandardScaler(with_mean=True, with_std=True)),
            ("clf", clf)
        ])
        self.model.fit(X, y)
        return self

    def predict_stream(self, stream: DialogueStream) -> Tuple[str, np.ndarray]:
        if self.model is None:
            raise RuntimeError("Model not trained. Call fit() first.")
        x = self.embedder.embed_stream(stream)[None, :]
        probs = self.model.predict_proba(x)[0]  # shape: (num_classes,)
        classes = self.model.classes_
        pred = classes[int(np.argmax(probs))]
        return pred, probs

    def batch_predict(self, streams: List[DialogueStream]) -> Dict[str, Tuple[str, np.ndarray]]:
        results = {}
        for s in streams:
            pred, probs = self.predict_stream(s)
            results[s.stream_id] = (pred, probs)
        return results


# -----------------------------
# Concurrent processing simulation
# -----------------------------

def chunk_transcript_probabilistic(transcript: str, n_chunks: int = 4) -> List[str]:
    """
    Split transcript into roughly n_chunks segments.
    This is a stand-in for ASR segmentation.
    """
    words = transcript.strip().split()
    if not words:
        return ["" for _ in range(n_chunks)]
    n_chunks = max(1, min(n_chunks, len(words)))
    chunk_sizes = np.array_split(np.arange(len(words)), n_chunks)
    chunks = [" ".join([words[i] for i in idxs]) for idxs in chunk_sizes]
    return chunks


def make_synthetic_stream(
    stream_id: str,
    user_id: str,
    transcript: str,
    vocal_feature_dim: int = 8,
    frames: int = 6,
    user_vocal_signature: Optional[Dict[str, np.ndarray]] = None
) -> DialogueStream:
    """
    Create a synthetic dialogue stream with:
    - a user-specific vocal feature signature (mean)
    - per-frame noise
    - chunked transcripts
    """
    rng = np.random.default_rng(stable_hash(stream_id + user_id) % (2**32 - 1))

    if user_vocal_signature is None:
        # default signatures per user
        user_vocal_signature = defaultdict(lambda: rng.normal(size=(vocal_feature_dim,)).astype(np.float32))

    signature = user_vocal_signature[user_id].astype(np.float32)
    # Create frame-wise features as signature + noise + slight dynamics
    time_dynamics = np.linspace(0.0, 1.0, frames, dtype=np.float32)
    frames_list: List[DialogueFrame] = []

    chunks = chunk_transcript_probabilistic(transcript, n_chunks=frames)
    for t in range(frames):
        noise = rng.normal(scale=0.35, size=(vocal_feature_dim,)).astype(np.float32)
        # slight time dynamics modulation
        feat = signature * (0.85 + 0.3 * time_dynamics[t]) + noise
        frames_list.append(DialogueFrame(vocal_features=feat, transcript=chunks[t] if t < len(chunks) else ""))
    return DialogueStream(stream_id=stream_id, frames=frames_list)


# -----------------------------
# Example usage (toy)
# -----------------------------

def main():
    # ---- Configuration
    vocal_feature_dim = 8
    embedder = DialogueFusionEmbedder(
        text_dim=512,
        vocal_feature_dim=vocal_feature_dim,
        text_weight=0.55,
        vocal_weight=0.45
    )
    recognizer = UserSpeakerRecognizer(embedder=embedder)

    # ---- Create synthetic training data
    # In a real system, you'd collect labeled streams by knowing who is speaking (e.g., via session metadata).
    user_sigs = {
        "alice": np.array([1.2, 0.6, -0.2, 0.1, 0.5, 0.3, -0.7, 0.9], dtype=np.float32),
        "bob":   np.array([-0.8, 1.1, 0.4, -0.3, -0.1, 0.9, 0.2, -0.5], dtype=np.float32),
        "cara":  np.array([0.2, -0.9, 1.0, 0.6, -0.4, -0.6, 0.8, -0.2], dtype=np.float32),
    }

    transcripts = {
        "alice": [
            "hey can you review the plan",
            "i think the risk is mostly timing",
            "let's align on the next step",
        ],
        "bob": [
            "that sounds good to me",
            "we should test the boundary cases",
            "i can handle the integration",
        ],
        "cara": [
            "i need clarity before we proceed",
            "the signals look inconsistent",
            "let's re-check the assumptions",
        ]
    }

    labeled = []
    stream_counter = 0
    for user, tlist in transcripts.items():
        for tr in tlist:
            stream_counter += 1
            stream = make_synthetic_stream(
                stream_id=f"s{stream_counter}",
                user_id=user,
                transcript=tr,
                vocal_feature_dim=vocal_feature_dim,
                frames=7,
                user_vocal_signature=user_sigs
            )
            labeled.append((stream, user))

    # ---- Train
    recognizer.fit(labeled)

    # ---- Create concurrent streams to recognize
    test_streams = [
        make_synthetic_stream("t1", "bob", "we should test the boundary cases", vocal_feature_dim, 7, user_sigs),
        make_synthetic_stream("t2", "alice", "let's align on the next step", vocal_feature_dim, 7, user_sigs),
        make_synthetic_stream("t3", "cara", "the signals look inconsistent", vocal_feature_dim, 7, user_sigs),
    ]

    # Batch concurrent processing
    results = recognizer.batch_predict(test_streams)

    # ---- Output
    for sid, (pred_user, probs) in results.items():
        print(f"[{sid}] predicted_user={pred_user} | probs={np.round(probs, 3)}")


if __name__ == "__main__":
    main()
