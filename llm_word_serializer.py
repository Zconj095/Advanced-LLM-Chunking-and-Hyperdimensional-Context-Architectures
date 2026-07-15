# llm_word_serializer.py
# Concept: an LLM that can "serialize" (encode + store) every word it knows.
# This file implements a lightweight, game-design-friendly “word knowledge vault”
# and a deterministic serializer that turns words into compact numeric tokens.
#
# Note: This does NOT access any real private model internals. Instead, it provides:
#  1) A vocabulary ingestion API
#  2) A deterministic word->token serializer
#  3) A reversible token->word deserializer (when you keep the index)
#  4) A “serialize everything you know” pipeline

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, asdict
from typing import Dict, Iterable, List, Tuple, Optional


def sha256_int(s: str) -> int:
    """Deterministically map a string to an int via SHA-256."""
    h = hashlib.sha256(s.encode("utf-8")).digest()
    return int.from_bytes(h, "big", signed=False)


def normalize_word(w: str) -> str:
    """Normalization used for serialization stability."""
    return w.strip()


@dataclass(frozen=True)
class SerializedToken:
    """A compact serialized representation of a word."""
    idx: int          # stable index into the word list
    word_hash: str   # sha256 hex for verification
    token: int       # deterministic numeric token derived from (word + idx)
    length: int      # word length metadata


@dataclass
class WordKnowledgeVault:
    """
    A "serializing vault" for a set of known words.
    - Add words
    - Serialize all known words
    - Optionally export/import the vault
    """
    vocab: List[str]
    word_to_idx: Dict[str, int]

    @classmethod
    def from_iterable(cls, words: Iterable[str]) -> "WordKnowledgeVault":
        uniq = []
        seen = set()
        for w in words:
            w = normalize_word(w)
            if not w:
                continue
            if w in seen:
                continue
            seen.add(w)
            uniq.append(w)
        word_to_idx = {w: i for i, w in enumerate(uniq)}
        return cls(vocab=uniq, word_to_idx=word_to_idx)

    def add_word(self, word: str) -> None:
        word = normalize_word(word)
        if not word:
            return
        if word in self.word_to_idx:
            return
        idx = len(self.vocab)
        self.vocab.append(word)
        self.word_to_idx[word] = idx

    def serialize_all(self, salt: str = "LLM-SERIALIZER") -> List[SerializedToken]:
        """
        Serialize every word within the vault.
        Deterministic mapping:
          token = H(word || idx || salt) reduced to an integer.
        """
        out: List[SerializedToken] = []
        for idx, w in enumerate(self.vocab):
            w_hash = hashlib.sha256(w.encode("utf-8")).hexdigest()
            token_raw = sha256_int(f"{salt}|{idx}|{w}")
            token = token_raw % (10**12)  # keep tokens compact for games/saves
            out.append(SerializedToken(idx=idx, word_hash=w_hash, token=token, length=len(w)))
        return out

    def serialize_to_json(
        self,
        salt: str = "LLM-SERIALIZER",
        include_vocab: bool = True,
        pretty: bool = False,
    ) -> str:
        """
        Export serialized data. For reversibility, you can include the vocab list.
        """
        serialized = [asdict(t) for t in self.serialize_all(salt=salt)]
        payload = {
            "salt": salt,
            "version": 1,
            "count": len(self.vocab),
            "serialized_tokens": serialized,
            "vocab": self.vocab if include_vocab else None,
        }
        if pretty:
            return json.dumps(payload, ensure_ascii=False, indent=2)
        return json.dumps(payload, ensure_ascii=False)

    @classmethod
    def deserialize_from_json(cls, data: str) -> Tuple["WordKnowledgeVault", List[SerializedToken]]:
        payload = json.loads(data)
        vocab = payload.get("vocab", None)
        tokens = payload["serialized_tokens"]
        serialized_tokens = [SerializedToken(**t) for t in tokens]

        # If vocab wasn't included, you can still keep tokens,
        # but cannot reconstruct exact word strings without an external index.
        if vocab is None:
            raise ValueError("Cannot fully reconstruct vocab: 'vocab' missing from export.")
        vault = cls.from_iterable(vocab)
        return vault, serialized_tokens

    def verify_tokens(
        self,
        serialized_tokens: List[SerializedToken],
        salt: str = "LLM-SERIALIZER",
    ) -> bool:
        """Verify serialized tokens match the current vault content."""
        for t in serialized_tokens:
            if t.idx < 0 or t.idx >= len(self.vocab):
                return False
            w = self.vocab[t.idx]
            expected_hash = hashlib.sha256(w.encode("utf-8")).hexdigest()
            if expected_hash != t.word_hash:
                return False
            token_raw = sha256_int(f"{salt}|{t.idx}|{w}")
            expected_token = token_raw % (10**12)
            if expected_token != t.token:
                return False
        return True

    def word_to_token(self, word: str, salt: str = "LLM-SERIALIZER") -> SerializedToken:
        word = normalize_word(word)
        idx = self.word_to_idx[word]
        w_hash = hashlib.sha256(word.encode("utf-8")).hexdigest()
        token_raw = sha256_int(f"{salt}|{idx}|{word}")
        token = token_raw % (10**12)
        return SerializedToken(idx=idx, word_hash=w_hash, token=token, length=len(word))

    def token_to_word(
        self,
        token: SerializedToken,
    ) -> str:
        """Reversible only if you keep the same vocab order/index."""
        return self.vocab[token.idx]


def demo() -> None:
    # Example "every word it knows" set (in practice: derived from your model's tokenizer/vocab)
    known_words = [
        "hello", "world", "quantum", "hyperdimensional", "serialize", "deserialize",
        "rin", "leon", "algorithm", "void", "signal"
    ]

    vault = WordKnowledgeVault.from_iterable(known_words)
    serialized = vault.serialize_all()
    print(f"Serialized {len(serialized)} words.")
    print(serialized[:3], "...")

    json_blob = vault.serialize_to_json(pretty=True, include_vocab=True)
    print("\n--- JSON EXPORT (truncated) ---")
    print(json_blob[:600] + "...\n")

    vault2, tokens2 = WordKnowledgeVault.deserialize_from_json(json_blob)
    ok = vault2.verify_tokens(tokens2)
    print(f"Verification after import: {ok}")

    # Round-trip a specific word
    t = vault2.word_to_token("quantum")
    recovered = vault2.token_to_word(t)
    print(f"Round-trip: 'quantum' -> {t.token} -> '{recovered}'")


if __name__ == "__main__":
    demo()
