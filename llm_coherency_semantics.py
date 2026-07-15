# llm_coherency_semantics.py
"""
Concept: An LLM that speaks with *coherency* and *understanding* of the words in its
dictionary.

This file is a game-design / systems-ML flavored prototype that:
1) Stores a "dictionary" with embeddings + definitions.
2) Builds an in-document "coherence state" from recent tokens/words.
3) Computes a next-token score using (a) semantic compatibility with dictionary meaning,
   (b) coherence with prior context, and (c) a small language-model-like transition prior.
4) Generates text by repeatedly selecting the best candidate continuation from a token set.

No external LLM is used. Instead, this demonstrates the *architecture* that would make
an LLM "understand the words in its dictionary" and maintain coherency.
"""

from __future__ import annotations

import math
import random
import re
from dataclasses import dataclass
from typing import Dict, List, Tuple, Iterable, Optional


# -----------------------------
# Utilities
# -----------------------------

def softmax(xs: List[float], temperature: float = 1.0) -> List[float]:
    if not xs:
        return []
    m = max(xs)
    exps = [math.exp((x - m) / max(temperature, 1e-9)) for x in xs]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def normalize(v: List[float]) -> List[float]:
    norm = math.sqrt(sum(x*x for x in v)) or 1.0
    return [x / norm for x in v]


def dot(a: List[float], b: List[float]) -> float:
    return sum(x*y for x, y in zip(a, b))


def cosine(a: List[float], b: List[float]) -> float:
    return dot(normalize(a), normalize(b))


def tokenize(text: str) -> List[str]:
    # Simple tokenizer: lowercases, keeps words, strips punctuation
    text = text.lower()
    return re.findall(r"[a-z']+", text)


# -----------------------------
# Core Concept: Dictionary-Meaning
# -----------------------------

@dataclass(frozen=True)
class WordMeaning:
    word: str
    definition: str
    embedding: List[float]


class TinyEmbeddingSpace:
    """
    A toy "embedding space" where each word gets an embedding derived deterministically
    from its letters. In a real system, you'd use a trained embedding model.
    """

    def __init__(self, dim: int = 48, seed: int = 1337):
        self.dim = dim
        self.seed = seed

    def embed(self, text: str) -> List[float]:
        # Deterministic pseudo-embedding from character n-grams.
        vec = [0.0] * self.dim
        for i, ch in enumerate(text):
            idx = (ord(ch) + 31 * i + self.seed) % self.dim
            vec[idx] += 1.0
        # Add a little variance via word length signature
        length_sig = (len(text) + 17) % self.dim
        vec[length_sig] += 2.0
        return normalize(vec)


# -----------------------------
# Coherency State (Game Design flavor)
# -----------------------------

class CoherenceState:
    """
    Maintains a rolling "meaning state" that biases future tokens:
    - topic vector from recently used word meanings
    - lexical cohesion from repeated/related words
    - short-range constraint: discourages immediate loops
    """

    def __init__(self, dictionary: "Dictionary", window: int = 12):
        self.dictionary = dictionary
        self.window = window
        self.history: List[str] = []

        # Coherence memory vectors
        self.topic_vec = [0.0] * dictionary.embedding_dim
        self.last_token: Optional[str] = None
        self.trigram_cache: Dict[Tuple[str, str, str], int] = {}

    def push(self, token: str) -> None:
        self.history.append(token)
        if len(self.history) > self.window:
            self.history.pop(0)

        # Update topic vector from recent meanings
        vec_sum = [0.0] * self.dictionary.embedding_dim
        count = 0
        for t in self.history:
            m = self.dictionary.get_meaning(t)
            if m is None:
                continue
            for i, x in enumerate(m.embedding):
                vec_sum[i] += x
            count += 1
        if count > 0:
            self.topic_vec = normalize(vec_sum)
        else:
            self.topic_vec = [0.0] * self.dictionary.embedding_dim

        # Track loops (simple)
        if len(self.history) >= 3:
            tri = (self.history[-3], self.history[-2], self.history[-1])
            self.trigram_cache[tri] = self.trigram_cache.get(tri, 0) + 1

        self.last_token = token

    def coherence_score(self, token: str) -> float:
        """
        Score how well a candidate token fits:
        - semantic alignment with topic vector
        - penalize immediate repetition/looping
        """
        m = self.dictionary.get_meaning(token)
        if m is None:
            # Unknown words: low alignment but still allowed
            align = -0.5
        else:
            align = cosine(m.embedding, self.topic_vec)

        # Penalties
        penalty = 0.0
        if self.last_token is not None and token == self.last_token:
            penalty += 0.8

        if len(self.history) >= 2:
            tri = (self.history[-2], self.history[-1], token)
            penalty += 0.4 * self.trigram_cache.get(tri, 0)

        return align - penalty


# -----------------------------
# Dictionary that "understands words"
# -----------------------------

class Dictionary:
    """
    A dictionary where each word maps to:
    - a definition string
    - a semantic embedding vector
    """

    def __init__(self, embedding_space: TinyEmbeddingSpace):
        self.embedding_space = embedding_space
        self.embedding_dim = embedding_space.dim
        self.meanings: Dict[str, WordMeaning] = {}

    def add(self, word: str, definition: str):
        emb = self.embedding_space.embed(definition + " " + word)
        self.meanings[word] = WordMeaning(word=word, definition=definition, embedding=emb)

    def get_meaning(self, word: str) -> Optional[WordMeaning]:
        return self.meanings.get(word)

    def in_dictionary(self, word: str) -> bool:
        return word in self.meanings


# -----------------------------
# "LLM" Generator (toy, coherent semantic scoring)
# -----------------------------

class DictionaryLLM:
    """
    A coherent generator that chooses next tokens by scoring:
    - dictionary semantic fit (definition meaning)
    - coherence with prior topic state
    - optional transition prior (bigram-style)
    """

    def __init__(
        self,
        dictionary: Dictionary,
        token_pool: Optional[List[str]] = None,
        transition_prior_weight: float = 0.35,
        semantic_fit_weight: float = 0.55,
        coherence_weight: float = 0.60,
        temperature: float = 0.9,
        rng: Optional[random.Random] = None,
    ):
        self.dictionary = dictionary
        self.token_pool = token_pool
        self.semantic_fit_weight = semantic_fit_weight
        self.coherence_weight = coherence_weight
        self.transition_prior_weight = transition_prior_weight
        self.temperature = temperature
        self.rng = rng or random.Random(0)

        # Build a tiny transition prior with observed token sequences (toy)
        self.bigram_counts: Dict[Tuple[str, str], int] = {}

        # If no pool provided, use dictionary keys + common function words
        if self.token_pool is None:
            common = ["the", "a", "and", "to", "of", "in", "that", "is", "it", "you", "we", "i", "will", "can"]
            self.token_pool = list(set(common + list(self.dictionary.meanings.keys())))

    def observe_corpus(self, texts: Iterable[str]):
        for text in texts:
            toks = tokenize(text)
            for a, b in zip(toks, toks[1:]):
                self.bigram_counts[(a, b)] = self.bigram_counts.get((a, b), 0) + 1

    def transition_logit(self, prev: Optional[str], token: str) -> float:
        if prev is None:
            return 0.0
        c = self.bigram_counts.get((prev, token), 0)
        # Smooth logit: higher count => higher logit, but doesn't dominate
        return math.log1p(c)

    def semantic_fit(self, token: str, prompt: List[str]) -> float:
        """
        "Understanding": token's definition embedding should align with the
        semantic blend of prompt word meanings.
        """
        m = self.dictionary.get_meaning(token)
        if m is None:
            return -0.3

        # Prompt meaning blend
        vec = [0.0] * self.dictionary.embedding_dim
        count = 0
        for t in prompt[-10:]:
            pm = self.dictionary.get_meaning(t)
            if pm is None:
                continue
            for i, x in enumerate(pm.embedding):
                vec[i] += x
            count += 1
        if count == 0:
            return 0.0
        vec = normalize(vec)
        return cosine(m.embedding, vec)

    def generate(
        self,
        prompt: str,
        max_tokens: int = 60,
        seed: Optional[int] = None,
        stop_words: Optional[List[str]] = None,
    ) -> str:
        if stop_words is None:
            stop_words = [".</s>"]

        rng = self.rng if seed is None else random.Random(seed)

        prompt_toks = tokenize(prompt)
        if not prompt_toks:
            prompt_toks = ["i"]

        state = CoherenceState(self.dictionary, window=12)
        # Prime state with prompt tokens that exist
        generated: List[str] = []
        for t in prompt_toks:
            generated.append(t)
            state.push(t)

        # Now extend
        for _ in range(max_tokens):
            prev = state.last_token
            history_for_fit = generated[:]  # include everything so far

            candidates = self.token_pool[:]
            # Optional: prefer dictionary words by adding them earlier
            rng.shuffle(candidates)

            logits = []
            for tok in candidates:
                # Hard-ish filter: keep to dictionary words if possible
                # (still allow function words not in dictionary)
                if state.dictionary.in_dictionary(tok) and not tok.isalpha():
                    continue

                sem = self.semantic_fit(tok, history_for_fit)
                coh = state.coherence_score(tok)
                trans = self.transition_logit(prev, tok)

                logit = (
                    self.semantic_fit_weight * sem
                    + self.coherence_weight * coh
                    + self.transition_prior_weight * trans
                )
                logits.append(logit)

            probs = softmax(logits, temperature=self.temperature)
            choice = rng.choices(candidates, weights=probs, k=1)[0]

            if choice in stop_words:
                break

            generated.append(choice)
            state.push(choice)

            # light punctuation style: stop if we see "it" followed by "is" etc is too literal
            if len(generated) > 5 and generated[-1] in {"end"}:
                break

        # Join with basic spacing; punctuation is not handled in this toy
        out = " ".join(generated)

        # Simple cleanup: remove repeated spaces
        out = re.sub(r"\s+", " ", out).strip()
        return out


# -----------------------------
# Example usage
# -----------------------------

def build_demo_dictionary() -> Dictionary:
    emb = TinyEmbeddingSpace(dim=48, seed=42)
    d = Dictionary(emb)

    # Minimal dictionary: definitions intentionally structured so embeddings encode meaning
    d.add("coherency", "the property of being logically consistent and well-organized")
    d.add("understanding", "the ability to interpret meaning and relate it to context")
    d.add("meaning", "the semantic content conveyed by words and concepts")
    d.add("dictionary", "a structured set of words with definitions and meanings")
    d.add("context", "the surrounding information that shapes interpretation")
    d.add("topic", "the central subject that coherence should follow")
    d.add("language", "a system of symbols used to communicate ideas")
    d.add("explain", "to make a concept clear by describing its meaning and relations")
    d.add("predict", "to estimate the next element based on learned patterns")
    d.add("semantic", "related to meaning rather than only form")
    d.add("token", "a basic unit like a word fragment used by models")
    d.add("history", "previous elements that influence future choices")
    d.add("reason", "to use logic to connect premises to conclusions")
    d.add("logic", "principles governing valid inference and consistency")
    d.add("word", "a meaningful unit in language")
    d.add("definition", "a description that specifies what a word or concept means")
    d.add("sentence", "a structured set of words expressing a complete idea")

    # Add some common function words (definitions not crucial, but helpful)
    d.add("the", "a definite article used to specify a particular noun")
    d.add("and", "a conjunction joining ideas")
    d.add("to", "a preposition indicating direction or purpose")
    d.add("is", "a verb linking subject and predicate")
    d.add("in", "a preposition indicating location within")
    d.add("of", "a preposition indicating possession or relation")
    d.add("that", "a relative pronoun introducing a clause")
    d.add("it", "a pronoun referring to something previously mentioned")
    d.add("we", "a pronoun meaning the speaker and others")
    d.add("i", "a pronoun meaning the speaker")
    d.add("can", "a modal verb expressing ability")
    d.add("will", "a modal verb expressing intention or prediction")

    return d


def main():
    dictionary = build_demo_dictionary()
    model = DictionaryLLM(dictionary=dictionary, temperature=0.85)

    corpus = [
        "understanding requires context and coherency",
        "a dictionary maps word to definition and meaning",
        "logic and reason help explain a topic in a sentence",
        "language uses tokens and history to predict the next word",
        "semantic coherence follows a topic and respects context",
    ]
    model.observe_corpus(corpus)

    prompt = "i want coherency and understanding"
    out = model.generate(prompt, max_tokens=40, seed=7)
    print(out)


if __name__ == "__main__":
    main()
