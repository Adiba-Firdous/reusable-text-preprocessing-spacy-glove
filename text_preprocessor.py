"""spaCy-based text preprocessing with optional pretrained GloVe vectors."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import spacy
from spacy.language import Language


EmbeddingTable = Dict[str, np.ndarray]
PathLike = Union[str, Path]


def load_glove_embeddings(
    path: PathLike,
    embedding_dim: Optional[int] = None,
    max_words: Optional[int] = None,
) -> Tuple[EmbeddingTable, int]:
    """Load a text-format GloVe file.

    Each valid line must contain a token followed by numeric vector values.
    The vector dimension is inferred from the first valid row unless supplied.
    Malformed or dimension-mismatched rows are skipped.
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"GloVe embedding file not found: {file_path}")

    embeddings: EmbeddingTable = {}
    inferred_dim = embedding_dim

    with file_path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            parts = line.strip().split()
            if len(parts) < 3:
                continue

            token, raw_values = parts[0], parts[1:]
            if inferred_dim is None:
                inferred_dim = len(raw_values)

            if len(raw_values) != inferred_dim:
                continue

            try:
                vector = np.asarray(raw_values, dtype=np.float32)
            except ValueError:
                continue

            if not np.all(np.isfinite(vector)):
                continue

            embeddings[token.lower()] = vector
            if max_words is not None and len(embeddings) >= max_words:
                break

    if inferred_dim is None:
        raise ValueError(f"No valid GloVe vectors found in: {file_path}")
    if not embeddings:
        raise ValueError(
            f"No valid vectors of dimension {inferred_dim} found in: {file_path}"
        )

    return embeddings, inferred_dim


class TextPreprocessor:
    """Reusable spaCy text cleaner and optional GloVe vectorizer."""

    def __init__(
        self,
        spacy_model: str = "en_core_web_sm",
        nlp: Optional[Language] = None,
        embedding_path: Optional[PathLike] = None,
        embedding_dim: Optional[int] = None,
    ) -> None:
        if nlp is not None:
            self.nlp = nlp
        else:
            try:
                self.nlp = spacy.load(spacy_model)
            except OSError as exc:
                raise OSError(
                    f"Could not load spaCy model '{spacy_model}'. "
                    f"Install it with: python -m spacy download {spacy_model}, "
                    "or pass an existing spaCy pipeline using nlp=."
                ) from exc

        self.embeddings: EmbeddingTable = {}
        self.embedding_dim: Optional[int] = embedding_dim

        if embedding_path is not None:
            self.embeddings, self.embedding_dim = load_glove_embeddings(
                embedding_path, embedding_dim=embedding_dim
            )

    def load_embeddings(
        self, path: PathLike, embedding_dim: Optional[int] = None,
        max_words: Optional[int] = None
    ) -> int:
        """Load or replace this instance's GloVe table; return vector dimension."""
        self.embeddings, self.embedding_dim = load_glove_embeddings(
            path, embedding_dim=embedding_dim, max_words=max_words
        )
        return self.embedding_dim

    def preprocess(
        self,
        text: str,
        remove_stopwords: bool = False,
        lowercase: bool = True,
        lemmatize: bool = False,
    ) -> Tuple[List[str], List[np.ndarray]]:
        """Clean text and return `(tokens, vectors)`.

        Punctuation, spaces, and non-alphanumeric tokens are omitted. Stop-word
        removal is optional. If embeddings are loaded, one vector is returned
        for each token; unknown tokens get a zero vector. If embeddings are not
        loaded, the vectors list is empty.
        """
        if not isinstance(text, str):
            raise TypeError("text must be a string")

        doc = self.nlp(text)
        cleaned_tokens: List[str] = []

        for token in doc:
            if token.is_space or token.is_punct or token.is_quote:
                continue
            if not token.is_alpha:
                continue
            if remove_stopwords and token.is_stop:
                continue

            value = token.lemma_ if lemmatize and token.lemma_ else token.text
            value = value.lower() if lowercase else value
            if value:
                cleaned_tokens.append(value)

        vectors: List[np.ndarray] = []
        if self.embeddings:
            assert self.embedding_dim is not None
            zero_vector = np.zeros(self.embedding_dim, dtype=np.float32)
            vectors = [
                self.embeddings.get(word.lower(), zero_vector).copy()
                for word in cleaned_tokens
            ]

        return cleaned_tokens, vectors


def preprocess_text(
    text: str,
    remove_stopwords: bool = False,
    *,
    nlp: Optional[Language] = None,
    spacy_model: str = "en_core_web_sm",
    embedding_path: Optional[PathLike] = None,
    embedding_dim: Optional[int] = None,
    lowercase: bool = True,
    lemmatize: bool = False,
) -> Tuple[List[str], List[np.ndarray]]:
    """Convenience function for one-off preprocessing calls."""
    processor = TextPreprocessor(
        spacy_model=spacy_model,
        nlp=nlp,
        embedding_path=embedding_path,
        embedding_dim=embedding_dim,
    )
    return processor.preprocess(
        text,
        remove_stopwords=remove_stopwords,
        lowercase=lowercase,
        lemmatize=lemmatize,
    )
