from pathlib import Path

import pytest
import spacy

from preprocessing import TextPreprocessor


@pytest.fixture
def tiny_glove_file(tmp_path: Path) -> Path:
    path = tmp_path / "tiny_glove.txt"
    path.write_text(
        "hello 1.0 0.0 0.5\n"
        "world 0.0 1.0 0.5\n"
        "natural 0.2 0.3 0.4\n",
        encoding="utf-8",
    )
    return path


@pytest.fixture
def processor(tiny_glove_file: Path) -> TextPreprocessor:
    # A blank English pipeline is deterministic and does not require model download.
    nlp = spacy.blank("en")
    return TextPreprocessor(nlp=nlp, embedding_path=tiny_glove_file)
