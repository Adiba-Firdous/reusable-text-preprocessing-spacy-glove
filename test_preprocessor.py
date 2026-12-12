import numpy as np
import pytest
import spacy

from preprocessing import TextPreprocessor, load_glove_embeddings


def test_cleaning_removes_punctuation_and_lowercases(processor):
    tokens, vectors = processor.preprocess("Hello, WORLD!")
    assert tokens == ["hello", "world"]
    assert len(vectors) == 2


def test_vector_mapping_matches_token_order(processor):
    tokens, vectors = processor.preprocess("world hello")
    assert tokens == ["world", "hello"]
    np.testing.assert_array_equal(vectors[0], np.array([0.0, 1.0, 0.5], dtype=np.float32))
    np.testing.assert_array_equal(vectors[1], np.array([1.0, 0.0, 0.5], dtype=np.float32))


def test_unknown_token_gets_zero_vector(processor):
    tokens, vectors = processor.preprocess("unknown hello")
    assert tokens == ["unknown", "hello"]
    assert len(vectors) == len(tokens)
    np.testing.assert_array_equal(vectors[0], np.zeros(3, dtype=np.float32))


def test_stopword_flag_is_optional():
    nlp = spacy.blank("en")
    # Blank spaCy pipelines have no stop-word annotation on some versions;
    # add a small deterministic stop-word list for this focused unit test.
    nlp.Defaults.stop_words.add("the")
    processor = TextPreprocessor(nlp=nlp)
    tokens_without_filter, _ = processor.preprocess("the cat")
    tokens_with_filter, _ = processor.preprocess("the cat", remove_stopwords=True)
    assert tokens_without_filter == ["the", "cat"]
    assert tokens_with_filter == ["cat"]


def test_no_embedding_table_returns_empty_vectors():
    processor = TextPreprocessor(nlp=spacy.blank("en"))
    tokens, vectors = processor.preprocess("hello world")
    assert tokens == ["hello", "world"]
    assert vectors == []


def test_non_string_input_raises(processor):
    with pytest.raises(TypeError):
        processor.preprocess(None)


def test_loader_infers_dimension(tiny_glove_file):
    table, dimension = load_glove_embeddings(tiny_glove_file)
    assert dimension == 3
    assert set(table) == {"hello", "world", "natural"}


def test_missing_embedding_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_glove_embeddings(tmp_path / "missing.txt")


def test_convenience_function_accepts_custom_pipeline(tiny_glove_file):
    from preprocessing.text_preprocessor import preprocess_text

    tokens, vectors = preprocess_text(
        "Hello world",
        nlp=spacy.blank("en"),
        embedding_path=tiny_glove_file,
    )
    assert tokens == ["hello", "world"]
    assert len(vectors) == 2
