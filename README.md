# Reusable Text Preprocessing Module

A small, reusable Python package that uses **spaCy** to clean text and optionally maps each cleaned token to a pretrained **GloVe** embedding vector.

## Features

- Wraps a spaCy pipeline in a reusable `TextPreprocessor` class.
- Optional stop-word removal (`remove_stopwords=True`).
- Loads standard GloVe text files (`word dim1 dim2 ...`) into a token-to-vector mapping.
- Returns cleaned tokens and their corresponding vectors in the same order.
- Handles out-of-vocabulary (OOV) tokens with zero vectors, so token/vector lengths always match.
- Includes unit tests using a tiny local GloVe fixture; tests do not require downloading a large pretrained model or embedding file.

## Project structure

```text
reusable_text_preprocessing/
├── preprocessing/
│   ├── __init__.py
│   └── text_preprocessor.py
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   └── test_preprocessor.py
├── examples/
│   └── basic_usage.py
├── data/
│   └── .gitkeep
├── .gitignore
├── requirements.txt
├── pyproject.toml
└── README.md
```

## 1. Setup

Python 3.9 or newer is recommended.

```bash
python -m venv .venv
```

Activate it:

**Windows PowerShell**
```powershell
.venv\Scripts\Activate.ps1
```

**macOS/Linux**
```bash
source .venv/bin/activate
```

Install dependencies:

```bash
python -m pip install -r requirements.txt
```

Install the English spaCy model:

```bash
python -m spacy download en_core_web_sm
```

> The module can also accept an already-created spaCy pipeline. Unit tests use `spacy.blank("en")`, so the test suite does not need the downloaded model.

## 2. Add pretrained GloVe embeddings

Download a GloVe text-format file from the official Stanford NLP GloVe page:
https://nlp.stanford.edu/projects/glove/

For example, after extracting a GloVe archive, place a text file such as `glove.6B.100d.txt` in the project's `data/` folder.

Do not commit large embedding files to GitHub unless the repository's size and the embedding license make that appropriate. The `data/` folder is ignored by Git except for `.gitkeep`.

## 3. Quick start

```python
from preprocessing import TextPreprocessor

processor = TextPreprocessor(
    spacy_model="en_core_web_sm",
    embedding_path="data/glove.6B.100d.txt",
)

tokens, vectors = processor.preprocess(
    "Natural Language Processing is amazing!",
    remove_stopwords=True,
)

print(tokens)
print(len(tokens), len(vectors))
print(vectors[0].shape if vectors else "No tokens")
```

`tokens[i]` and `vectors[i]` always refer to the same token. Vectors are NumPy arrays. Unknown words receive an all-zero vector of the configured embedding dimension.

### Without embeddings

You can still clean text without loading GloVe:

```python
processor = TextPreprocessor(spacy_model="en_core_web_sm")
tokens, vectors = processor.preprocess("This is a simple example.")
# vectors is [] when no embedding table has been configured.
```

### Use a custom spaCy pipeline

```python
import spacy
from preprocessing import TextPreprocessor

nlp = spacy.blank("en")
processor = TextPreprocessor(nlp=nlp)
tokens, vectors = processor.preprocess("A lightweight example", remove_stopwords=False)
```

A blank pipeline tokenizes text but does not perform the full linguistic analysis of `en_core_web_sm`. Use the trained model for lemmatization and richer linguistic annotations.

## 4. Run the example

```bash
python examples/basic_usage.py
```

If no GloVe file is present, the example still runs and demonstrates token cleaning; vector output will be empty.

## 5. Run tests

```bash
python -m pytest -v
```

## API

### `TextPreprocessor(...)`

- `spacy_model`: spaCy model name; default is `en_core_web_sm`.
- `nlp`: optional preloaded spaCy `Language` pipeline. If supplied, it takes precedence over `spacy_model`.
- `embedding_path`: optional path to a GloVe text file.
- `embedding_dim`: optional expected vector dimension. If omitted, it is inferred from the first valid GloVe row.

### `preprocess(text, remove_stopwords=False, lowercase=True, lemmatize=False)`

Returns a pair:

1. `cleaned_tokens`: list of normalized token strings.
2. `vectors`: list of NumPy vectors in the same order, when embeddings are loaded; otherwise an empty list.

Punctuation and whitespace are excluded. Stop words are excluded only when `remove_stopwords=True`. If `lemmatize=True`, spaCy lemmas are used; otherwise original token forms are used (lowercased by default).

### `load_glove_embeddings(path, embedding_dim=None, max_words=None)`

Loads a standard whitespace-separated GloVe text file. Returns `(embedding_dict, inferred_dimension)`. Malformed rows and rows with inconsistent dimensions are skipped.

## Notes and limitations

- GloVe files can be large and may require several GB of RAM depending on vocabulary and dimension.
- This loader is intended for standard text-format GloVe files, not binary word2vec files.
- GloVe vectors are static word embeddings; they are not contextual embeddings.
- The package does not silently download datasets or pretrained weights.
