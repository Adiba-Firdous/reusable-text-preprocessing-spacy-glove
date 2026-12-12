"""Run with: python examples/basic_usage.py"""

from pathlib import Path
import spacy

from preprocessing import TextPreprocessor


ROOT = Path(__file__).resolve().parents[1]
glove_file = ROOT / "data" / "glove.6B.100d.txt"

# Prefer the trained English model when it has been installed.
try:
    processor = TextPreprocessor(
        spacy_model="en_core_web_sm",
        embedding_path=glove_file if glove_file.exists() else None,
    )
except OSError:
    print("en_core_web_sm is not installed; using a blank English tokenizer.")
    processor = TextPreprocessor(nlp=spacy.blank("en"))

sample = "Natural Language Processing makes computers understand human language!"
tokens, vectors = processor.preprocess(sample, remove_stopwords=True)

print("Cleaned tokens:", tokens)
if vectors:
    print("Vector count:", len(vectors))
    print("First vector:", vectors[0])
else:
    print("No GloVe file loaded; token cleaning completed without vectors.")
