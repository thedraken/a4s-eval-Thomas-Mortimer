import argparse
import random

import nltk
import pandas as pd
import stanza
from datasets import load_dataset
from nltk.corpus import wordnet as wn

stanza.download("en")
nlp = stanza.Pipeline("en", processors="tokenize,pos,lemma")
nltk.download("wordnet")


def random_noun_synonym(word):
    synsets = wn.synsets(word, pos=wn.NOUN)
    lemmas = {lemma.name().replace("_", " ") for s in synsets for lemma in s.lemmas()}
    lemmas.discard(word)
    return random.choice(list(lemmas)) if lemmas else word


def adjective_synonym(word):
    """Return a random adjective synonym using WordNet (if any exist)."""
    synsets = wn.synsets(word, pos=wn.ADJ)
    lemmas = set()

    for syn in synsets:
        for lemma in syn.lemmas():
            candidate = lemma.name().replace("_", " ")
            if candidate.lower() != word.lower():
                lemmas.add(candidate)

    return random.choice(list(lemmas)) if lemmas else word


def transform_text(text: str):
    """
    Transforms the input text by analysing its grammatical structure and
    replacing specific parts of speech with similar terms.

    Parameters:
    text (str): The input text to process.

    Returns:
    str: The transformed text with changes applied to nouns and adjectives.
    """
    doc = nlp(text)
    out = []

    for sent in doc.sentences:
        for word in sent.words:
            if word.upos == "NOUN":
                out.append(random_noun_synonym(word.text))
            elif word.upos == "ADJ":
                out.append(adjective_synonym(word.text))
            else:
                out.append(word.text)

    return " ".join(out)


def generate_csv(limit, output):
    """
    Generates a CSV file containing a subset of the IMDB dataset with original text,
    transformed text, and corresponding labels.

    Args:
        limit (int): The maximum number of samples to process from the dataset.
        output (str): The file path where the resulting CSV file will be saved.

    Raises:
        None
    """
    print("Downloading IMDB dataset...")
    imdb = load_dataset("imdb")

    rows = []

    print("Processing IMDB samples...")
    for i, sample in enumerate(imdb["train"]):
        print(f"Processing IMDB sample {i+1}/{limit}...")
        if i >= limit:
            break

        original = sample["text"]
        transformed = transform_text(original)
        label = sample["label"]

        rows.append(
            {"text_original": original, "text_transformed": transformed, "label": label}
        )

    df = pd.DataFrame(rows)
    df.to_csv(output, index=False)
    print(f"\nSaved CSV → {output}")


def main():
    """
    Parses command-line arguments and generates a transformed IMDB CSV file.

    Arguments:
        --limit: int
            The number of IMDB samples to convert. Defaults to 500.
        --output: str
            The output CSV filename. Defaults to "imdb_transformed.csv".
    """
    parser = argparse.ArgumentParser(description="Generate transformed IMDB CSV")
    parser.add_argument(
        "--limit", type=int, default=500, help="Number of IMDB samples to convert"
    )
    parser.add_argument(
        "--output", type=str, default="imdb_transformed.csv", help="Output CSV filename"
    )

    args = parser.parse_args()
    generate_csv(args.limit, args.output)


if __name__ == "__main__":
    main()
