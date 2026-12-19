
import json
import os
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from nlp_utils import tokenize_and_stem

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def train():

    # Load the chatbot dataset
    with open(
        os.path.join(BASE_DIR, "intents.json"),
        encoding="utf-8"
    ) as file:
        data = json.load(file)

    sentences = []
    labels = []

    # Extract patterns and intent tags
    for intent in data["intents"]:
        for pattern in intent["patterns"]:
            sentences.append(pattern)
            labels.append(intent["tag"])

    # Create the machine learning pipeline
    pipeline = Pipeline([
        (
            "tfidf",
            TfidfVectorizer(
                tokenizer=tokenize_and_stem,
                token_pattern=None,
                ngram_range=(1, 2)
            )
        ),
        (
            "classifier",
            LogisticRegression(
                max_iter=1000,
                class_weight="balanced"
            )
        )
    ])

    # Train the model
    pipeline.fit(sentences, labels)

    # Create model folder
    model_dir = os.path.join(BASE_DIR, "model")
    os.makedirs(model_dir, exist_ok=True)

    # Save trained model
    joblib.dump(
        pipeline,
        os.path.join(model_dir, "chatbot_model.pkl")
    )

    # Save intents
    joblib.dump(
        data["intents"],
        os.path.join(model_dir, "intents.pkl")
    )

    print("Model trained successfully!")
    print("Training examples:", len(sentences))
    print("Intent categories:", len(set(labels)))


if __name__ == "__main__":
    train()
