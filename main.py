import argparse
import os

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics._classification import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

__default_csv_path = "./dataset/spam.csv"


def load_data(csv_path: str | None = None) -> pd.DataFrame:
    path = csv_path or __default_csv_path
    if not os.path.exists(path):
        path = __default_csv_path
    df: pd.DataFrame = pd.read_csv(path, encoding="latin-1")
    if not {"label", "text"}.issubset(df.columns):
        raise ValueError("CSV must have 'label' and 'text' columns")
    return df


def build_pipeline() -> Pipeline:
    """TF-IDF + Multinominal Naive Bayes pipeline."""
    return Pipeline(
        [
            (
                "tdfidf",
                TfidfVectorizer(
                    lowercase=True,
                    stop_words="english",
                    ngram_range=(1, 2),
                    min_df=1,
                    max_df=0.95,
                ),
            ),
            ("clf", MultinomialNB(alpha=0.1)),
        ]
    )


def main():
    if not os.path.exists(__default_csv_path):
        raise FileExistsError(__default_csv_path)

    parser = argparse.ArgumentParser(
        description="Training and evaluate a spam detector"
    )
    parser.add_argument(
        "--csv",
        type=str,
        default=None,
        help="Path to CSV with 'label', 'text', columns",
    )
    parser.add_argument("--test-size", type=float, default=0.11)
    parser.add_argument(
        "--save-model",
        type=str,
        default="models.pkl",
        help="Path to save trained model (default models.pkl)",
    )
    args = parser.parse_args()
    df = load_data(args.csv)
    print(
        f"Loaded {len(df)} messages ({(df.label == 'spam').sum()} spam, {(df.label == 'ham').sum()} ham)"
    )

    x_train, x_test, y_train, y_test = train_test_split(
        df["text"],
        df["label"],
        test_size=args.test_size,
        random_state=42,
        stratify=df["label"],
    )

    pipeline = build_pipeline()
    pipeline.fit(x_train, y_train)

    y_pred = pipeline.predict(x_test)

    print("\n--- Evaluation ---")
    print(f"Accuracy: {accuracy_score(y_test, y_pred):.3f}")
    print("\nClassification report:")
    print(classification_report(y_test, y_pred))
    print("Confusion matrix (rows=true, cols=predicted), labels=['ham', 'spam']:")
    print(confusion_matrix(y_test, y_pred, labels=["ham", "spam"]))

    if args.save_model:
        joblib.dump(pipeline, args.save_model)
        print(f"\nModel saved to {args.save_model}")

    print("\n Test predictions")

    test_df: pd.DataFrame = pd.read_csv("test_dataset.csv")

    texts = test_df["text"].to_list()

    preds = pipeline.predict(texts)
    probs = pipeline.predict_proba(texts)
    classes = pipeline.classes_

    total = len(preds)
    sum: int | float = 0
    for text, pred, prob in zip(texts, preds, probs):
        confidence = dict(zip(classes, prob))
        print(f"- '{text[:50]}...' -> {pred} (confidence: {confidence[pred]:.2f})")
        sum += confidence[pred]

    average = sum / total
    print(f"Average confidence: {average:.2f}")
    test_df["predicted"] = preds
    test_df["correct"] = test_df["label"] == test_df["predicted"]

    accuracy = test_df["correct"].mean()
    print(f"Accuracy: {accuracy:.2%}")

    wrong = test_df[~test_df["correct"]]
    print(wrong[["text", "label", "predicted"]].to_string())


if __name__ == "__main__":
    main()
