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
__default_parquet_path = "./dataset/spam.parquet"


def load_data_csv(csv_path: str | None = None) -> pd.DataFrame:
    path = csv_path or __default_csv_path
    if not os.path.exists(path):
        path = __default_csv_path
    df: pd.DataFrame = pd.read_csv(path, encoding="latin-1")
    if not {"label", "text"}.issubset(df.columns):
        raise ValueError("CSV must have 'label' and 'text' columns")
    return df


def load_data_parquet(parquet_path: str | None = None) -> pd.DataFrame:
    path = parquet_path or __default_parquet_path
    if not os.path.exists(path):
        path = __default_parquet_path
    df: pd.DataFrame = pd.read_parquet(path)
    if not {"label", "text"}.issubset(df.columns):
        raise ValueError("Parquet data must have 'label' and 'text' columns")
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
        description="Training and evaluate a spam detector",
        add_help=True,
    )
    parser.add_argument(
        "--csv",
        metavar="CSV_PATH",
        type=str,
        default=None,
        help="Path to CSV with 'label', 'text', columns",
    )
    parser.add_argument(
        "--parquet",
        metavar="PARQUET_PATH",
        type=str,
        default=None,
        help="Path to Parquet file with 'label', 'text', columns",
    )
    parser.add_argument(
        "--test-size",
        metavar="TEST_SIZE",
        type=float,
        default=0.25,
        help="How many data to remain unseen out of the database (0.25 default means 25%% of data is not used for training but tested against to find accuracy)",
    )
    parser.add_argument(
        "--save-model",
        metavar="SAVE_MODEL_PATH",
        type=str,
        default="models.pkl",
        help="Path to save trained model (default models.pkl)",
    )
    args = parser.parse_args()

    df1 = load_data_csv(args.csv)
    df2 = load_data_parquet(args.parquet)
    df = pd.concat([df1, df2], ignore_index=True)
    print(
        f"Loaded {len(df)} messages ({(df['label'] == 'spam').sum()} spam, {(df['label'] == 'not_spam').sum()} not_spam)"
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
    print("Confusion matrix (rows=true, cols=predicted), labels=['not_spam', 'spam']:")
    print(confusion_matrix(y_test, y_pred, labels=["not_spam", "spam"]))

    if args.save_model:
        joblib.dump(pipeline, args.save_model)
        print(f"\nModel saved to {args.save_model}")

    print("\n Test predictions")

    test_df: pd.DataFrame = pd.read_csv("./test_dataset.csv", encoding="latin-1")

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
