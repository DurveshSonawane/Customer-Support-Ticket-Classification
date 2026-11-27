"""Compare ticket classifiers on the original notebook's holdout split."""

from pathlib import Path

import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent


def main():
    tickets = pd.read_csv(ROOT / "customer_support_tickets.csv")
    text = tickets["Ticket Subject"].fillna("") + " " + tickets["Ticket Description"].fillna("")
    target = tickets["Ticket Type"]
    x_train, x_test, y_train, y_test = train_test_split(
        text, target, test_size=0.2, random_state=42,
    )
    vectorizer = TfidfVectorizer(max_features=8000, stop_words="english", ngram_range=(1, 2))
    train_vectors = vectorizer.fit_transform(x_train)
    test_vectors = vectorizer.transform(x_test)
    models = {
        "Majority class": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": LogisticRegression(max_iter=1000, random_state=42),
        "Linear SVM": LinearSVC(random_state=42),
    }
    labels = sorted(target.unique())
    print(f"Train: {len(y_train)}. Test: {len(y_test)}. Majority: {y_train.value_counts().idxmax()}.")
    for name, model in models.items():
        model.fit(train_vectors, y_train)
        prediction = model.predict(test_vectors)
        print(f"{name}: accuracy={accuracy_score(y_test, prediction):.4f}, "
              f"macro-F1={f1_score(y_test, prediction, average='macro'):.4f}")
        recalls = recall_score(y_test, prediction, labels=labels, average=None, zero_division=0)
        print(dict(zip(labels, (round(float(value), 4) for value in recalls))))


if __name__ == "__main__":
    main()
