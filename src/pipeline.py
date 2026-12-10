"""Data loading, model training, prediction and explanation helpers for SpamGuard AI."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = ROOT / "data" / "spam.csv"
MODEL_PATH = ROOT / "models" / "spam_model.pkl"
METRICS_PATH = ROOT / "models" / "metrics.json"
RANDOM_STATE = 42
MAX_EXPLAIN_TOKENS = 150


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_dataset(path: Path = DATA_PATH) -> tuple[pd.DataFrame, dict]:
    """Load the SMS Spam Collection and return (clean_dataframe, info).

    Labels: 0 = ham (not spam), 1 = spam. Exact duplicate messages are removed so
    the same text can never appear in both the training and the test split.
    """
    raw = pd.read_csv(path, encoding="latin-1")
    df = raw[["v1", "v2"]].copy()
    df.columns = ["label", "message"]
    df["label"] = df["label"].map({"ham": 0, "spam": 1})
    df = df.dropna()
    raw_rows = len(df)
    df = df.drop_duplicates().reset_index(drop=True)
    df["label"] = df["label"].astype(int)
    info = {
        "raw_rows": int(raw_rows),
        "duplicates_removed": int(raw_rows - len(df)),
        "total": int(len(df)),
        "spam": int((df["label"] == 1).sum()),
        "ham": int((df["label"] == 0).sum()),
    }
    return df, info


# ----------------------------------------------------------------------
# Training
# ----------------------------------------------------------------------
def _tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(lowercase=True, sublinear_tf=True, ngram_range=(1, 2))


def _char_tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(
        lowercase=True,
        sublinear_tf=True,
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=2,
    )


def candidate_models() -> dict[str, Pipeline]:
    """The models that are trained and compared."""
    return {
        "Logistic Regression": Pipeline(
            [
                ("tfidf", _tfidf()),
                (
                    "clf",
                    LogisticRegression(
                        C=10, class_weight="balanced", max_iter=2000
                    ),
                ),
            ]
        ),
        "Naive Bayes": Pipeline(
            [("tfidf", _tfidf()), ("clf", MultinomialNB(alpha=0.1))]
        ),
        "Linear SVM": Pipeline(
            [
                ("tfidf", _tfidf()),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(class_weight="balanced"), cv=5
                    ),
                ),
            ]
        ),
        "Word + Char Logistic Regression": Pipeline(
            [
                (
                    "features",
                    FeatureUnion([("word", _tfidf()), ("char", _char_tfidf())]),
                ),
                (
                    "clf",
                    LogisticRegression(
                        C=10, class_weight="balanced", max_iter=3000
                    ),
                ),
            ]
        ),
    }

def _evaluate(model: Pipeline, X_test, y_test) -> dict:
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred)),
        "f1": float(f1_score(y_test, pred)),
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "_proba": proba,
    }


def train_and_save(verbose: bool = False) -> dict:
    """Train all candidate models, keep the best one (by F1) and save it + metrics."""
    df, info = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        df["message"],
        df["label"],
        test_size=0.20,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    results, fitted = [], {}
    for name, pipe in candidate_models().items():
        if verbose:
            print(f"Training {name} ...")
        pipe.fit(X_train, y_train)
        res = _evaluate(pipe, X_test, y_test)
        res["model"] = name
        results.append(res)
        fitted[name] = pipe
        if verbose:
            print(
                f"  accuracy={res['accuracy']:.4f}  precision={res['precision']:.4f}  "
                f"recall={res['recall']:.4f}  f1={res['f1']:.4f}"
            )

    best = max(results, key=lambda r: r["f1"])
    best_name = best["model"]

    # ROC curve of the best model on a fixed 101-point grid (keeps the JSON small)
    fpr, tpr, _ = roc_curve(y_test, best["_proba"])
    grid = np.linspace(0, 1, 101)
    roc = {"fpr": grid.tolist(), "tpr": np.interp(grid, fpr, tpr).tolist()}

    comparison = [
        {k: v for k, v in r.items() if k not in ("_proba", "confusion_matrix")}
        for r in results
    ]
    metrics = {
        "best_model": best_name,
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "dataset": info,
        "test_size": int(len(y_test)),
        "best": {k: v for k, v in best.items() if k not in ("_proba", "model")},
        "comparison": comparison,
        "roc": roc,
    }

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[best_name], MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    if verbose:
        print(f"\nBest model: {best_name}")
        print(f"Saved model   -> {MODEL_PATH}")
        print(f"Saved metrics -> {METRICS_PATH}")
    return metrics


def load_model() -> Pipeline:
    """Load the saved model; (re)train automatically if it is missing or incompatible."""
    if MODEL_PATH.exists():
        try:
            return joblib.load(MODEL_PATH)
        except Exception:  # e.g. saved with a different scikit-learn version
            pass
    train_and_save()
    return joblib.load(MODEL_PATH)


def load_metrics() -> dict:
    if not METRICS_PATH.exists():
        train_and_save()
    return json.loads(METRICS_PATH.read_text())


# ----------------------------------------------------------------------
# Prediction
# ----------------------------------------------------------------------
def predict_text(model: Pipeline, text: str, threshold: float = 0.5) -> dict:
    spam_p = float(model.predict_proba([text])[0][1])
    return {
        "is_spam": spam_p >= threshold,
        "spam_probability": spam_p,
        "ham_probability": 1 - spam_p,
    }


def predict_many(
    model: Pipeline, texts: list[str], threshold: float = 0.5
) -> pd.DataFrame:
    probs = model.predict_proba(list(texts))[:, 1]
    return pd.DataFrame(
        {
            "message": texts,
            "prediction": np.where(probs >= threshold, "SPAM", "NOT SPAM"),
            "spam_probability_%": np.round(probs * 100, 2),
        }
    )


def explain_words(model: Pipeline, text: str) -> tuple[list[str], list[float]]:
    """Word-level explanation by occlusion.

    For every word we remove it and measure how much the spam probability drops.
    Positive score = the word pushes the message towards SPAM,
    negative score = it pushes towards NOT SPAM. Works with any model.
    """
    tokens = text.split()
    if not tokens:
        return [], []
    limit = min(len(tokens), MAX_EXPLAIN_TOKENS)
    variants = [" ".join(tokens[:i] + tokens[i + 1 :]) for i in range(limit)]
    base = model.predict_proba([text])[0][1]
    probs = model.predict_proba(variants)[:, 1]
    scores = [float(base - p) for p in probs] + [0.0] * (len(tokens) - limit)
    return tokens, scores