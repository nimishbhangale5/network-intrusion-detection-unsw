"""
Network Intrusion Detection - UNSW-NB15
-----------------------------------------
Multi-class classification of network traffic into Normal vs. 9 attack
categories (Fuzzers, Analysis, Backdoor, DoS, Exploits, Generic,
Reconnaissance, Shellcode, Worms) using a Random Forest classifier.

Dataset: UNSW-NB15 (Moustafa & Slay, 2015)
Source:  https://research.unsw.edu.au/projects/unsw-nb15-dataset
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import joblib
import os
import sys

TRAIN_PATH = "data/UNSW_NB15_training-set.csv"
TEST_PATH = "data/UNSW_NB15_testing-set.csv"
MODEL_PATH = "model.joblib"

CATEGORICAL_COLS = ["proto", "service", "state"]
DROP_COLS = ["id", "label"]  # id is a row index; label is redundant with attack_cat
TARGET_COL = "attack_cat"


def load_data(path):
    if not os.path.exists(path):
        print(f"Error: dataset not found at '{path}'")
        sys.exit(1)
    df = pd.read_csv(path)
    df.columns = [c.strip().lower() for c in df.columns]
    return df


def preprocess(df, encoders=None, target_encoder=None, fit=True):
    """One-hot encode categorical features, label-encode the multi-class target."""
    df = df.copy()
    df[TARGET_COL] = df[TARGET_COL].fillna("Normal").str.strip()

    X = df.drop(columns=[c for c in DROP_COLS + [TARGET_COL] if c in df.columns])
    X = pd.get_dummies(X, columns=[c for c in CATEGORICAL_COLS if c in X.columns])

    if fit:
        target_encoder = LabelEncoder()
        y = target_encoder.fit_transform(df[TARGET_COL])
    else:
        y = target_encoder.transform(df[TARGET_COL])

    return X, y, target_encoder


def align_columns(X_train, X_test):
    missing_cols = set(X_train.columns) - set(X_test.columns)
    for c in missing_cols:
        X_test[c] = 0
    extra_cols = set(X_test.columns) - set(X_train.columns)
    X_test = X_test.drop(columns=extra_cols)
    return X_test[X_train.columns]


def print_feature_importance(model, feature_names, top_n=15):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1]
    print(f"\nTop {top_n} Most Important Features:")
    print("-" * 50)
    for i in range(min(top_n, len(indices))):
        print(f"{i + 1:2d}. {feature_names[indices[i]]:35s} ({importances[indices[i]]:.4f})")


def main():
    print("Loading training data...")
    df_train = load_data(TRAIN_PATH)
    X_train, y_train, target_encoder = preprocess(df_train, fit=True)
    print(f"Training samples: {X_train.shape[0]}, Features: {X_train.shape[1]}")
    print(f"Classes: {list(target_encoder.classes_)}")

    print("\nLoading test data...")
    df_test = load_data(TEST_PATH)
    X_test, y_test, _ = preprocess(df_test, target_encoder=target_encoder, fit=False)
    X_test = align_columns(X_train, X_test)
    print(f"Test samples: {X_test.shape[0]}, Features: {X_test.shape[1]}")

    print("\nTraining Random Forest classifier (multi-class)...")
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=None,
        class_weight="balanced_subsample",  # dataset is heavily imbalanced (Worms: 130 vs Normal: 56000)
        random_state=42,
        n_jobs=-1,
    )
    model.fit(X_train, y_train)

    print("\nEvaluating on held-out test set...")
    predictions = model.predict(X_test)

    print(f"\nOverall accuracy: {accuracy_score(y_test, predictions):.4f}")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test, predictions, target_names=target_encoder.classes_, zero_division=0
    ))

    print_feature_importance(model, X_train.columns)

    joblib.dump({"model": model, "target_encoder": target_encoder, "columns": X_train.columns}, MODEL_PATH)
    print(f"\nModel saved to {MODEL_PATH}")


if __name__ == "__main__":
    main()
