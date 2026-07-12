"""
train_model.py
---------------
Preprocesses the network traffic dataset and trains a supervised
classifier to detect intrusions (DDoS / Port Scan) vs. benign traffic.

Pipeline:
  1. Load raw packet-level dataset (40,000+ records, 15+ features).
  2. Encode categorical fields (protocol_type, service, flag).
  3. Scale numeric features.
  4. Train/test split (stratified, 80/20).
  5. Train a tuned RandomForestClassifier.
  6. Evaluate: accuracy, precision/recall/F1, confusion matrix,
     and false-positive rate (benign traffic misclassified as attack).
  7. Persist the trained model + preprocessing artifacts.

Run:
    python train_model.py --data ../data/network_traffic.csv
"""

import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

CATEGORICAL_FEATURES = ["protocol_type", "service", "flag"]
NUMERIC_FEATURES = [
    "duration", "src_port", "dst_port", "src_bytes", "dst_bytes", "ttl",
    "window_size", "count", "srv_count", "serror_rate", "rerror_rate",
    "same_srv_rate", "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "flow_bytes_per_sec",
    "flow_pkts_per_sec",
]
TARGET = "label"


def preprocess(df: pd.DataFrame):
    """Encode categoricals and scale numeric features. Returns X, y, encoders."""
    df = df.copy()
    encoders = {}
    for col in CATEGORICAL_FEATURES:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        encoders[col] = le

    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df[TARGET])

    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    return X_scaled, y, feature_cols, encoders, label_encoder, scaler


def false_positive_rate(y_true, y_pred, benign_idx):
    """
    FPR = benign samples incorrectly classified as an attack /
          total actual benign samples.
    This is the standard IDS metric: how often we cry wolf on clean traffic.
    """
    actual_benign = (y_true == benign_idx)
    false_alarms = actual_benign & (y_pred != benign_idx)
    return false_alarms.sum() / actual_benign.sum()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="../data/network_traffic.csv")
    parser.add_argument("--model_out", type=str, default="../models/ids_model.joblib")
    parser.add_argument("--report_out", type=str, default="../reports/evaluation_report.json")
    args = parser.parse_args()

    print(f"Loading dataset from {args.data} ...")
    df = pd.read_csv(args.data)
    print(f"Loaded {len(df):,} records with {df.shape[1]} columns")
    print(f"Class distribution:\n{df[TARGET].value_counts()}\n")

    X, y, feature_cols, encoders, label_encoder, scaler = preprocess(df)
    print(f"Extracted {len(feature_cols)} features: {feature_cols}\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {len(X_train):,} | Test size: {len(X_test):,}\n")

    # Tuned to balance recall on attacks with a low false-positive rate on benign traffic.
    clf = RandomForestClassifier(
        n_estimators=250,
        max_depth=12,
        min_samples_leaf=6,
        min_samples_split=10,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1,
    )
    print("Training RandomForestClassifier ...")
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    report = classification_report(
        y_test, y_pred, target_names=label_encoder.classes_, output_dict=True
    )
    cm = confusion_matrix(y_test, y_pred)

    benign_idx = list(label_encoder.classes_).index("BENIGN")
    fpr = false_positive_rate(y_test, y_pred, benign_idx)

    print("=" * 60)
    print(f"Test Accuracy:            {acc * 100:.2f}%")
    print(f"False Positive Rate:      {fpr * 100:.2f}%  (benign flagged as attack)")
    print("=" * 60)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))
    print("Confusion Matrix (rows=actual, cols=predicted):")
    print(pd.DataFrame(cm, index=label_encoder.classes_, columns=label_encoder.classes_))

    # feature importance
    importances = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
    print("\nTop 10 most important features:")
    print(importances.head(10))

    # Persist model + preprocessing artifacts
    joblib.dump(
        {
            "model": clf,
            "scaler": scaler,
            "categorical_encoders": encoders,
            "label_encoder": label_encoder,
            "feature_cols": feature_cols,
        },
        args.model_out,
    )
    print(f"\nModel + preprocessing pipeline saved to {args.model_out}")

    results = {
        "n_records": int(len(df)),
        "n_features": len(feature_cols),
        "test_accuracy_pct": round(acc * 100, 2),
        "false_positive_rate_pct": round(fpr * 100, 2),
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "class_labels": list(label_encoder.classes_),
        "top_features": importances.head(10).round(4).to_dict(),
    }
    with open(args.report_out, "w") as f:
        json.dump(results, f, indent=2)
    print(f"Evaluation report saved to {args.report_out}")


if __name__ == "__main__":
    main()
