"""
predict.py
----------
Loads the trained IDS pipeline and classifies new network flow records.

Run:
    python predict.py --input ../data/sample_new_traffic.csv
"""
import argparse

import joblib
import pandas as pd

from train_model import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def load_pipeline(model_path):
    return joblib.load(model_path)


def predict(df: pd.DataFrame, pipeline: dict) -> pd.DataFrame:
    scaler = pipeline["scaler"]
    encoders = pipeline["categorical_encoders"]
    label_encoder = pipeline["label_encoder"]
    model = pipeline["model"]
    feature_cols = pipeline["feature_cols"]

    df = df.copy()
    for col, le in encoders.items():
        # map unseen categories to the most frequent known class to avoid crashes
        known = set(le.classes_)
        df[col] = df[col].apply(lambda v: v if v in known else le.classes_[0])
        df[col] = le.transform(df[col])

    X = df[feature_cols].values
    X_scaled = scaler.transform(X)

    preds = model.predict(X_scaled)
    probs = model.predict_proba(X_scaled)

    df["predicted_label"] = label_encoder.inverse_transform(preds)
    df["confidence"] = probs.max(axis=1).round(3)
    return df


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, required=True, help="CSV of new packet records")
    parser.add_argument("--model", type=str, default="../models/ids_model.joblib")
    parser.add_argument("--out", type=str, default="../reports/predictions.csv")
    args = parser.parse_args()

    pipeline = load_pipeline(args.model)
    df = pd.read_csv(args.input)
    results = predict(df, pipeline)
    results.to_csv(args.out, index=False)

    print(results[["predicted_label", "confidence"]].value_counts())
    print(f"\nPredictions saved to {args.out}")


if __name__ == "__main__":
    main()
