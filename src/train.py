#!/usr/bin/env python3
"""Train and evaluate a Random Forest on the NSL-KDD dataset."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

if __package__:
    from .schema import (
        ATTACK_CLASSES,
        CATEGORICAL_FEATURES,
        CLASS_NAMES,
        DIFFICULTY_COLUMN,
        FEATURE_COLUMNS,
        LABEL_COLUMN,
        NUMERIC_FEATURES,
    )
else:
    from schema import (
        ATTACK_CLASSES,
        CATEGORICAL_FEATURES,
        CLASS_NAMES,
        DIFFICULTY_COLUMN,
        FEATURE_COLUMNS,
        LABEL_COLUMN,
        NUMERIC_FEATURES,
    )

PROJECT_ROOT = Path(__file__).resolve().parents[1]

def load_dataset(path: Path) -> tuple[pd.DataFrame, pd.Series]:
    """Load a headerless NSL-KDD file and validate its schema and labels."""
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file not found: {path}")

    raw = pd.read_csv(
        path,
        header=None,
        dtype=str,
        skipinitialspace=True,
        sep=None,
        engine="python",
    )
    if raw.shape[1] not in (len(FEATURE_COLUMNS) + 1, len(FEATURE_COLUMNS) + 2):
        raise ValueError(
            f"{path} has {raw.shape[1]} columns; expected 42 (without difficulty) "
            "or 43 (with difficulty)."
        )

    raw = raw.apply(lambda column: column.str.strip())
    columns = FEATURE_COLUMNS + [LABEL_COLUMN]
    if raw.shape[1] == len(FEATURE_COLUMNS) + 2:
        columns.append(DIFFICULTY_COLUMN)
    raw.columns = columns

    missing = raw.isna() | raw.eq("")
    rows_with_missing = missing.index[missing.any(axis=1)]
    if len(rows_with_missing):
        row_numbers = (rows_with_missing[:5] + 1).tolist()
        raise ValueError(
            f"{path} contains missing values (example row numbers: {row_numbers})."
        )

    features = raw[FEATURE_COLUMNS].copy()
    for column in NUMERIC_FEATURES:
        features[column] = pd.to_numeric(features[column], errors="coerce")
    invalid_numeric = features[list(NUMERIC_FEATURES)].isna().any(axis=1)
    if invalid_numeric.any():
        row_numbers = (invalid_numeric[invalid_numeric].index[:5] + 1).tolist()
        raise ValueError(
            f"{path} contains missing or non-numeric feature values "
            f"(example row numbers: {row_numbers})."
        )

    original_labels = (
        raw[LABEL_COLUMN]
        .astype(str)
        .str.strip()
        .str.lower()
        .str.rstrip(".")
        .str.strip()
    )
    unknown_labels = sorted(set(original_labels) - set(ATTACK_CLASSES))
    if unknown_labels:
        raise ValueError(f"{path} contains unsupported attack labels: {unknown_labels}")

    labels = original_labels.map(ATTACK_CLASSES).rename(LABEL_COLUMN)
    return features, labels


def build_model() -> Pipeline:
    preprocessing = ColumnTransformer(
        transformers=[
            ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES)
        ],
        remainder="passthrough",
    )
    return Pipeline(
        steps=[
            ("preprocessing", preprocessing),
            (
                "classifier",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced_subsample",
                    random_state=42,
                    n_jobs=-1,
                ),
            ),
        ]
    )


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Train and evaluate a Random Forest on NSL-KDD."
    )
    parser.add_argument(
        "--train",
        type=Path,
        default=PROJECT_ROOT / "data" / "KDDTrain+.txt",
        help="Path to KDDTrain+.txt",
    )
    parser.add_argument(
        "--test",
        type=Path,
        default=PROJECT_ROOT / "data" / "KDDTest+.txt",
        help="Path to KDDTest+.txt",
    )
    parser.add_argument(
        "--model-out",
        type=Path,
        default=PROJECT_ROOT / "models" / "random_forest.joblib",
        help="Where to save the trained model",
    )
    args = parser.parse_args()

    try:
        train_features, train_labels = load_dataset(args.train)
        test_features, test_labels = load_dataset(args.test)
    except (FileNotFoundError, ValueError, pd.errors.ParserError) as error:
        print(f"Dataset error: {error}", file=sys.stderr)
        return 1

    model = build_model()
    model.fit(train_features, train_labels)
    predictions = model.predict(test_features)

    print("Test-set precision and recall by class:")
    print(
        classification_report(
            test_labels,
            predictions,
            labels=CLASS_NAMES,
            target_names=CLASS_NAMES,
            zero_division=0,
            digits=4,
        )
    )

    args.model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, args.model_out)
    print(f"Trained model saved to: {args.model_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
