"""Validate uploaded connection records and classify them with a saved model."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from .schema import FEATURE_COLUMNS, NUMERIC_FEATURES


def load_model(path: Path) -> Any:
    if not path.is_file():
        raise FileNotFoundError(
            f"Trained model not found: {path}. Train it first with `python src\\train.py`."
        )
    return joblib.load(path)


def validate_records(frame: pd.DataFrame) -> pd.DataFrame:
    """Require a headered CSV/DataFrame with NSL-KDD feature columns."""
    if frame.empty:
        raise ValueError("The uploaded CSV contains no connection records.")

    normalized_columns = [str(column).strip().lower() for column in frame.columns]
    if len(set(normalized_columns)) != len(normalized_columns):
        raise ValueError("The CSV has duplicate column names.")

    normalized = frame.copy()
    normalized.columns = normalized_columns

    optional_columns = {"label", "difficulty"}
    required = set(FEATURE_COLUMNS)
    missing_columns = sorted(required - set(normalized.columns))
    unexpected_columns = sorted(set(normalized.columns) - required - optional_columns)
    if missing_columns or unexpected_columns:
        details = []
        if missing_columns:
            details.append(f"missing required columns: {missing_columns}")
        if unexpected_columns:
            details.append(f"unexpected columns: {unexpected_columns}")
        raise ValueError("Invalid CSV schema (" + "; ".join(details) + ").")

    features = normalized[FEATURE_COLUMNS].copy()
    empty_cells = features.isna() | features.eq("")
    rows_with_empty_cells = empty_cells.index[empty_cells.any(axis=1)]
    if len(rows_with_empty_cells):
        row_numbers = (rows_with_empty_cells[:5] + 2).tolist()
        raise ValueError(
            f"CSV has missing feature values (example row numbers: {row_numbers})."
        )

    for column in NUMERIC_FEATURES:
        values = pd.to_numeric(features[column], errors="coerce")
        numeric_array = values.to_numpy(dtype=float)
        invalid = values.isna().to_numpy() | ~np.isfinite(numeric_array)
        if invalid.any():
            row_numbers = (np.flatnonzero(invalid)[:5] + 2).tolist()
            raise ValueError(
                f"Column '{column}' must contain finite numeric values "
                f"(example CSV row numbers: {row_numbers})."
            )
        features[column] = values

    for column in ("protocol_type", "service", "flag"):
        features[column] = features[column].astype(str).str.strip()
        if features[column].eq("").any():
            raise ValueError(f"Column '{column}' contains empty values.")

    return features


def detect_records(frame: pd.DataFrame, model: Any) -> pd.DataFrame:
    features = validate_records(frame)
    predictions = model.predict(features)

    results = frame.copy()
    results["predicted_class"] = predictions
    results["is_alert"] = results["predicted_class"] != "normal"
    return results


def detect_csv(source: Any, model: Any) -> pd.DataFrame:
    """Read a headered CSV stream, validate it, and append predictions."""
    frame = pd.read_csv(source)
    return detect_records(frame, model)
