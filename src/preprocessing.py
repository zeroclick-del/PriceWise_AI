"""Leakage-aware chronological preprocessing for the Keras demand model."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES, NUMERIC_FEATURES, TRAIN_FRACTION,
    VALIDATION_FRACTION, TEST_FRACTION, PROCESSED_DIR, MODELS_DIR,
    REPORTS_DIR, TARGET_COLUMN, DATE_COLUMN,
)
from src.data_validation import load_dataset, build_quality_report, save_quality_report


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create calendar predictors without using future target information."""
    result = df.copy()
    date = pd.to_datetime(result[DATE_COLUMN])
    result["Year"] = date.dt.year.astype("int16")
    month_angle = 2 * np.pi * (date.dt.month - 1) / 12
    weekday_angle = 2 * np.pi * date.dt.dayofweek / 7
    result["Month_Sin"] = np.sin(month_angle)
    result["Month_Cos"] = np.cos(month_angle)
    result["DayOfWeek_Sin"] = np.sin(weekday_angle)
    result["DayOfWeek_Cos"] = np.cos(weekday_angle)

    # Normalize types and handle the known missing campaign category.
    result["Marketing_Campaign"] = result["Marketing_Campaign"].fillna("Unknown").astype(str)
    for col in ["Product_ID", "Seasonal_Trend"]:
        result[col] = result[col].fillna("Unknown").astype(str)
    result["Public_Holiday"] = result["Public_Holiday"].fillna(False).astype(str)
    return result


def chronological_split(df: pd.DataFrame):
    """Split by unique dates so records from the same date cannot cross partitions."""
    unique_dates = np.array(sorted(pd.to_datetime(df[DATE_COLUMN].unique())))
    n_dates = len(unique_dates)
    if n_dates < 10:
        raise ValueError("At least 10 unique dates are required for chronological splitting.")

    train_end = int(n_dates * TRAIN_FRACTION)
    validation_end = int(n_dates * (TRAIN_FRACTION + VALIDATION_FRACTION))
    train_cutoff = pd.Timestamp(unique_dates[train_end - 1])
    validation_cutoff = pd.Timestamp(unique_dates[validation_end - 1])

    dates = pd.to_datetime(df[DATE_COLUMN])
    train = df.loc[dates <= train_cutoff].copy()
    validation = df.loc[(dates > train_cutoff) & (dates <= validation_cutoff)].copy()
    test = df.loc[dates > validation_cutoff].copy()

    if min(len(train), len(validation), len(test)) == 0:
        raise ValueError("A chronological partition is empty. Review dataset date coverage.")
    return train, validation, test, {
        "unique_dates": n_dates,
        "train_end_date": str(train_cutoff.date()),
        "validation_end_date": str(validation_cutoff.date()),
        "test_start_date": str(pd.to_datetime(test[DATE_COLUMN]).min().date()),
    }


def build_preprocessor() -> ColumnTransformer:
    # Dense output keeps the resulting arrays straightforward to pass to Keras.
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # compatibility with older scikit-learn releases
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), NUMERIC_FEATURES),
            ("categorical", encoder, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )


def prepare_dataset(csv_path: str | Path, output_dir: str | Path | None = None) -> dict:
    df = load_dataset(csv_path)
    quality_report = build_quality_report(df)
    featured = add_calendar_features(df)
    train_df, val_df, test_df, split_info = chronological_split(featured)

    feature_columns = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    preprocessor = build_preprocessor()

    # Fit transformations ONLY on the training partition.
    X_train = preprocessor.fit_transform(train_df[feature_columns]).astype("float32")
    X_val = preprocessor.transform(val_df[feature_columns]).astype("float32")
    X_test = preprocessor.transform(test_df[feature_columns]).astype("float32")

    # Demand is right-skewed. Train on log1p target; retain raw values for
    # interpretable evaluation after applying expm1 to predictions.
    y_train_raw = train_df[TARGET_COLUMN].to_numpy(dtype="float32")
    y_val_raw = val_df[TARGET_COLUMN].to_numpy(dtype="float32")
    y_test_raw = test_df[TARGET_COLUMN].to_numpy(dtype="float32")
    y_train = np.log1p(y_train_raw).astype("float32")
    y_val = np.log1p(y_val_raw).astype("float32")
    y_test = np.log1p(y_test_raw).astype("float32")

    output_dir = Path(output_dir) if output_dir else PROCESSED_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    arrays = {
        "X_train": X_train, "X_validation": X_val, "X_test": X_test,
        "y_train": y_train, "y_validation": y_val, "y_test": y_test,
        "y_train_raw": y_train_raw, "y_validation_raw": y_val_raw, "y_test_raw": y_test_raw,
    }
    for name, array in arrays.items():
        np.save(output_dir / f"{name}.npy", array)

    joblib.dump(preprocessor, MODELS_DIR / "preprocessor.joblib")
    try:
        transformed_names = preprocessor.get_feature_names_out().tolist()
    except Exception:
        transformed_names = [f"feature_{i}" for i in range(X_train.shape[1])]

    metadata = {
        "target_column": TARGET_COLUMN,
        "target_transform": "log1p; invert predictions with expm1",
        "input_feature_count": int(X_train.shape[1]),
        "transformed_feature_names": transformed_names,
        "train_rows": int(len(train_df)),
        "validation_rows": int(len(val_df)),
        "test_rows": int(len(test_df)),
        "train_date_start": str(train_df[DATE_COLUMN].min().date()),
        "train_date_end": str(train_df[DATE_COLUMN].max().date()),
        "validation_date_start": str(val_df[DATE_COLUMN].min().date()),
        "validation_date_end": str(val_df[DATE_COLUMN].max().date()),
        "test_date_start": str(test_df[DATE_COLUMN].min().date()),
        "test_date_end": str(test_df[DATE_COLUMN].max().date()),
        "split_method": "chronological by unique date; no date appears in multiple partitions",
        "feature_columns": feature_columns,
        "provisional_feature_warning": "Confirm Stock_Availability is available before prediction; otherwise remove it and rerun preprocessing.",
    }
    (output_dir / "preprocessing_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    save_quality_report(quality_report, REPORTS_DIR / "data_quality_report.json")
    (REPORTS_DIR / "split_report.json").write_text(json.dumps(split_info | metadata, indent=2), encoding="utf-8")

    return {
        "quality_report": quality_report,
        "split_info": split_info,
        "metadata": metadata,
        "shapes": {name: list(arr.shape) for name, arr in arrays.items()},
    }


if __name__ == "__main__":
    from src.config import RAW_DATA_PATH
    result = prepare_dataset(RAW_DATA_PATH)
    print(json.dumps({"split": result["split_info"], "shapes": result["shapes"]}, indent=2))
