"""Dataset loading, validation and data-quality profiling."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

from src.config import REQUIRED_COLUMNS, TARGET_COLUMN, DATE_COLUMN

PathLike = Union[str, Path]


def load_dataset(source: PathLike) -> pd.DataFrame:
    """Load CSV, validate required columns, parse dates and sort chronologically."""
    df = pd.read_csv(source)
    missing_columns = sorted(set(REQUIRED_COLUMNS) - set(df.columns))
    if missing_columns:
        raise ValueError(f"Dataset is missing required columns: {missing_columns}")

    df[DATE_COLUMN] = pd.to_datetime(df[DATE_COLUMN], errors="coerce")
    if df[DATE_COLUMN].isna().any():
        bad_count = int(df[DATE_COLUMN].isna().sum())
        raise ValueError(f"Found {bad_count} rows with invalid dates in '{DATE_COLUMN}'.")

    numeric_columns = [
        "Base_Sales", "Marketing_Effect", "Seasonal_Effect", "Price",
        "Discount", "Competitor_Price", "Stock_Availability", TARGET_COLUMN,
    ]
    for column in numeric_columns:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    if df[TARGET_COLUMN].isna().any():
        raise ValueError("Demand contains missing or non-numeric values. Target rows cannot be silently dropped.")
    if (df[TARGET_COLUMN] < 0).any():
        raise ValueError("Demand contains negative values; review the source data before training.")

    # Do not drop repeated Date/Product_ID combinations: they are not proof of
    # duplicate observations. Only exact row duplicates are counted.
    df = df.sort_values(DATE_COLUMN, kind="stable").reset_index(drop=True)
    return df


def build_quality_report(df: pd.DataFrame) -> dict:
    numeric = df.select_dtypes(include=[np.number])
    missing = df.isna().sum()
    report = {
        "rows": int(len(df)),
        "columns": int(df.shape[1]),
        "date_start": str(df[DATE_COLUMN].min().date()),
        "date_end": str(df[DATE_COLUMN].max().date()),
        "unique_dates": int(df[DATE_COLUMN].nunique()),
        "products": sorted(df["Product_ID"].dropna().astype(str).unique().tolist()),
        "missing_values": {str(k): int(v) for k, v in missing.items() if v > 0},
        "total_missing_cells": int(missing.sum()),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "repeated_date_product_rows": int(df.duplicated([DATE_COLUMN, "Product_ID"]).sum()),
        "target": {
            "column": TARGET_COLUMN,
            "min": float(df[TARGET_COLUMN].min()),
            "median": float(df[TARGET_COLUMN].median()),
            "mean": float(df[TARGET_COLUMN].mean()),
            "max": float(df[TARGET_COLUMN].max()),
            "skewness": float(df[TARGET_COLUMN].skew()),
        },
        "correlation_with_demand": {
            str(k): float(v)
            for k, v in numeric.corr(numeric_only=True)[TARGET_COLUMN].drop(TARGET_COLUMN).items()
        },
        "categorical_cardinality": {
            col: int(df[col].nunique(dropna=False))
            for col in df.select_dtypes(include=["object", "bool"]).columns
        },
        "notes": [
            "Repeated Date/Product_ID combinations are reported, not automatically removed.",
            "Marketing_Campaign missing values will be represented as Unknown during preprocessing.",
            "Stock_Availability is a provisional predictor pending confirmation of when it is measured.",
            "No outlier rows are removed or capped automatically in Stage 1.",
        ],
    }
    return report


def save_quality_report(report: dict, output_path: PathLike) -> None:
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
