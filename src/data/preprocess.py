"""Reusable preprocessing utilities for the Telco customer churn dataset."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_TARGET_COLUMN = "churn"


def load_raw_data(file_path: str | Path) -> pd.DataFrame:
    """Load the raw customer churn CSV into a DataFrame.

    Args:
        file_path: Path to the raw CSV file.

    Returns:
        The raw data as a pandas DataFrame.

    Raises:
        FileNotFoundError: If no file exists at ``file_path``.
        ValueError: If the file exists but contains no data.
    """
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw data file not found at: {path}")

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Raw data file at {path} loaded but contains no rows.")

    return df


def standardize_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of ``df`` with column names in lowercase snake_case.

    Args:
        df: Input DataFrame.

    Returns:
        A new DataFrame with standardized column names. The original
        DataFrame is not modified.
    """
    df = df.copy()

    def to_snake_case(name: str) -> str:
        name = name.strip()
        name = re.sub(r"[\s\-]+", "_", name)
        name = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", name)
        return name.lower()

    df.columns = [to_snake_case(str(col)) for col in df.columns]
    return df


def convert_total_charges_to_numeric(
    df: pd.DataFrame, column: str = "total_charges"
) -> pd.DataFrame:
    """Convert a total-charges style column to numeric, coercing blanks to NaN.

    The IBM Telco dataset ships ``TotalCharges`` as a string column that
    contains empty strings for customers with zero tenure. Those values
    fail a direct numeric cast, so they are coerced to ``NaN`` instead.

    Args:
        df: Input DataFrame.
        column: Name of the column to convert (after standardization).

    Returns:
        A new DataFrame with ``column`` converted to a numeric dtype.

    Raises:
        KeyError: If ``column`` is not present in ``df``.
    """
    if column not in df.columns:
        raise KeyError(f"Column '{column}' not found in DataFrame.")

    df = df.copy()
    df[column] = df[column].astype(str).str.strip()
    df[column] = df[column].replace("", np.nan)
    df[column] = pd.to_numeric(df[column], errors="coerce")
    return df


def detect_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """Summarize missing values per column.

    Args:
        df: Input DataFrame.

    Returns:
        A DataFrame indexed by column name with ``missing_count`` and
        ``missing_pct`` columns, sorted by ``missing_count`` descending.
        Columns with no missing values are still included.
    """
    missing_count = df.isna().sum()
    missing_pct = (missing_count / len(df) * 100) if len(df) > 0 else missing_count * 0.0

    summary = pd.DataFrame(
        {"missing_count": missing_count, "missing_pct": missing_pct.round(2)}
    )
    return summary.sort_values("missing_count", ascending=False)


def remove_duplicate_records(
    df: pd.DataFrame, subset: str | list[str] | None = None
) -> pd.DataFrame:
    """Remove duplicate customer records.

    Args:
        df: Input DataFrame.
        subset: Column or list of columns identifying a unique customer
            (e.g. ``"customer_id"``). If ``None``, duplicates are detected
            across all columns.

    Returns:
        A new DataFrame with duplicate rows removed, keeping the first
        occurrence.
    """
    return df.drop_duplicates(subset=subset, keep="first").reset_index(drop=True)


def validate_target_column(
    df: pd.DataFrame, target_column: str = DEFAULT_TARGET_COLUMN
) -> None:
    """Validate that the target column exists and is usable for churn modeling.

    Args:
        df: Input DataFrame.
        target_column: Name of the target column to validate.

    Raises:
        KeyError: If ``target_column`` is not present in ``df``.
        ValueError: If the target column has fewer than two unique
            non-null values, or contains only null values.
    """
    if target_column not in df.columns:
        raise KeyError(f"Target column '{target_column}' not found in DataFrame.")

    non_null_values = df[target_column].dropna()
    if non_null_values.empty:
        raise ValueError(f"Target column '{target_column}' contains only null values.")

    unique_values = non_null_values.unique()
    if len(unique_values) < 2:
        raise ValueError(
            f"Target column '{target_column}' must contain at least two "
            f"distinct values, found: {unique_values.tolist()}"
        )


def clean_data(
    df: pd.DataFrame,
    target_column: str = DEFAULT_TARGET_COLUMN,
    total_charges_column: str = "total_charges",
    duplicate_subset: str | list[str] | None = None,
) -> pd.DataFrame:
    """Run the full cleaning pipeline and return a cleaned DataFrame.

    Steps applied, in order: standardize column names, convert the
    total-charges column to numeric, remove duplicate records, and
    validate the target column.

    Args:
        df: Raw input DataFrame.
        target_column: Name of the target column (after standardization).
        total_charges_column: Name of the total-charges column (after
            standardization).
        duplicate_subset: Column or list of columns identifying a unique
            customer, passed through to :func:`remove_duplicate_records`.

    Returns:
        A cleaned copy of the input DataFrame.
    """
    cleaned = standardize_column_names(df)

    if total_charges_column in cleaned.columns:
        cleaned = convert_total_charges_to_numeric(cleaned, column=total_charges_column)

    cleaned = remove_duplicate_records(cleaned, subset=duplicate_subset)
    validate_target_column(cleaned, target_column=target_column)

    return cleaned
