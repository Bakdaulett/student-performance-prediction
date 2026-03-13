from __future__ import annotations

import pandas as pd

from data import EXPECTED_COLUMNS


def print_basic_eda(df: pd.DataFrame) -> None:
    """
    Simple console EDA (no plots) to keep the project console-friendly.
    """
    print("\n--- Quick EDA ---")
    print(f"Rows: {len(df)}")
    print(f"Columns: {list(df.columns)}")

    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        print(f"Warning: Missing expected columns: {missing_cols}")

    numeric_cols = ["G1", "G2", "G3", "age", "absences"]
    print("\nNumeric summary (mean / min / max):")
    for col in numeric_cols:
        s = pd.to_numeric(df[col], errors="coerce")
        print(
            f"- {col}: mean={s.mean():.2f}, min={s.min():.0f}, max={s.max():.0f}, missing={int(s.isna().sum())}"
        )

    cat_cols = ["sex", "address", "famsize", "schoolsup", "studytime", "failures"]
    print("\nTop categories:")
    for col in cat_cols:
        vc = df[col].astype(str).value_counts(dropna=False).head(5)
        pairs = ", ".join([f"{k}={v}" for k, v in vc.items()])
        print(f"- {col}: {pairs}")
