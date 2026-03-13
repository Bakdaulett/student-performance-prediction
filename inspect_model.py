from __future__ import annotations

from pathlib import Path

import pandas as pd

from data import ensure_dataset, load_dataset
from model import load_trained_model


def main() -> None:
    model_path = Path("artifacts/model.joblib")
    if not model_path.exists():
        print("model.joblib not found. First save a model from the main console app (menu option 11).")
        return

    trained = load_trained_model(model_path)
    print("\n=== Loaded model summary ===")
    print(f"Task: {trained.task}")
    print(f"Target column: {trained.target_column}")
    print(f"# Features: {len(trained.feature_columns)}")
    print("First 10 feature names:")
    for name in trained.feature_columns[:10]:
        print(f" - {name}")

    # Optional quick prediction on the first 5 rows of the dataset
    data_path = ensure_dataset(Path("student-mat.csv"))
    df = load_dataset(data_path)
    X = df[trained.feature_columns].head(5)
    y_pred = trained.pipeline.predict(X)
    print("\nSample predictions for first 5 students:")
    print(pd.DataFrame({"prediction": y_pred}))


if __name__ == "__main__":
    main()

