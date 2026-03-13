from __future__ import annotations

from pathlib import Path

from analysis import print_basic_eda
from data import ensure_dataset, load_dataset
from model import (
    compare_models,
    error_analysis,
    evaluate_model,
    feature_selection_experiment,
    save_metrics,
    save_trained_model,
    train_model,
    tune_random_forest,
)
from predict import interactive_predict


def _prompt_int(prompt: str, valid: set[int]) -> int:
    while True:
        raw = input(prompt).strip()
        try:
            value = int(raw)
        except ValueError:
            print("Please enter a number.")
            continue
        if value not in valid:
            print(f"Please choose one of: {sorted(valid)}")
            continue
        return value


def _prompt_path(prompt: str, default: Path) -> Path:
    raw = input(f"{prompt} [{default}]: ").strip()
    return Path(raw) if raw else default


def main() -> None:
    project_root = Path(__file__).resolve().parent
    dataset_path = project_root / "student_data.csv"
    artifacts_dir = project_root / "artifacts"
    reports_dir = project_root / "reports"

    df = None
    trained = None
    last_metrics = None

    while True:
        print(
            "\n Student Performance Prediction\n"
            "1) Load/prepare dataset\n"
            "2) Show quick EDA summary\n"
            "3) Train model (regression or classification)\n"
            "4) Compare several models (for justification)\n"
            "5) Hyperparameter tuning for Random Forest\n"
            "6) Feature selection experiment (SelectKBest)\n"
            "7) Evaluate last trained model (with confusion matrix/metrics)\n"
            "8) Error analysis on last trained model\n"
            "9) Predict for a new student (using last trained model)\n"
            "10) Save last metrics report (JSON)\n"
            "11) Save last trained model\n"
            "12) Exit\n"
        )

        choice = _prompt_int(
            "Select an option: ",
            valid={1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12},
        )

        if choice == 1:
            dataset_path = _prompt_path("Dataset path", dataset_path)
            try:
                ensured_path = ensure_dataset(dataset_path)
                df = load_dataset(ensured_path)
                print(f"Loaded dataset: {ensured_path} ({len(df)} rows)")
            except Exception as e:
                print(f"Failed to load/prepare dataset: {e}")

        elif choice == 2:
            if df is None:
                print("Load the dataset first (option 1).")
                continue
            print_basic_eda(df)

        elif choice == 3:
            if df is None:
                print("Load the dataset first (option 1).")
                continue
            task = _prompt_int(
                "Choose task: 1) Regression (predict math score)  2) Classification (pass/fail): ",
                valid={1, 2},
            )
            try:
                trained = train_model(df, task="regression" if task == 1 else "classification")
                last_metrics = None
                print("Training complete.")
            except Exception as e:
                print(f"Training failed: {e}")

        elif choice == 4:
            if df is None:
                print("Load the dataset first (option 1).")
                continue
            task = _prompt_int(
                "Compare for: 1) Regression  2) Classification: ",
                valid={1, 2},
            )
            try:
                compare_models(df, task="regression" if task == 1 else "classification")
            except Exception as e:
                print(f"Model comparison failed: {e}")

        elif choice == 5:
            if df is None:
                print("Load the dataset first (option 1).")
                continue
            task = _prompt_int(
                "Tune for: 1) Regression  2) Classification: ",
                valid={1, 2},
            )
            try:
                tune_random_forest(df, task="regression" if task == 1 else "classification")
            except Exception as e:
                print(f"Hyperparameter tuning failed: {e}")

        elif choice == 6:
            if df is None:
                print("Load the dataset first (option 1).")
                continue
            task = _prompt_int(
                "Run feature selection for: 1) Regression  2) Classification: ",
                valid={1, 2},
            )
            try:
                feature_selection_experiment(df, task="regression" if task == 1 else "classification")
            except Exception as e:
                print(f"Feature selection experiment failed: {e}")

        elif choice == 7:
            if df is None or trained is None:
                print("Load dataset and train a model first (options 1 and 3).")
                continue
            try:
                last_metrics = evaluate_model(df, trained)
                print("Evaluation complete.")
            except Exception as e:
                print(f"Evaluation failed: {e}")

        elif choice == 8:
            if df is None or trained is None:
                print("Load dataset and train a model first (options 1 and 3).")
                continue
            try:
                error_analysis(df, trained)
            except Exception as e:
                print(f"Error analysis failed: {e}")

        elif choice == 9:
            if trained is None:
                print("Train a model first (option 3).")
                continue
            try:
                interactive_predict(trained)
            except Exception as e:
                print(f"Prediction failed: {e}")

        elif choice == 10:
            if last_metrics is None:
                print("No metrics yet. Run evaluation first (option 7).")
                continue
            reports_dir.mkdir(parents=True, exist_ok=True)
            out_path = reports_dir / "metrics.json"
            try:
                save_metrics(last_metrics, out_path)
                print(f"Saved metrics report to: {out_path}")
            except Exception as e:
                print(f"Failed to save metrics: {e}")

        elif choice == 11:
            if trained is None:
                print("No trained model yet. Train first (option 3).")
                continue
            artifacts_dir.mkdir(parents=True, exist_ok=True)
            out_path = artifacts_dir / "model.joblib"
            try:
                save_trained_model(trained, out_path)
                print(f"Saved model to: {out_path}")
            except Exception as e:
                print(f"Failed to save model: {e}")

        elif choice == 12:
            print("Goodbye.")
            return


if __name__ == "__main__":
    main()
