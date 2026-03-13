from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.feature_selection import SelectKBest, f_classif, f_regression
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


TaskType = Literal["regression", "classification"]


@dataclass(frozen=True)
class TrainedModel:
    task: TaskType
    pipeline: Any
    feature_columns: list[str]
    target_column: str


def build_pipeline(task: TaskType, categorical: list[str], numeric: list[str]) -> Any:
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    num_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])

    pre = ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, categorical),
            ("num", num_pipe, numeric),
        ]
    )

    if task == "regression":
        model = RandomForestRegressor(n_estimators=250, random_state=42)
    else:
        model = RandomForestClassifier(n_estimators=250, random_state=42)

    return Pipeline(steps=[("preprocess", pre), ("model", model)])


def _split_xy(df: pd.DataFrame, task: TaskType) -> tuple[pd.DataFrame, pd.Series]:
    categorical = [
        "school",
        "sex",
        "address",
        "famsize",
        "Pstatus",
        "Mjob",
        "Fjob",
        "reason",
        "guardian",
        "schoolsup",
        "famsup",
        "paid",
        "activities",
        "nursery",
        "higher",
        "internet",
        "romantic",
    ]
    numeric = [
        "age",
        "Medu",
        "Fedu",
        "traveltime",
        "studytime",
        "failures",
        "famrel",
        "freetime",
        "goout",
        "Dalc",
        "Walc",
        "health",
        "absences",
        "G1",
        "G2",
    ]

    feature_columns = categorical + numeric

    if task == "regression":
        target_column = "G3"
        y = pd.to_numeric(df[target_column], errors="coerce")
    else:
        # pass/fail label from final grade
        target_column = "pass_G3"
        score = pd.to_numeric(df["G3"], errors="coerce")
        y = (score >= 10).astype(int)

    X = df[feature_columns].copy()
    return X, y


def train_model(df: pd.DataFrame, task: TaskType) -> TrainedModel:
    X, y = _split_xy(df, task)

    categorical = [
        "school",
        "sex",
        "address",
        "famsize",
        "Pstatus",
        "Mjob",
        "Fjob",
        "reason",
        "guardian",
        "schoolsup",
        "famsup",
        "paid",
        "activities",
        "nursery",
        "higher",
        "internet",
        "romantic",
    ]
    numeric = [
        "age",
        "Medu",
        "Fedu",
        "traveltime",
        "studytime",
        "failures",
        "famrel",
        "freetime",
        "goout",
        "Dalc",
        "Walc",
        "health",
        "absences",
        "G1",
        "G2",
    ]
    pipeline = build_pipeline(task, categorical=categorical, numeric=numeric)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y if task == "classification" else None
    )
    pipeline.fit(X_train, y_train)

    # quick sanity metric after training
    y_pred = pipeline.predict(X_test)
    if task == "regression":
        mae = mean_absolute_error(y_test, y_pred)
        print(f"Holdout MAE: {mae:.3f}")
    else:
        acc = accuracy_score(y_test, y_pred)
        print(f"Holdout accuracy: {acc:.3f}")

    return TrainedModel(
        task=task,
        pipeline=pipeline,
        feature_columns=list(X.columns),
        target_column="G3" if task == "regression" else "pass_G3",
    )


def evaluate_model(df: pd.DataFrame, trained: TrainedModel) -> dict[str, Any]:
    X, y = _split_xy(df, trained.task)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y if trained.task == "classification" else None
    )

    trained.pipeline.fit(X_train, y_train)
    y_pred = trained.pipeline.predict(X_test)

    metrics: dict[str, Any] = {
        "task": trained.task,
        "n_rows": int(len(df)),
        "test_size": 0.25,
    }

    if trained.task == "regression":
        mse = mean_squared_error(y_test, y_pred)
        rmse = float(np.sqrt(mse))
        metrics.update(
            {
                "mae": float(mean_absolute_error(y_test, y_pred)),
                "rmse": rmse,
                "r2": float(r2_score(y_test, y_pred)),
            }
        )
        print("\n--- Regression metrics ---")
        print(f"MAE:  {metrics['mae']:.3f}")
        print(f"RMSE: {metrics['rmse']:.3f}")
        print(f"R^2:  {metrics['r2']:.3f}")
    else:
        acc = float(accuracy_score(y_test, y_pred))
        rep = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1])
        prec = float(precision_score(y_test, y_pred, pos_label=1, zero_division=0))
        rec = float(recall_score(y_test, y_pred, pos_label=1, zero_division=0))
        f1 = float(f1_score(y_test, y_pred, pos_label=1, zero_division=0))
        metrics.update(
            {
                "accuracy": acc,
                "precision_pass": prec,
                "recall_pass": rec,
                "f1_pass": f1,
                "confusion_matrix": cm.tolist(),
                "classification_report": rep,
            }
        )
        print("\n--- Classification metrics ---")
        print(f"Accuracy: {acc:.3f}")
        print("Precision (pass): {:.3f}".format(prec))
        print("Recall (pass):    {:.3f}".format(rec))
        print("F1 (pass):        {:.3f}".format(f1))
        print("\nConfusion matrix (rows=true, cols=pred, order=[fail, pass]):")
        print(cm)
        print("\nClassification report (summary):")
        for label in ["0", "1"]:
            if label in rep:
                print(
                    f"- class {label}: precision={rep[label]['precision']:.3f}, recall={rep[label]['recall']:.3f}"
                )

    return metrics


def compare_models(df: pd.DataFrame, task: TaskType) -> dict[str, dict[str, float]]:
    """
    Train several models on the same split and print a small metric table.
    Returns a nested dict: {model_name: {metric: value}}.
    """
    X, y = _split_xy(df, task)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y if task == "classification" else None
    )

    categorical = [
        "school",
        "sex",
        "address",
        "famsize",
        "Pstatus",
        "Mjob",
        "Fjob",
        "reason",
        "guardian",
        "schoolsup",
        "famsup",
        "paid",
        "activities",
        "nursery",
        "higher",
        "internet",
        "romantic",
    ]
    numeric = [
        "age",
        "Medu",
        "Fedu",
        "traveltime",
        "studytime",
        "failures",
        "famrel",
        "freetime",
        "goout",
        "Dalc",
        "Walc",
        "health",
        "absences",
        "G1",
        "G2",
    ]

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    num_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])

    pre = ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, categorical),
            ("num", num_pipe, numeric),
        ]
    )

    models: list[tuple[str, Any]] = []
    if task == "regression":
        models = [
            ("DummyRegressor", Pipeline([("preprocess", pre), ("model", DummyRegressor(strategy="mean"))])),
            ("LinearRegression", Pipeline([("preprocess", pre), ("model", LinearRegression())])),
            ("DecisionTreeRegressor", Pipeline([("preprocess", pre), ("model", DecisionTreeRegressor(random_state=42))])),
            ("RandomForestRegressor", Pipeline([("preprocess", pre), ("model", RandomForestRegressor(n_estimators=250, random_state=42))])),
        ]
    else:
        models = [
            ("DummyClassifier", Pipeline([("preprocess", pre), ("model", DummyClassifier(strategy="most_frequent"))])),
            ("LogisticRegression", Pipeline([("preprocess", pre), ("model", LogisticRegression(max_iter=300))])),
            ("DecisionTreeClassifier", Pipeline([("preprocess", pre), ("model", DecisionTreeClassifier(random_state=42))])),
            ("RandomForestClassifier", Pipeline([("preprocess", pre), ("model", RandomForestClassifier(n_estimators=250, random_state=42))])),
        ]

    results: dict[str, dict[str, float]] = {}

    print("\n=== Model comparison ({}) ===".format(task))

    if task == "regression":
        print("{:<24} {:>8} {:>8} {:>8}".format("Model", "MAE", "RMSE", "R^2"))
        for name, pipe in models:
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            mse = mean_squared_error(y_test, y_pred)
            mae = mean_absolute_error(y_test, y_pred)
            rmse = float(np.sqrt(mse))
            r2 = r2_score(y_test, y_pred)
            results[name] = {"mae": float(mae), "rmse": rmse, "r2": float(r2)}
            print("{:<24} {:>8.3f} {:>8.3f} {:>8.3f}".format(name, mae, rmse, r2))
    else:
        print("{:<24} {:>9} {:>9}".format("Model", "Accuracy", "F1(pass)"))
        for name, pipe in models:
            pipe.fit(X_train, y_train)
            y_pred = pipe.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            f1 = f1_score(y_test, y_pred, pos_label=1, zero_division=0)
            results[name] = {"accuracy": float(acc), "f1_pass": float(f1)}
            print("{:<24} {:>9.3f} {:>9.3f}".format(name, acc, f1))

    return results


def tune_random_forest(df: pd.DataFrame, task: TaskType) -> dict[str, Any]:
    """
    Simple GridSearchCV over a few RandomForest hyperparameters.
    """
    X, y = _split_xy(df, task)

    categorical = [
        "school",
        "sex",
        "address",
        "famsize",
        "Pstatus",
        "Mjob",
        "Fjob",
        "reason",
        "guardian",
        "schoolsup",
        "famsup",
        "paid",
        "activities",
        "nursery",
        "higher",
        "internet",
        "romantic",
    ]
    numeric = [
        "age",
        "Medu",
        "Fedu",
        "traveltime",
        "studytime",
        "failures",
        "famrel",
        "freetime",
        "goout",
        "Dalc",
        "Walc",
        "health",
        "absences",
        "G1",
        "G2",
    ]

    base_pipeline = build_pipeline(task, categorical=categorical, numeric=numeric)

    if task == "regression":
        scoring = "neg_mean_absolute_error"
    else:
        scoring = "accuracy"

    param_grid = {
        "model__n_estimators": [100, 250],
        "model__max_depth": [None, 5, 10],
    }

    search = GridSearchCV(base_pipeline, param_grid=param_grid, cv=3, scoring=scoring, n_jobs=-1)
    search.fit(X, y)

    print("\n=== Random Forest hyperparameter tuning ({}) ===".format(task))
    print("Best params:", search.best_params_)
    print("Best CV score ({}) = {:.3f}".format(scoring, search.best_score_))

    return {"best_params": search.best_params_, "best_score": float(search.best_score_), "scoring": scoring}


def feature_selection_experiment(df: pd.DataFrame, task: TaskType) -> dict[str, Any]:
    """
    Compare RandomForest with and without SelectKBest feature selection.
    """
    X, y = _split_xy(df, task)

    categorical = [
        "school",
        "sex",
        "address",
        "famsize",
        "Pstatus",
        "Mjob",
        "Fjob",
        "reason",
        "guardian",
        "schoolsup",
        "famsup",
        "paid",
        "activities",
        "nursery",
        "higher",
        "internet",
        "romantic",
    ]
    numeric = [
        "age",
        "Medu",
        "Fedu",
        "traveltime",
        "studytime",
        "failures",
        "famrel",
        "freetime",
        "goout",
        "Dalc",
        "Walc",
        "health",
        "absences",
        "G1",
        "G2",
    ]

    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    num_pipe = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])

    pre = ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, categorical),
            ("num", num_pipe, numeric),
        ]
    )

    if task == "regression":
        model = RandomForestRegressor(n_estimators=250, random_state=42)
        score_fn = f_regression
    else:
        model = RandomForestClassifier(n_estimators=250, random_state=42)
        score_fn = f_classif

    baseline = Pipeline([("preprocess", pre), ("model", model)])
    with_select = Pipeline(
        [
            ("preprocess", pre),
            ("select", SelectKBest(score_func=score_fn, k=20)),
            ("model", model),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y if task == "classification" else None
    )

    baseline.fit(X_train, y_train)
    y_pred_base = baseline.predict(X_test)

    with_select.fit(X_train, y_train)
    y_pred_sel = with_select.predict(X_test)

    print("\n=== Feature selection experiment ({}) ===".format(task))

    results: dict[str, Any] = {}
    if task == "regression":
        mae_base = mean_absolute_error(y_test, y_pred_base)
        mae_sel = mean_absolute_error(y_test, y_pred_sel)
        print("Baseline RF MAE:        {:.3f}".format(mae_base))
        print("RF + SelectKBest MAE:   {:.3f}".format(mae_sel))
        results["baseline_mae"] = float(mae_base)
        results["selected_mae"] = float(mae_sel)
    else:
        acc_base = accuracy_score(y_test, y_pred_base)
        acc_sel = accuracy_score(y_test, y_pred_sel)
        print("Baseline RF accuracy:   {:.3f}".format(acc_base))
        print("RF + SelectKBest acc.:  {:.3f}".format(acc_sel))
        results["baseline_accuracy"] = float(acc_base)
        results["selected_accuracy"] = float(acc_sel)

    return results


def error_analysis(df: pd.DataFrame, trained: TrainedModel) -> None:
    """
    Simple text-based error analysis on the test split.
    """
    X, y = _split_xy(df, trained.task)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y if trained.task == "classification" else None
    )

    trained.pipeline.fit(X_train, y_train)
    y_pred = trained.pipeline.predict(X_test)

    test_df = X_test.copy()
    test_df["true"] = y_test
    test_df["pred"] = y_pred

    print("\n=== Error analysis ({}) ===".format(trained.task))
    if trained.task == "regression":
        test_df["error"] = test_df["true"] - test_df["pred"]
        test_df["abs_error"] = test_df["error"].abs()
        worst = test_df.sort_values("abs_error", ascending=False).head(5)
        print("Top 5 largest absolute errors:")
        cols = ["G1", "G2", "true", "pred", "error", "abs_error", "studytime", "failures", "absences"]
        print(worst[cols])
    else:
        mistakes = test_df[test_df["true"] != test_df["pred"]]
        print(f"Total test samples: {len(test_df)}, mistakes: {len(mistakes)}")
        if not mistakes.empty:
            print("\nMistakes by sex:")
            print(mistakes["sex"].value_counts())
            print("\nMistakes by studytime:")
            print(mistakes["studytime"].value_counts())
            print("\nSample of misclassified rows (first 5):")
            cols = ["sex", "studytime", "failures", "absences", "G1", "G2", "true", "pred"]
            print(mistakes[cols].head())


def save_trained_model(trained: TrainedModel, path: Path) -> None:
    payload = {
        "task": trained.task,
        "feature_columns": trained.feature_columns,
        "target_column": trained.target_column,
        "pipeline": trained.pipeline,
    }
    joblib.dump(payload, path)


def load_trained_model(path: Path) -> TrainedModel:
    payload = joblib.load(path)
    return TrainedModel(
        task=payload["task"],
        pipeline=payload["pipeline"],
        feature_columns=list(payload["feature_columns"]),
        target_column=str(payload["target_column"]),
    )


def save_metrics(metrics: dict[str, Any], path: Path) -> None:
    import json

    path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
