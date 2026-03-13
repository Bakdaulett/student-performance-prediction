from __future__ import annotations

from typing import Any

import pandas as pd

from model import TrainedModel


def _prompt_choice(prompt: str, options: list[str]) -> str:
    options_l = [o.lower() for o in options]
    while True:
        raw = input(f"{prompt} {options}: ").strip().lower()
        if raw in options_l:
            return options[options_l.index(raw)]
        print("Invalid choice.")


def _prompt_float(prompt: str, lo: float, hi: float) -> float:
    while True:
        raw = input(f"{prompt} ({lo}-{hi}): ").strip()
        try:
            val = float(raw)
        except ValueError:
            print("Please enter a number.")
            continue
        if not (lo <= val <= hi):
            print("Out of range.")
            continue
        return val


def _prompt_int(prompt: str, lo: int, hi: int) -> int:
    while True:
        raw = input(f"{prompt} ({lo}-{hi}): ").strip()
        try:
            val = int(raw)
        except ValueError:
            print("Please enter an integer.")
            continue
        if not (lo <= val <= hi):
            print("Out of range.")
            continue
        return val


def interactive_predict(trained: TrainedModel) -> None:
    """
    Predict for a new student using a subset of features
    compatible with the Kaggle student-mat dataset.
    """
    sex = _prompt_choice("Sex", ["F", "M"])
    address = _prompt_choice("Address type", ["U", "R"])
    famsize = _prompt_choice("Family size", ["LE3", "GT3"])
    studytime = _prompt_int("Weekly study time (1-4)", 1, 4)
    failures = _prompt_int("Number of past class failures", 0, 3)
    schoolsup = _prompt_choice("School support", ["yes", "no"])
    higher = _prompt_choice("Wants higher education", ["yes", "no"])
    internet = _prompt_choice("Internet access at home", ["yes", "no"])
    romantic = _prompt_choice("In a romantic relationship", ["yes", "no"])
    age = _prompt_int("Age", 15, 25)
    absences = _prompt_int("Number of absences", 0, 50)
    g1 = _prompt_int("G1 (first period grade, 0-20)", 0, 20)
    g2 = _prompt_int("G2 (second period grade, 0-20)", 0, 20)

    row = {
        "school": "GP",
        "sex": sex,
        "age": age,
        "address": address,
        "famsize": famsize,
        "Pstatus": "T",
        "Medu": 2,
        "Fedu": 2,
        "Mjob": "other",
        "Fjob": "other",
        "reason": "course",
        "guardian": "mother",
        "traveltime": 1,
        "studytime": studytime,
        "failures": failures,
        "schoolsup": schoolsup,
        "famsup": "yes",
        "paid": "no",
        "activities": "no",
        "nursery": "yes",
        "higher": higher,
        "internet": internet,
        "romantic": romantic,
        "famrel": 3,
        "freetime": 3,
        "goout": 3,
        "Dalc": 1,
        "Walc": 1,
        "health": 3,
        "absences": absences,
        "G1": g1,
        "G2": g2,
    }
    X = pd.DataFrame([row], columns=trained.feature_columns)
    pred: Any = trained.pipeline.predict(X)[0]

    if trained.task == "regression":
        print(f"\nPredicted final grade G3: {float(pred):.1f} (0-20 scale)")
    else:
        label = int(pred)
        print(f"\nPredicted final result (G3>=10 as pass): {'PASS' if label == 1 else 'FAIL'}")
