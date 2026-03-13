from __future__ import annotations

import random
from pathlib import Path

import pandas as pd


# Expected columns for the Kaggle "student-mat.csv" dataset
EXPECTED_COLUMNS = [
    "school",
    "sex",
    "age",
    "address",
    "famsize",
    "Pstatus",
    "Medu",
    "Fedu",
    "Mjob",
    "Fjob",
    "reason",
    "guardian",
    "traveltime",
    "studytime",
    "failures",
    "schoolsup",
    "famsup",
    "paid",
    "activities",
    "nursery",
    "higher",
    "internet",
    "romantic",
    "famrel",
    "freetime",
    "goout",
    "Dalc",
    "Walc",
    "health",
    "absences",
    "G1",
    "G2",
    "G3",
]


def ensure_dataset(path: Path) -> Path:
    """
    Ensures there is a usable CSV at `path`.
    - If missing or empty -> create a realistic sample dataset
      that matches the Kaggle "student-mat" schema.
    Returns the final path to load.
    """
    try:
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            _write_sample_csv(path, n=250)
            return path
        if path.stat().st_size == 0:
            _write_sample_csv(path, n=250)
            return path
        return path
    except OSError as e:
        raise RuntimeError(f"Dataset path is not accessible: {path}") from e


def load_dataset(path: Path) -> pd.DataFrame:
    try:
        # sep=None with python engine lets pandas auto-detect delimiter
        df = pd.read_csv(path, sep=None, engine="python")
    except FileNotFoundError as e:
        raise RuntimeError(f"File not found: {path}") from e
    except Exception as e:
        raise RuntimeError(f"Could not read CSV: {e}") from e

    if df.empty:
        raise RuntimeError("Dataset loaded but contains 0 rows.")

    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise RuntimeError(f"Dataset missing required columns: {missing}")

    # normalize numeric grade columns
    for col in ["G1", "G2", "G3"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _write_sample_csv(path: Path, n: int) -> None:
    rng = random.Random(42)

    schools = ["GP", "MS"]
    sexes = ["F", "M"]
    addresses = ["U", "R"]
    famsizes = ["LE3", "GT3"]
    pstatus = ["T", "A"]

    def clamp_grade(x: float) -> int:
        return int(max(0, min(20, round(x))))

    rows: list[dict[str, object]] = []
    for _ in range(n):
        school = rng.choice(schools)
        sex = rng.choice(sexes)
        age = rng.randint(15, 22)
        address = rng.choice(addresses)
        famsize = rng.choice(famsizes)
        pstat = rng.choice(pstatus)
        medu = rng.randint(0, 4)
        fedu = rng.randint(0, 4)
        mjob = rng.choice(["teacher", "health", "services", "other"])
        fjob = rng.choice(["teacher", "health", "services", "other"])
        reason = rng.choice(["course", "home", "reputation", "other"])
        guardian = rng.choice(["mother", "father", "other"])
        traveltime = rng.randint(1, 4)
        studytime = rng.randint(1, 4)
        failures = rng.choice([0, 0, 0, 1, 2])
        yes_no = ["yes", "no"]
        schoolsup = rng.choice(yes_no)
        famsup = rng.choice(yes_no)
        paid = rng.choice(yes_no)
        activities = rng.choice(yes_no)
        nursery = rng.choice(yes_no)
        higher = rng.choice(yes_no)
        internet = rng.choice(yes_no)
        romantic = rng.choice(yes_no)
        famrel = rng.randint(1, 5)
        freetime = rng.randint(1, 5)
        goout = rng.randint(1, 5)
        dalc = rng.randint(1, 5)
        walc = rng.randint(1, 5)
        health = rng.randint(1, 5)
        absences = rng.randint(0, 30)

        base = 10 + (studytime - 2) + (1 - failures)
        g1 = clamp_grade(rng.gauss(base, 2.5))
        g2 = clamp_grade(rng.gauss(g1 + 0.3, 2.0))
        g3 = clamp_grade(rng.gauss(g2 + 0.3, 2.0))

        rows.append(
            {
                "school": school,
                "sex": sex,
                "age": age,
                "address": address,
                "famsize": famsize,
                "Pstatus": pstat,
                "Medu": medu,
                "Fedu": fedu,
                "Mjob": mjob,
                "Fjob": fjob,
                "reason": reason,
                "guardian": guardian,
                "traveltime": traveltime,
                "studytime": studytime,
                "failures": failures,
                "schoolsup": schoolsup,
                "famsup": famsup,
                "paid": paid,
                "activities": activities,
                "nursery": nursery,
                "higher": higher,
                "internet": internet,
                "romantic": romantic,
                "famrel": famrel,
                "freetime": freetime,
                "goout": goout,
                "Dalc": dalc,
                "Walc": walc,
                "health": health,
                "absences": absences,
                "G1": g1,
                "G2": g2,
                "G3": g3,
            }
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)
