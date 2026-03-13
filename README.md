# Student Performance Prediction (Console Project)

This is a **Python 3** console application that uses the *Student Performance* dataset schema (Kaggle) to:

- Load a CSV dataset (`student_data.csv`)
- Run quick EDA in the console
- Train a model:
  - **Regression**: predict `math score`
  - **Classification**: predict pass/fail (math score \(\ge 70\))
- Evaluate and save metrics (`reports/metrics.json`)
- Save the trained model (`artifacts/model.joblib`)

If `student_data.csv` is **missing, empty, or has an unexpected schema**, the app will **auto-generate a realistic sample dataset** so you can still demonstrate the required functionality.

## Setup

Create/activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Run

```bash
python main.py
```

## Dataset

Expected columns (Kaggle schema):

- `gender`
- `race/ethnicity`
- `parental level of education`
- `lunch`
- `test preparation course`
- `math score`
- `reading score`
- `writing score`

Kaggle link (for the original dataset): `https://www.kaggle.com/datasets/dskagglemt/student-performance-data-set`

