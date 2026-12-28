import numpy as np
import pandas as pd

df = pd.read_csv("Telco-Customer-Churn.csv")
print("Shape:", df.shape)
print(df.dtypes)
print("Missing before cleaning:\n", df.isna().sum())
print("Duplicate rows:", df.duplicated().sum())
print("Duplicate customer IDs:", df["customerID"].duplicated().sum())
df["TotalCharges"] = pd.to_numeric(
    df["TotalCharges"].str.strip().replace("", np.nan), errors="raise"
)
print("Missing TotalCharges:", df["TotalCharges"].isna().sum())  # 11

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, confusion_matrix, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
CATEGORICAL = ["Contract"]

# Select four fields available at prediction time. Omit customerID and Churn.
X = df[NUMERIC + CATEGORICAL]
y = df["Churn"].map({"No": 0, "Yes": 1})
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

numeric = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler()),
])
preprocess = ColumnTransformer([
    ("numeric", numeric, NUMERIC),
    ("categorical", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
])
model = Pipeline([
    ("preprocess", preprocess),
    ("classifier", LogisticRegression(max_iter=1000)),
])
model.fit(X_train, y_train)
predicted = model.predict(X_test)
print(f"Train/test rows: {len(X_train)}/{len(X_test)}")
print(f"Majority baseline accuracy: {accuracy_score(y_test, np.zeros_like(y_test)):.4f}")
print(f"Accuracy:  {accuracy_score(y_test, predicted):.4f}")
print(f"Precision: {precision_score(y_test, predicted):.4f}")
print(f"Recall:    {recall_score(y_test, predicted):.4f}")
print(f"F1:        {f1_score(y_test, predicted):.4f}")
print("Confusion matrix (actual rows, predicted columns; order No, Yes):")
print(confusion_matrix(y_test, predicted, labels=[0, 1]))

import joblib

joblib.dump(model, "telco-churn.joblib")
print("Saved model: telco-churn.joblib")

reloaded = joblib.load("telco-churn.joblib")

payload = {
    "tenure": 2,
    "MonthlyCharges": 70.5,
    "TotalCharges": 141.0,
    "Contract": "Month-to-month",
}
row = pd.DataFrame([payload])
yes_column = list(reloaded.classes_).index(1)
prediction = reloaded.predict(row)[0]
probability = reloaded.predict_proba(row)[0, yes_column]
print("Prediction:", "Yes" if prediction == 1 else "No")
print("Churn probability:", probability)

# Verify that saving and reloading did not change predictions.
np.testing.assert_array_equal(reloaded.predict(X_test), predicted)
np.testing.assert_allclose(
    reloaded.predict_proba(X_test), model.predict_proba(X_test)
)

import mlflow

mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("Telco Customer Churn")

with mlflow.start_run():
    mlflow.log_param("model", "logistic_regression")
    mlflow.log_param("split_seed", 42)
    mlflow.log_metrics({
        "accuracy": accuracy_score(y_test, predicted),
        "precision": precision_score(y_test, predicted),
        "recall": recall_score(y_test, predicted),
        "f1": f1_score(y_test, predicted),
    })
    mlflow.log_artifact("telco-churn.joblib")
    """Day 3 API. Run train.py before starting Uvicorn."""
from contextlib import asynccontextmanager
import logging
import os
from pathlib import Path
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field

log = logging.getLogger(__name__)
MODEL_PATH = Path(__file__).with_name("telco-churn.joblib")
Contract = Literal["Month-to-month", "One year", "Two year"]


class Features(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)
    tenure: int = Field(ge=0)
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float | None = Field(ge=0)
    Contract: Contract


class Batch(BaseModel):
    model_config = ConfigDict(extra="forbid")
    items: list[Features] = Field(min_length=1, max_length=100)


class Prediction(BaseModel):
    prediction: Literal["No", "Yes"]
    churn_probability: float = Field(ge=0, le=1)


class BatchPrediction(BaseModel):
    predictions: list[Prediction]


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.model = joblib.load(MODEL_PATH)
    yield


app = FastAPI(lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[os.getenv("FRONTEND_ORIGIN", "http://localhost:8080")],
    allow_methods=["POST"],
    allow_headers=["Content-Type"],
)


def infer(items: list[Features]) -> list[Prediction]:
    try:
        frame = pd.DataFrame([item.model_dump() for item in items])
        frame["TotalCharges"] = frame["TotalCharges"].astype(float)
        model = app.state.model
        yes_column = list(model.classes_).index(1)
        probabilities = model.predict_proba(frame)[:, yes_column]
        return [
            Prediction(prediction="Yes" if score > 0.5 else "No",
                       churn_probability=float(score))
            for score in probabilities
        ]
    except Exception:
        log.exception("Churn inference failed")
        raise HTTPException(500, "Prediction unavailable")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict(features: Features) -> Prediction:
    return infer([features])[0]


@app.post("/batch_predict")
def batch_predict(batch: Batch) -> BatchPrediction:
    return BatchPrediction(predictions=infer(batch.items))