"""Object-oriented data, model, NLP and reporting pipelines for the assessment."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
import joblib
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from enterprise_pipeline import DATA
from deep_models import train_torch_ticket_checkpoint, transformer_status

ROOT = Path(__file__).parent
OUT = ROOT / "outputs" / "model_artifacts"
OUT.mkdir(parents=True, exist_ok=True)

def numeric_pipeline():
    return Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])

def export_churn():
    frame = pd.read_csv(DATA / "customers.csv").sort_values("snapshot_date").reset_index(drop=True)
    frame["spend_per_order"] = frame.spend_90d / frame.orders_90d.clip(lower=1)
    frame["log_spend"] = np.log1p(frame.spend_90d)
    frame["support_recency_interaction"] = frame.support_tickets_90d * frame.days_since_last_order
    features = ["tenure_months", "days_since_last_order", "orders_90d", "spend_90d", "support_tickets_90d", "spend_per_order", "log_spend", "support_recency_interaction"]
    split = int(len(frame) * .8)
    prep = ColumnTransformer([("numeric", numeric_pipeline(), features)])
    pipeline = Pipeline([("prep", prep), ("model", LogisticRegression(max_iter=500, class_weight="balanced"))])
    pipeline.fit(frame.iloc[:split][features], frame.iloc[:split].churned_next_30d)
    joblib.dump({"pipeline": pipeline, "features": features, "trained_rows": split, "split": "chronological 80/20"}, OUT / "churn_logistic_regression.joblib")
    return {"file": "churn_logistic_regression.joblib", "training_rows": split, "held_out_rows": len(frame) - split, "fit_scope": "chronological training rows only"}

def export_revenue():
    frame = pd.read_csv(DATA / "sales.csv", parse_dates=["month"]).sort_values("month").reset_index(drop=True)
    frame["t"] = np.arange(len(frame)); frame["month_num"] = frame.month.dt.month
    frame["month_sin"] = np.sin(2 * np.pi * frame.month_num / 12); frame["month_cos"] = np.cos(2 * np.pi * frame.month_num / 12)
    frame["trend_season_interaction"] = frame.t * frame.month_sin; frame["quarter"] = frame.month.dt.quarter.astype(str)
    numeric = ["t", "month_sin", "month_cos", "trend_season_interaction"]
    features = numeric + ["quarter"]; split = max(4, int(len(frame) * .8))
    prep = ColumnTransformer([("numeric", numeric_pipeline(), numeric), ("quarter", Pipeline([("impute", SimpleImputer(strategy="most_frequent")), ("encode", OneHotEncoder(handle_unknown="ignore"))]), ["quarter"])])
    pipeline = Pipeline([("prep", prep), ("model", Ridge(alpha=2.0))])
    pipeline.fit(frame.iloc[:split][features], np.log1p(frame.iloc[:split].revenue_inr))
    joblib.dump({"pipeline": pipeline, "features": features, "target_transform": "log1p", "trained_rows": split, "split": "chronological 80/20"}, OUT / "revenue_ridge.joblib")
    return {"file": "revenue_ridge.joblib", "training_rows": split, "held_out_rows": len(frame) - split, "fit_scope": "chronological training rows only"}

if __name__ == "__main__":
    manifest = {"classical_models": [export_churn(), export_revenue()]}
    manifest["pytorch_ticket"] = train_torch_ticket_checkpoint(OUT / "ticket_torch_checkpoint.pt")
    manifest["distilbert"] = transformer_status()
    (OUT / "artifact_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(json.dumps(manifest, indent=2))
