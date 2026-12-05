"""
Model training with experiment tracking for the Wellness Tourism Package.

1. Load Xtrain / Xtest / ytrain / ytest produced by prep.py
   (in GitHub Actions they arrive as the `data-splits` workflow artifact).
2. Build a preprocessing + XGBoost pipeline.
3. Tune it with GridSearchCV (stratified 5-fold CV, optimising F1 for the buyer class).
4. Log every tuned parameter combination, the best parameters and the evaluation
   metrics to MLflow.
5. Save the best model (and its metrics) to tourism_project/deployment/ so the
   workflow can commit it to the repository for the Streamlit app.
"""
import itertools
import json
import os
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# Keep the logs readable: do not print a "View run" URL for every nested MLflow run
os.environ.setdefault("MLFLOW_SUPPRESS_PRINTING_URL_TO_STDOUT", "true")

import joblib
import mlflow
import pandas as pd
import xgboost as xgb
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score, classification_report, confusion_matrix,
    f1_score, precision_score, recall_score, roc_auc_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

MODEL_DIR = Path("tourism_project/deployment")
MODEL_PATH = MODEL_DIR / "best_tourism_model_v1.joblib"
METRICS_PATH = MODEL_DIR / "model_metrics.json"
EXPERIMENT_NAME = "tourism-wellness-package"
CLASSIFICATION_THRESHOLD = 0.5
RANDOM_STATE = 42

NUMERIC_FEATURES = [
    "Age", "CityTier", "DurationOfPitch", "NumberOfPersonVisiting",
    "NumberOfFollowups", "PreferredPropertyStar", "NumberOfTrips", "Passport",
    "PitchSatisfactionScore", "OwnCar", "NumberOfChildrenVisiting", "MonthlyIncome",
]
CATEGORICAL_FEATURES = [
    "TypeofContact", "Occupation", "Gender", "ProductPitched",
    "MaritalStatus", "Designation",
]

# Hyperparameter grid (2 x 3 x 2 x 2 x 2 = 48 combinations x 5 folds)
PARAM_GRID = {
    "xgbclassifier__n_estimators": [100, 200],
    "xgbclassifier__max_depth": [3, 5, 7],
    "xgbclassifier__learning_rate": [0.05, 0.1],
    "xgbclassifier__colsample_bytree": [0.6, 0.8],
    "xgbclassifier__reg_lambda": [1, 5],
}


def configure_mlflow() -> str:
    """Use the MLflow tracking server (started by the workflow / notebook on port 5000).
    Fall back to a local file store if no server is reachable, so the script still runs."""
    uri = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
    if uri.startswith("http"):
        try:
            urllib.request.urlopen(uri.rstrip("/") + "/health", timeout=5)
        except Exception:
            print(f"MLflow server not reachable at {uri}; logging to a local ./mlruns store instead.")
            uri = Path("mlruns").resolve().as_uri()
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(EXPERIMENT_NAME)
    return uri


def evaluate(model, X, y, prefix: str) -> dict:
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= CLASSIFICATION_THRESHOLD).astype(int)
    return {
        f"{prefix}_accuracy": accuracy_score(y, pred),
        f"{prefix}_precision": precision_score(y, pred),
        f"{prefix}_recall": recall_score(y, pred),
        f"{prefix}_f1": f1_score(y, pred),
        f"{prefix}_roc_auc": roc_auc_score(y, proba),
    }


def main() -> None:
    # ---- Load the splits -------------------------------------------------
    Xtrain = pd.read_csv("Xtrain.csv")
    Xtest = pd.read_csv("Xtest.csv")
    ytrain = pd.read_csv("ytrain.csv").squeeze("columns")
    ytest = pd.read_csv("ytest.csv").squeeze("columns")
    print(f"Train: {Xtrain.shape}, Test: {Xtest.shape}")

    # ---- Model definition ------------------------------------------------
    preprocessor = make_column_transformer(
        (make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC_FEATURES),
        (make_pipeline(SimpleImputer(strategy="most_frequent"),
                       OneHotEncoder(handle_unknown="ignore")), CATEGORICAL_FEATURES),
    )

    # Only ~19% of customers buy, so up-weight the positive class
    scale_pos_weight = float((ytrain == 0).sum() / (ytrain == 1).sum())
    xgb_model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        subsample=0.8,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    pipeline = make_pipeline(preprocessor, xgb_model)

    grid = GridSearchCV(
        pipeline,
        PARAM_GRID,
        scoring={"f1": "f1", "recall": "recall", "precision": "precision", "roc_auc": "roc_auc"},
        refit="f1",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
        return_train_score=True,
    )

    tracking_uri = configure_mlflow()
    print(f"MLflow tracking URI: {tracking_uri}")

    with mlflow.start_run(run_name="xgb-gridsearch") as parent_run:
        n_combos = len(list(itertools.product(*PARAM_GRID.values())))
        print(f"Tuning XGBoost over {n_combos} parameter combinations (5-fold CV)...")
        grid.fit(Xtrain, ytrain)

        # ---- Log every tuned parameter combination as a nested run -------
        results = grid.cv_results_
        for i, params in enumerate(results["params"]):
            with mlflow.start_run(run_name=f"candidate-{i:02d}", nested=True):
                mlflow.log_params({k.replace("xgbclassifier__", ""): v for k, v in params.items()})
                mlflow.log_metrics({
                    "cv_f1": results["mean_test_f1"][i],
                    "cv_f1_std": results["std_test_f1"][i],
                    "cv_train_f1": results["mean_train_f1"][i],
                    "cv_recall": results["mean_test_recall"][i],
                    "cv_precision": results["mean_test_precision"][i],
                    "cv_roc_auc": results["mean_test_roc_auc"][i],
                })

        # ---- Best model --------------------------------------------------
        best_model = grid.best_estimator_
        best_params = {k.replace("xgbclassifier__", ""): v for k, v in grid.best_params_.items()}
        mlflow.log_params(best_params)
        mlflow.log_params({
            "model": "XGBClassifier",
            "scale_pos_weight": round(scale_pos_weight, 4),
            "subsample": 0.8,
            "classification_threshold": CLASSIFICATION_THRESHOLD,
            "cv_folds": 5,
            "n_train": len(Xtrain),
            "n_test": len(Xtest),
        })

        # ---- Evaluation ----------------------------------------------------
        metrics = {"cv_best_f1": grid.best_score_}
        metrics.update(evaluate(best_model, Xtrain, ytrain, "train"))
        metrics.update(evaluate(best_model, Xtest, ytest, "test"))
        mlflow.log_metrics(metrics)

        test_pred = (best_model.predict_proba(Xtest)[:, 1] >= CLASSIFICATION_THRESHOLD).astype(int)
        train_pred = (best_model.predict_proba(Xtrain)[:, 1] >= CLASSIFICATION_THRESHOLD).astype(int)

        print("\nBest parameters:", best_params)
        print(f"Best CV F1: {grid.best_score_:.4f}")
        print("\nTraining set classification report:")
        print(classification_report(ytrain, train_pred, digits=3))
        print("Test set classification report:")
        print(classification_report(ytest, test_pred, digits=3))
        print("Test confusion matrix [[TN FP] [FN TP]]:")
        print(confusion_matrix(ytest, test_pred))

        # ---- Save the best model for deployment -----------------------------
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_model, MODEL_PATH)

        summary = {
            "model": "XGBClassifier (scikit-learn pipeline)",
            "best_params": best_params,
            "classification_threshold": CLASSIFICATION_THRESHOLD,
            "metrics": {k: round(float(v), 4) for k, v in metrics.items()},
            "mlflow_run_id": parent_run.info.run_id,
            "trained_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"),
            "git_commit": os.getenv("GITHUB_SHA", "local"),
        }
        METRICS_PATH.write_text(json.dumps(summary, indent=2))

        mlflow.log_artifact(str(MODEL_PATH), artifact_path="model")
        mlflow.log_artifact(str(METRICS_PATH), artifact_path="model")

        print("\nTest metrics:")
        for k, v in metrics.items():
            if k.startswith("test_"):
                print(f"  {k:15s}: {v:.4f}")
        print(f"\nBest model saved to {MODEL_PATH}")
        print(f"Metrics saved to {METRICS_PATH}")


if __name__ == "__main__":
    main()
