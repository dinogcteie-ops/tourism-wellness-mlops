# Wellness Tourism Package - MLOps Pipeline

"Visit with Us" is launching a **Wellness Tourism Package**. This repository holds an automated MLOps
pipeline that predicts whether a customer will buy the package **before** the sales team contacts them,
so marketing effort goes to the customers most likely to convert.

**Live app:** [https://visitwithus-wellness-predictor.streamlit.app](https://visitwithus-wellness-predictor.streamlit.app)

## Repository structure

```
.github/workflows/pipeline.yml          GitHub Actions workflow (CI/CD)
tourism_project/
├── data/tourism.csv                    Versioned raw dataset
├── model_building/
│   ├── data_register.py                Validates schema, prints dataset summary
│   ├── prep.py                         Cleans data, makes stratified train/test splits
│   └── train.py                        Tunes XGBoost, logs to MLflow, saves best model
├── deployment/
│   ├── app.py                          Streamlit front end
│   ├── requirements.txt                App dependencies (Streamlit Cloud)
│   ├── best_tourism_model_v1.joblib    Trained model, committed by the pipeline
│   └── model_metrics.json              Best parameters and metrics of that model
└── requirements.txt                    Pipeline dependencies
```

## Pipeline

Every push to `main` (or a manual *Run workflow*) runs three jobs:

1. **register-dataset** - checks the expected columns, prints a summary and uploads the dataset as an artifact.
2. **data-prep** - removes ID columns, fixes inconsistent labels, drops duplicates, splits 80/20 (stratified) and
   uploads the splits as the `data-splits` artifact.
3. **model-training** - downloads the splits, starts an MLflow server, tunes the model with GridSearchCV
   (every parameter combination is logged), evaluates it, uploads the MLflow tracking data as an artifact and
   **commits the best model back to `main`**.

Streamlit Community Cloud redeploys the app from `tourism_project/deployment/app.py` whenever the model changes.

## Run locally

```bash
pip install -r tourism_project/requirements.txt
python tourism_project/model_building/data_register.py
python tourism_project/model_building/prep.py
python tourism_project/model_building/train.py

pip install -r tourism_project/deployment/requirements.txt
streamlit run tourism_project/deployment/app.py
```
