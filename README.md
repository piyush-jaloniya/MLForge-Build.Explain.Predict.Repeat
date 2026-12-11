# ⚡ MLForge

Build. Explain. Predict. Repeat.

A browser-based machine learning workbench for preparing tabular data, training and explaining models, and scoring new inputs.

[View the project showcase](https://piyush-jaloniya.github.io/MLForge-Build.Explain.Predict.Repeat/)

## Iris classification example

The [bundled Iris dataset](data/samples/iris.csv) contains 150 flowers across three species. This example predicts the species from four sepal and petal measurements.

| Setting | Value |
| --- | --- |
| Model | Random forest with 100 trees |
| Train/test split | 120 training samples and 30 held-out samples, stratified by species |
| Random seed | 42 for the split and model |
| Test accuracy | **90%** (27 of 30 predictions correct) |

![Global SHAP importance for Iris classification, with petal width and petal length ranking above the sepal measurements](docs/images/iris-shap-importance.png)

The chart uses MLForge’s SHAP calculation on the held-out samples. Petal width and petal length had the largest mean absolute SHAP values, averaged across the test set and all three species.

<details>
<summary>Reproduce the accuracy and SHAP values</summary>

Run this from the repository root with the dependencies in `requirements.txt` installed.

```python
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from ml_engine.evaluation.explainability import compute_shap
from ml_engine.evaluation.metrics import compute_metrics

data = pd.read_csv("data/samples/iris.csv")
X = data.drop(columns="target_name")
encoder = LabelEncoder()
y = encoder.fit_transform(data["target_name"])
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
model = RandomForestClassifier(n_estimators=100, random_state=42).fit(X_train, y_train)
metrics = compute_metrics(model, X_test, y_test, "classification", label_encoder=encoder)
importance = compute_shap(model, X_test, "random_forest", "classification")
print(metrics["accuracy"], importance["global_importance"])
```

</details>

---

## What the workbench does

- Load CSV, XLSX, JSON, or Parquet, inspect quality and charts, and configure a preprocessing recipe.
- Train supervised classifiers or regressors, tune their parameters with Optuna, and compare runs from a common held-out split.
- Inspect model metrics, held-out permutation importance, and class-specific SHAP charts.
- Score raw inputs individually or in batches, download the fitted preprocessing and model as one pickle, and export a summary CSV or a full evaluation ZIP for Power BI.
- Generate Markdown reports from saved run metrics. Gemini can prioritize the suggested checks and powers optional chat and insight summaries. Feature suggestions, chart and preprocessing narration, and individual prediction narration are also available through the API.

### Evaluate a run in Power BI

In **Metrics**, select a completed run and choose **Power BI evaluation ZIP**. Extract the ZIP and follow `POWER_BI_GUIDE.txt`. The guide covers import settings, column types, model relationships, and steps for classification and regression visuals.

| Table | Contents |
| --- | --- |
| `runs.csv` | One run with its target, evaluation split ID, row counts, and held-out metrics. |
| `cv_folds.csv` | One score per training cross-validation fold. |
| `predictions.csv` | One row per held-out prediction with actual and predicted labels or numeric values. |
| `class_probabilities.csv` | One row per held-out sample and class, when the classifier provides probabilities. |

Compare held-out scores for runs with the same `evaluation_id`. The export uses the saved model and holdout, so compatible existing runs can be exported without retraining. The **Power BI metrics CSV** control remains available for one-row summaries.

## Quick start

Use Python 3.11 or 3.12 and Node.js 20.19+ within the 20.x branch, or Node.js 22.12 or newer. Run these commands from the repository root.

```bash
python -m venv .venv
```

Activate the virtual environment. On PowerShell use `.\.venv\Scripts\Activate.ps1`. On bash use `source .venv/bin/activate`.

```bash
python -m pip install -r requirements.txt
uvicorn backend.main:app --port 8000
```

In a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

The UI is at `http://localhost:5173`. The FastAPI OpenAPI explorer is at `http://localhost:8000/docs`. For the development containers, run `docker compose up --build`. Compose binds the UI, API, and MLflow to the loopback interface on ports 5173, 8000, and 5000.

## Experiment workflow

1. Upload the data and choose an original target column and raw input columns. Configure transformations in the Preprocess screen. The working preview illustrates the recipe.
2. Choose a random, chronological, or group-based split on the Train screen. The API excludes unlabeled rows and separates raw training and holdout rows before learning any feature transformations. Training-only row filters run in each fit, and CV and Optuna use the training partition.
3. Compare experiments with the same target, data version, and held-out rows. Consult the leaderboard and explanations before selecting a model. The holdout is most informative when it is evaluated after model selection.
4. Enter raw inputs for a prediction or upload a CSV with the original feature headers. A missing required column is an error. Empty values use the fitted estimator and any configured imputation.
5. Download the model from Metrics. Version 2 artifacts include the fitted pipeline, raw input schema, and label mapping. Older estimator-only artifacts need retraining for raw-input use. Unpickle only trusted artifacts.

## Configuration and shared use

Copy `.env.example` to `.env` for overrides. Gemini is optional. Prediction explanations send raw input values to Gemini only when the API caller explicitly requests it. AI features can send summaries, chat text, feature names, and model output to the configured provider.

The development application assigns each browser a private workspace. Keep that browser cookie to reopen its data. Configure named tokens for access from multiple browsers. Use HTTPS, `ENV=production`, a strong `SECRET_KEY`, and a JSON map of named `ACCESS_TOKENS` for a shared deployment. The browser accepts a token and uses an HTTP-only cookie afterward. API clients can use `Authorization: Bearer <token>`.

The workspace stores datasets and artifacts under `EXPERIMENTS_DIR` and records metadata in `DATABASE_URL`. Preserve both together. MLflow records training runs separately and can be configured with `MLFLOW_TRACKING_URI`. Its failures are visible in run status.

Run a single API process with its bounded local worker pool. Completed runs and tuning results recover after restart. Jobs that were in progress are marked interrupted, and cancellation takes effect between training folds or tuning trials. An estimator already fitting can finish that fit before releasing its worker. A distributed queue and managed serving or monitoring are outside the current deployment.

## Checks

```bash
python -m unittest discover -s tests -v
cd frontend
npm ci
npm test
npm run build
```

`npm test` checks TypeScript types. The backend suite covers saved pipelines, tuning, held-out explanations, split boundaries, account isolation, and resource controls.

## Code and project history

- `backend/` contains the API, authorization, job dispatch, and workspace metadata.
- `ml_engine/` contains the preprocessing recipe, model factory, training and tuning, evaluation, and charts.
- `ai_services/` contains the advisor and Gemini integrations.
- `frontend/` contains the React and TypeScript application.
- The bundled [PDF](MLForge-Project_Report.pdf) and [Word](MLForge-Project_Report.docx) reports describe an earlier design. See [current implementation notes](CLAUDE.md) for the active architecture and roadmap.
