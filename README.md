# ⚡ MLForge

Build. Explain. Predict. Repeat.

A browser-based machine learning workbench for preparing tabular data, training and explaining models, and scoring new inputs.

[Project showcase](https://piyush-jaloniya.github.io/MLForge-Build.Explain.Predict.Repeat/) · [Screenshot gallery](https://piyush-jaloniya.github.io/MLForge-Build.Explain.Predict.Repeat/#screenshots) · [Run locally](#quick-start)

The GitHub Pages showcase walks through the Iris experiment in eight screenshots, from exploration and preprocessing to model comparison, SHAP, the AI Assistant, prediction, and Auto Report. Select a screenshot to open the viewer. Browse with the arrow buttons, arrow keys, or a swipe, and use full-size zoom to read details. Run the application locally to train on your own data.

## Screenshots

The Metrics dashboard shows the same Iris run documented below: **95% mean training cross-validation accuracy** and **90% held-out accuracy**.

![MLForge Metrics dashboard showing the two accuracy scores separately, with export controls](docs/images/screenshots/iris-metrics.jpg)

<details>
<summary>See the rest of the Iris workflow</summary>

**Visualize.** Explore petal length and width by species.

![Iris scatter plot colored by species](docs/images/screenshots/iris-explore.jpg)

**Preprocess.** Choose transformations and inspect the data preview.

![Preprocessing controls beside an Iris data preview](docs/images/screenshots/iris-preprocess.jpg)

**Compare.** Review three models evaluated on the same held-out rows.

![Model leaderboard comparing Gradient Boosting, Logistic Regression, and Random Forest](docs/images/screenshots/iris-compare.jpg)

**Explain.** See how the four measurements contributed to one held-out prediction.

![SHAP waterfall for an individual Iris prediction](docs/images/screenshots/iris-shap-waterfall.jpg)

**AI Assistant.** Interpret the training cross-validation and held-out scores for the selected run.

![AI Assistant with the Iris workspace and metrics interpretation](docs/images/screenshots/iris-ai-assistant.jpg)

**Predict.** Enter the four raw measurements and see the predicted species.

![Prediction form showing a setosa result](docs/images/screenshots/iris-prediction.jpg)

**Auto Report.** Review the saved run’s split, cross-validation scores, and held-out results.

![Auto Report for the Iris random forest run](docs/images/screenshots/iris-auto-report.jpg)

</details>

[Open the interactive screenshot gallery](https://piyush-jaloniya.github.io/MLForge-Build.Explain.Predict.Repeat/#screenshots)

## Iris classification example

The [bundled Iris dataset](data/samples/iris.csv) contains 150 flowers across three species. This example predicts the species from four sepal and petal measurements.

| Setting | Value |
| --- | --- |
| Model | Random forest with 100 trees |
| Train/test split | 120 training samples and 30 held-out samples, stratified by species |
| Random seed | 42 for the split and model |
| Mean training CV accuracy | **95%** across five folds of the training partition |
| Held-out accuracy | **90%** (27 of 30 predictions correct) |

![Global SHAP importance for Iris classification, with petal width and petal length ranking above the sepal measurements](docs/images/iris-shap-importance.png)

The chart uses MLForge’s SHAP calculation on the held-out samples. Petal width and petal length had the largest mean absolute SHAP values, averaged across the test set and all three species.

<details>
<summary>Reproduce the held-out accuracy and SHAP values</summary>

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
- Train supervised classifiers or regressors, tune supported models with Optuna, and compare runs from a common held-out split. The RL Advisor suggests algorithms using dataset characteristics and training-side CV results.
- Review training cross-validation and held-out scores separately. Explore classification and regression charts, held-out permutation importance, and class-specific SHAP explanations.
- Score raw inputs individually or in batches. In **Metrics**, download the fitted pipeline with **Export .pkl**, a summary with **Power BI metrics CSV**, or the per-row evaluation with **Power BI evaluation ZIP**.
- Generate Markdown reports with Auto Report. The AI Assistant’s **Metrics Interpretation** explains recorded scores and distinguishes training CV from held-out results. Gemini is optional for report check prioritization, chat, and other assisted insights.
- Hover over an option or focus it with the keyboard for a short explanation. On touch screens, enable **Help** and tap the option. All selectable algorithms have model-specific descriptions.

### Supported models

| Available for | Algorithms |
| --- | --- |
| Classification and regression | Random Forest, Gradient Boosting, XGBoost, LightGBM, Support Vector Machine, Decision Tree, K-Nearest Neighbours |
| Classification only | Logistic Regression, Gaussian Naive Bayes |
| Regression only | Ridge Regression |

For small datasets, KNN caps its default number of neighbors at the number of training rows in the smallest cross-validation fold. Explicit settings must fit that limit. In grouped XGBoost classification, each fold encodes the classes it sees and maps predictions back to the original labels for scoring. Each fold needs at least two training classes. The training API rejects unknown XGBoost parameter names before queuing a run.

### Evaluate a run in Power BI

In **Metrics**, select a completed run and choose **Power BI evaluation ZIP**. Extract the ZIP and follow `POWER_BI_GUIDE.txt`. The [included guide](ml_engine/evaluation/powerbi_import_guide.txt) covers import settings, column types, model relationships, and steps for classification and regression visuals. Join the run to folds and predictions on `run_id`, then join predictions to class probabilities on `prediction_key` when the probability table is present.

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
3. Compare experiments with the same target, data version, and held-out rows. Use the training CV scores to guide model selection and the held-out results to assess the final model. The leaderboard groups runs that share an evaluation cohort.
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

`npm test` checks TypeScript types. The backend suite covers training-only preprocessing, prediction after model reload, small KNN folds, grouped XGBoost labels, tuning, Power BI exports, held-out explanations, account isolation, and resource controls. [GitHub Actions](https://github.com/piyush-jaloniya/MLForge-Build.Explain.Predict.Repeat/actions) runs the backend checks, frontend type check, and frontend build.

## Code and project history

- `backend/` contains the API, authorization, job dispatch, and workspace metadata.
- `ml_engine/` contains the preprocessing recipe, model factory, training and tuning, evaluation, and charts.
- `ai_services/` contains the advisor and Gemini integrations.
- `frontend/` contains the React and TypeScript application.
- `docs/` contains the GitHub Pages showcase, screenshots, and gallery viewer.
- The bundled [PDF](MLForge-Project_Report.pdf) and [Word](MLForge-Project_Report.docx) reports describe an earlier design. See [current implementation notes](CLAUDE.md) for the active architecture and roadmap.
