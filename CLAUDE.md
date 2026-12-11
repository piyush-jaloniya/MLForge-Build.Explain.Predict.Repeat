# MLForge development notes

## Current architecture

The React frontend calls FastAPI through Vite in local development. The API authenticates production workspaces by token and isolates records by identity. Development uses signed browser workspace cookies. SQLite is the default metadata database. Uploaded data is stored as Parquet, and the backend uses temporary in-process caches for previews and fitted estimators.

The supported serving topology is one API process and a bounded worker pool. A restart restores completed datasets, runs, and tuning results. Work interrupted by restart can be resubmitted. Cancellation discards cancelled work and checks for it between folds or trials.

## Experiment integrity

Preprocessing previews replay the recipe. Training and tuning construct a fitted feature pipeline inside each fold. The training job saves the final pipeline, class mapping, raw input schema, recipe, dataset version, and split configuration. Private holdout data is stored separately from downloadable model artifacts. Explanations use the saved holdout and a representative training background. A comparison requires a common evaluation cohort.

The Optuna search results can start a training job on the same dataset and recipe. Model recommendations are derived from persisted training-side CV results. Reports format recorded cross-validation and held-out results separately. Optional Gemini calls prioritize predefined next checks without supplying report figures or conclusions. The OpenAPI schema at `/openapi.json` provides the current route inventory.

## Checks and operations

See [README](README.md) for setup, tests, and configuration. Tests run locally and through the repository quality workflow. Keep `DATABASE_URL` and `EXPERIMENTS_DIR` backed up together. A shared deployment needs HTTPS, workspace tokens, and controlled access to the filesystem and database. The default Compose file is for local development.

## Roadmap

The archived project reports describe an earlier Streamlit design. The current model catalog covers supervised tabular classification and regression. Streaming/time-series forecasting, deep learning, collaborative projects, distributed job execution, managed serving, monitoring, and PDF/Excel experiment reporting remain prospective features.
