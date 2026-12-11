"""
ml_engine/models/hyperopt.py
Optuna-based hyperparameter search for classical models.
"""
from __future__ import annotations
import logging
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


# ── Search spaces per model ───────────────────────────────────────────────────

def get_search_space(model_name: str, trial, task_type: str, max_neighbors: int = 30) -> Dict[str, Any]:
    """Return sampled hyperparameter dict for a given model + Optuna trial."""

    if model_name == "random_forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 500, step=50),
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "max_features": trial.suggest_categorical("max_features", ["sqrt", "log2", None]),
        }

    elif model_name == "gradient_boosting":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 8),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
        }

    elif model_name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        }

    elif model_name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 50, 400, step=50),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 20, 200),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 50),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        }

    elif model_name in ("logistic_regression", "ridge"):
        return {
            "C" if model_name == "logistic_regression" else "alpha":
                trial.suggest_float(
                    "C" if model_name == "logistic_regression" else "alpha",
                    1e-4, 100.0, log=True
                ),
        }

    elif model_name == "svm":
        return {
            "C": trial.suggest_float("C", 1e-3, 100.0, log=True),
            "kernel": trial.suggest_categorical("kernel", ["rbf", "linear", "poly"]),
            "gamma": trial.suggest_categorical("gamma", ["scale", "auto"]),
        }

    elif model_name == "decision_tree":
        return {
            "max_depth": trial.suggest_int("max_depth", 2, 20),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 10),
            "criterion": trial.suggest_categorical(
                "criterion",
                ["gini", "entropy"] if task_type == "classification" else ["squared_error", "friedman_mse"]
            ),
        }

    elif model_name == "knn":
        return {
            "n_neighbors": trial.suggest_int("n_neighbors", min(2, max_neighbors), max_neighbors),
            "weights": trial.suggest_categorical("weights", ["uniform", "distance"]),
            "metric": trial.suggest_categorical("metric", ["euclidean", "manhattan", "minkowski"]),
        }

    # Default: no hyperparams to tune
    return {}


# ── Optuna study runner ────────────────────────────────────────────────────────

def run_hyperopt(
    X, y, model_name, task_type, n_trials=30, cv_folds=5, random_state=42,
    timeout=120.0, progress_callback=None, recipe=(), cancelled=None,
):
    """Tune the complete feature pipeline on training folds only."""
    import optuna
    from sklearn.metrics import get_scorer
    from sklearn.model_selection import check_cv
    from ml_engine.models.experiment import build_pipeline, score_fold

    metric = "accuracy" if task_type == "classification" else "r2"
    scorer = get_scorer(metric)
    folds = list(check_cv(cv_folds, y, classifier=task_type == "classification").split(X, y))
    max_neighbors = min(30, min(len(fit_rows) for fit_rows, _ in folds))
    numeric_columns = list(X.select_dtypes(include=["number", "bool"]).columns)
    abort = cancelled or (lambda: False)

    def objective(trial):
        if abort():
            raise optuna.TrialPruned()
        params = get_search_space(model_name, trial, task_type, max_neighbors)
        if not params:
            raise ValueError(f"No search space is available for {model_name}.")
        pipeline = build_pipeline(model_name, task_type, params, recipe, numeric_columns, random_state)
        scores = [
            score_fold(pipeline, X, y, fit_rows, validation_rows, scorer)
            for fit_rows, validation_rows in folds
        ]
        if not np.isfinite(scores).all():
            raise ValueError("The trial produced an undefined score.")
        return float(np.mean(scores))

    history = []
    best = None

    def after_trial(study, trial):
        nonlocal best
        score = trial.value if trial.state == optuna.trial.TrialState.COMPLETE else None
        if score is not None:
            best = score if best is None else max(best, score)
        history.append({
            "trial": trial.number, "score": round(score, 6) if score is not None else None,
            "best_so_far": round(best, 6) if best is not None else None, "state": trial.state.name.lower(),
        })
        if progress_callback:
            progress_callback(len(history), n_trials, best)
        if abort():
            study.stop()

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=random_state))
    study.optimize(objective, n_trials=n_trials, timeout=timeout, catch=(ValueError, TypeError), callbacks=[after_trial])
    if abort():
        return None
    if best is None:
        raise ValueError("No tuning trial completed successfully. Check the model, preprocessing recipe, and folds.")
    return {
        "best_params": study.best_params, "best_score": round(study.best_value, 6),
        "metric": metric, "n_trials": len(history), "n_trials_requested": n_trials, "history": history,
    }
