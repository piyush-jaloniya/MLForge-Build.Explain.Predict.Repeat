"""Validation, data splits and construction shared by training and tuning."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, KFold, StratifiedKFold, TimeSeriesSplit, train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from ml_engine.models.classical import AVAILABLE_MODELS, build_model
from ml_engine.preprocessing.pipeline import FeatureRecipe, TrainingPipeline, numeric_column


def validate_selection(df, features, target, task, model_name=None):
    if task not in {"classification", "regression"}:
        raise ValueError("Choose classification or regression.")
    if not target:
        raise ValueError("Choose a target column.")
    if not features or len(set(features)) != len(features) or target in features:
        raise ValueError("Choose unique input columns and keep the target separate.")
    missing = set([*features, target]) - set(df.columns)
    if missing:
        raise ValueError(f"Columns not found: {', '.join(sorted(missing))}.")
    if model_name and not any(m["name"] == model_name and task in m["task_types"] for m in AVAILABLE_MODELS):
        raise ValueError(f"Model '{model_name}' is unavailable for {task}.")
    if not df[target].notna().any():
        raise ValueError("The target does not contain any labeled rows.")


def build_pipeline(model_name, task, params, recipe, numeric_columns, random_state):
    model = build_model(model_name, task, params)
    if "n_jobs" in model.get_params():
        model.set_params(n_jobs=1)
    if "random_state" in model.get_params() and "random_state" not in params:
        model.set_params(random_state=random_state)
    return TrainingPipeline([
        ("preprocess", FeatureRecipe(recipe, numeric_columns)),
        ("model", model),
    ])


def prepare_split(df, features, target, task, test_size, random_state, cv_folds,
                  split_strategy="random", split_column=None):
    X = df[features].reset_index(drop=True)
    y = df[target].reset_index(drop=True)
    # Unlabeled rows are unavailable for supervised scoring. Keep original row IDs.
    rows = np.flatnonzero(y.notna())
    groups = None
    times = None
    if split_strategy in {"time", "group"}:
        if split_column not in df.columns or split_column in [*features, target]:
            raise ValueError("Select a separate split column that is not an input or the target.")
        values = df[split_column].reset_index(drop=True)
        if values.iloc[rows].isna().any():
            raise ValueError("The split column contains missing values.")
        if split_strategy == "group":
            groups = values
            splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
            left, right = next(splitter.split(X.iloc[rows], y.iloc[rows], groups.iloc[rows]))
            train, test = rows[left], rows[right]
        else:
            times = pd.to_datetime(values.iloc[rows], errors="raise", utc=True)
            distinct = pd.Index(times.unique()).sort_values()
            boundary = len(distinct) - max(1, int(np.ceil(len(distinct) * test_size)))
            if boundary < 1:
                raise ValueError("A chronological split requires at least two distinct timestamps.")
            train, test = rows[times < distinct[boundary]], rows[times >= distinct[boundary]]
    elif split_strategy == "random":
        train, test = train_test_split(
            rows, test_size=test_size, random_state=random_state,
            stratify=y.iloc[rows] if task == "classification" else None,
        )
    else:
        raise ValueError("Unknown split strategy.")

    X_train, X_test = X.iloc[train], X.iloc[test]
    y_train, y_test = y.iloc[train], y.iloc[test]
    label_encoder = None
    if task == "classification":
        label_encoder = LabelEncoder().fit(y_train)
        if len(label_encoder.classes_) < 2:
            raise ValueError("Training needs at least two classes.")
        if not y_test.isin(label_encoder.classes_).all():
            raise ValueError("The holdout has a class missing from training. Adjust the split.")
        y_train = pd.Series(label_encoder.transform(y_train), index=X_train.index)
        y_test = pd.Series(label_encoder.transform(y_test), index=X_test.index)
    else:
        y_train, y_test = numeric_column(y_train), numeric_column(y_test)

    if groups is not None:
        folds = GroupKFold(n_splits=cv_folds).split(X_train, y_train, groups.iloc[train])
    elif times is not None:
        training_times = times.loc[train]
        distinct = pd.Index(training_times.unique()).sort_values()
        folds = (
            (np.flatnonzero(training_times.isin(distinct[left])),
             np.flatnonzero(training_times.isin(distinct[right])))
            for left, right in TimeSeriesSplit(n_splits=cv_folds).split(distinct)
        )
    else:
        splitter = StratifiedKFold(cv_folds) if task == "classification" else KFold(cv_folds)
        folds = splitter.split(X_train, y_train)
    folds = list(folds)
    return X_train, X_test, y_train, y_test, label_encoder, folds


def score_fold(pipeline, X, y, fit_rows, validation_rows, scorer):
    """Fit a fresh pipeline and score it on the corresponding validation rows."""
    candidate = clone(pipeline)
    X_fit, y_fit = X.iloc[fit_rows], y.iloc[fit_rows]
    X_valid, y_valid = X.iloc[validation_rows], y.iloc[validation_rows]
    if isinstance(candidate.named_steps["model"], XGBClassifier):
        # XGBoost expects contiguous class IDs. Group or time folds can omit
        # classes, so encode the fit rows and map predictions back for accuracy.
        encoder = LabelEncoder().fit(y_fit)
        if len(encoder.classes_) < 2:
            raise ValueError(
                "An XGBoost classification fold has fewer than two training classes. "
                "Adjust the split so each fold's training rows contain at least two classes."
            )
        candidate.fit(X_fit, encoder.transform(y_fit))
        predictions = encoder.inverse_transform(candidate.predict(X_valid))
        return accuracy_score(y_valid, predictions)
    candidate.fit(X_fit, y_fit)
    return scorer(candidate, X_valid, y_valid)


def evaluation_id(dataset_id, target, task, X_test):
    payload = json.dumps([dataset_id, target, task, sorted(X_test.index.tolist())])
    return hashlib.sha256(payload.encode()).hexdigest()
