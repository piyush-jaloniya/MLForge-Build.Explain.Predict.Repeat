"""Read artifacts produced by the training worker."""
from __future__ import annotations

import pickle


def read_artifact(path):
    if not path:
        raise ValueError("The run has no saved artifact.")
    with open(path, "rb") as stream:
        return pickle.load(stream)


def model_for_run(record):
    if record.model_object is not None:
        return record.model_object
    return read_artifact(record.artifact_path)["model"]


def native_importance(record):
    import numpy as np

    model = model_for_run(record)
    columns = record.feature_cols
    if hasattr(model, "named_steps"):
        columns = model.named_steps["preprocess"].get_feature_names_out()
        model = model.named_steps["model"]
    if hasattr(model, "feature_importances_"):
        weights = model.feature_importances_
    elif hasattr(model, "coef_"):
        weights = np.abs(model.coef_)
        if weights.ndim > 1:
            weights = weights.mean(axis=0)
    else:
        return {}
    return {str(col): float(weight) for col, weight in zip(columns, weights)}
