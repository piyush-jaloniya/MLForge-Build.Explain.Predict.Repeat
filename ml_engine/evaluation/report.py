"""Format saved experiment results for reports and interpretation."""
from __future__ import annotations

import math
import re
from statistics import mean

from ml_engine.models.classical import AVAILABLE_MODELS


_CLASSIFICATION_METRICS = (
    ("Accuracy", "accuracy", ".1%"),
    ("Macro F1", "f1_macro", ".4f"),
    ("Weighted F1", "f1_weighted", ".4f"),
    ("Weighted precision", "precision_weighted", ".4f"),
    ("Weighted recall", "recall_weighted", ".4f"),
    ("Matthews correlation coefficient", "mcc", ".4f"),
    ("ROC-AUC", "auc_roc", ".4f"),
    ("Log loss", "log_loss", ".4f"),
)
_REGRESSION_METRICS = (
    ("R²", "r2", ".4f"),
    ("Mean absolute error", "mae", ".4f"),
    ("Root mean squared error", "rmse", ".4f"),
    ("Mean squared error", "mse", ".4f"),
    ("Mean absolute percentage error (%)", "mape", ".2f"),
)
_PRIMARY_METRICS = {
    "classification": ("accuracy", "accuracy", ".1%"),
    "regression": ("r2", "R²", ".4f"),
}
_CALIBRATION_NOTE = "Probability calibration remains unverified for this run."

_STEP_LABELS = {
    "fill_mean": "Mean imputation",
    "fill_median": "Median imputation",
    "fill_mode": "Most-frequent-value imputation",
    "fill_constant": "Constant-value imputation",
    "encode_label": "Ordinal encoding",
    "encode_onehot": "One-hot encoding",
    "scale_standard": "Standard scaling",
    "scale_minmax": "Min–max scaling",
    "scale_robust": "Robust scaling",
}


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _code(value):
    text = " ".join(str(value).splitlines())
    fence = chr(96) * (1 + max((len(match) for match in re.findall(r"\x60+", text)), default=0))
    return f"{fence} {text} {fence}"


def validation_summary(record):
    scores = [score for score in record.cv_scores if _number(score)] if isinstance(record.cv_scores, list) else []
    return (len(scores), mean(scores)) if scores else (0, None)


def primary_metric(record):
    return _PRIMARY_METRICS[record.task_type]


def _classification_counts(record):
    confusion = record.metrics.get("confusion_matrix") or []
    correct = sum(row[index] for index, row in enumerate(confusion))
    return correct, sum(map(sum, confusion))


def _has_probability_metrics(record):
    return record.task_type == "classification" and any(
        _number(record.metrics.get(key)) for key in ("auc_roc", "log_loss")
    )


def build_metrics_interpretation(record, next_check):
    """Summarize the selected run without treating model suggestions as evidence."""
    key, label, fmt = primary_metric(record)
    fold_count, cv_mean = validation_summary(record)
    lines = ["**Cross-validation (training partition)**"]
    if fold_count:
        fold_label = "fold" if fold_count == 1 else "folds"
        lines.append(f"Mean {label} was **{cv_mean:{fmt}}** across {fold_count} {fold_label}.")
    else:
        lines.append("Cross-validation scores are unavailable for this run.")

    lines.extend(["", "**Held-out evaluation (test partition)**"])
    score = record.metrics.get(key)
    if _number(score):
        result = f"Held-out {label} was **{score:{fmt}}**"
        if record.task_type == "classification":
            correct, total = _classification_counts(record)
            if total:
                result += f" ({correct:,} of {total:,} predictions correct)"
        elif record.metrics.get("y_test"):
            result += f" on {len(record.metrics['y_test']):,} rows"
        lines.append(result + ".")
    else:
        lines.append(f"Held-out {label} is unavailable for this run.")

    extra_metrics = [
        f"{name} was **{record.metrics[key]:.4f}**"
        for name, key in (("Macro F1", "f1_macro"), ("ROC-AUC", "auc_roc"), ("Log loss", "log_loss"))
        if _number(record.metrics.get(key))
    ] if record.task_type == "classification" else []
    if extra_metrics:
        lines.append(". ".join(extra_metrics) + ".")
    if _has_probability_metrics(record):
        lines.extend(["", _CALIBRATION_NOTE])
    lines.extend(["", "**Suggested next check**", next_check])
    return "\n".join(lines)


def suggested_checks(record, importance):
    if record.task_type == "classification":
        checks = {"errors": "Inspect holdout misclassifications in the confusion matrix to see which classes are confused."}
    else:
        checks = {"errors": "Inspect holdout residuals for systematic errors across the predicted range."}
    checks["baseline"] = "Compare a simple baseline using the same training folds and evaluation split."
    checks["tuning"] = "Use training cross-validation to compare hyperparameters. Reserve an independent holdout for the final evaluation."
    if importance:
        checks["features"] = "Test a smaller feature set using training cross-validation and compare it with the current recipe."
    if record.task_type == "classification" and _number(record.metrics.get("log_loss")):
        checks["calibration"] = "Use a reliability diagram on independent evaluation data to assess probability calibration."
    return checks


def build_report(record, artifact, importance, checks):
    classification = record.task_type == "classification"
    model = next((item["display_name"] for item in AVAILABLE_MODELS if item["name"] == record.model_name),
                 record.model_name.replace("_", " "))
    filename = artifact.get("dataset_filename")
    n_rows = artifact.get("dataset_rows")
    n_cols = len(artifact.get("dataset_columns") or ())
    feature_cols = record.feature_cols
    split = {"random": "Random", "group": "Group-based", "time": "Chronological"}.get(artifact.get("split_strategy"))
    if split and artifact.get("split_column"):
        split += f" using {_code(artifact['split_column'])}"

    lines = ["# Model experiment report", "", "## Experiment setup", ""]
    lines.append(f"- **Model** {_code(model)}")
    lines.append(f"- **Task and target** {record.task_type.capitalize()} using {_code(record.target_col)}.")
    if filename:
        lines.append(f"- **Dataset** {_code(filename)}.")
    if _number(n_rows) and n_cols:
        lines.append(f"- **Dataset size** {n_rows:,} rows and {n_cols:,} columns.")
    if feature_cols:
        feature_names = ", ".join(_code(column) for column in feature_cols[:12])
        extra = f" and {len(feature_cols) - 12} more" if len(feature_cols) > 12 else ""
        lines.append(f"- **Raw inputs** {feature_names}{extra}.")
    if split:
        lines.append(f"- **Evaluation split** {split}.")

    lines.extend(["", "## Preprocessing", ""])
    recipe = artifact.get("recipe")
    if recipe:
        for index, step in enumerate(recipe, 1):
            kind = step["type"]
            label = _STEP_LABELS.get(kind, kind.replace("_", " ").capitalize())
            cols = step.get("params", {}).get("columns") or []
            scope = " for " + ", ".join(_code(col) for col in cols[:12]) if cols else ""
            if len(cols) > 12:
                scope += f" and {len(cols) - 12} more"
            lines.append(f"{index}. **{label}**{scope}.")
    elif recipe == []:
        lines.append("This run used an empty preprocessing recipe.")
    else:
        lines.append("Preprocessing details are unavailable for this artifact.")

    fold_count, cv_mean = validation_summary(record)
    lines.extend(["", "## Cross-validation (training partition)", ""])
    _, metric, fmt = primary_metric(record)
    if fold_count:
        label = "fold" if fold_count == 1 else "folds"
        lines.append(f"**Mean cross-validation {metric}** was **{cv_mean:{fmt}}** across {fold_count} {label}.")
    else:
        lines.append("Cross-validation scores are unavailable for this run.")

    lines.extend(["", "## Held-out evaluation (test partition)", ""])
    if classification:
        correct, total = _classification_counts(record)
        if total:
            lines.extend([f"**{correct:,} of {total:,} held-out rows** were classified correctly.", ""])
    elif record.metrics.get("y_test"):
        lines.extend([f"Evaluation used **{len(record.metrics['y_test']):,} held-out rows**.", ""])

    fields = _CLASSIFICATION_METRICS if classification else _REGRESSION_METRICS
    values = [(label, format(record.metrics[key], fmt)) for label, key, fmt in fields if _number(record.metrics.get(key))]
    if values:
        lines.extend(["| Held-out metric | Value |", "| --- | ---: |"])
        lines.extend(f"| {label} | {value} |" for label, value in values)
    else:
        lines.append("Held-out metrics are unavailable for this run.")
    if _has_probability_metrics(record):
        lines.extend(["", _CALIBRATION_NOTE])

    if importance:
        lines.extend(["", "## Model-native feature importance", ""])
        top = sorted(importance.items(), key=lambda item: item[1], reverse=True)[:5]
        lines.extend(f"- {_code(column)} scored **{value:.4f}**." for column, value in top)

    lines.extend(["", "## Suggested next checks", ""])
    lines.extend(f"- {check}" for check in checks)
    return "\n".join(lines) + "\n"
