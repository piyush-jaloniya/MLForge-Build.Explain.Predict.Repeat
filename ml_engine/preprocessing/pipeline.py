"""Fit a preprocessing recipe on training rows and replay it at inference."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, OrdinalEncoder, RobustScaler, StandardScaler
from sklearn.utils.validation import check_is_fitted

ROW_STEPS = {"drop_nulls", "drop_duplicates", "remove_outliers_iqr", "remove_outliers_zscore"}
SCALERS = {
    "scale_standard": StandardScaler,
    "scale_minmax": MinMaxScaler,
    "scale_robust": RobustScaler,
}
FILL_STEPS = {"fill_mean", "fill_median", "fill_mode", "fill_constant"}


def numeric_column(series):
    converted = pd.to_numeric(series, errors="raise").astype(float)
    if np.isinf(converted).any():
        raise ValueError(f"Column '{series.name}' contains infinite values.")
    return converted


def _category_frame(frame):
    return frame.astype("string").fillna("").astype(str)


class FeatureRecipe(TransformerMixin, BaseEstimator):
    """Ordered, cloneable recipe. Only fitting may remove rows."""

    def __init__(self, steps=(), numeric_columns=()):
        self.steps = steps
        self.numeric_columns = numeric_columns

    def _frame(self, X):
        frame = X.copy()
        for col in self.numeric_columns:
            frame[col] = numeric_column(frame[col])
        return frame

    def fit(self, X, y=None):
        self.fit_training(X, y)
        return self

    def fit_training(self, X, y):
        frame = self._frame(X)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.operations_ = []
        for step in self.steps:
            kind, params = step["type"], step.get("params", {})
            columns = [col for col in params.get("columns", []) if col in frame]
            if not params.get("columns") and kind in FILL_STEPS | {"drop_nulls"}:
                columns = list(frame.select_dtypes(include="number") if kind in {"fill_mean", "fill_median"} else frame)
            if kind in ROW_STEPS:
                frame = self._select_training_rows(frame, y, kind, columns, params)
                continue
            if not columns:
                continue
            state = self._fit_operation(frame, kind, columns, params)
            op = (kind, columns, state)
            self.operations_.append(op)
            frame = self._apply(frame, *op)
        if frame.empty:
            raise ValueError("The recipe leaves no training rows or input columns.")
        self.output_columns_ = list(frame.columns)
        return self._numeric_output(frame)

    def transform(self, X):
        check_is_fitted(self, "operations_")
        frame = self._frame(X.loc[:, list(self.feature_names_in_)])
        for op in self.operations_:
            frame = self._apply(frame, *op)
        return self._numeric_output(frame)

    def get_feature_names_out(self, input_features=None):
        check_is_fitted(self, "output_columns_")
        return np.asarray(self.output_columns_, dtype=object)

    @staticmethod
    def _select_training_rows(frame, y, kind, cols, params):
        if kind == "drop_nulls":
            return frame.dropna(subset=cols) if cols else frame
        if kind == "drop_duplicates":
            joined = frame.copy()
            if y is not None:
                joined.columns = range(len(joined.columns))
                joined[len(joined.columns)] = y.reindex(frame.index)
            return frame.loc[~joined.duplicated()]
        keep = pd.Series(True, index=frame.index)
        for col in cols:
            if not pd.api.types.is_numeric_dtype(frame[col]):
                continue
            series = frame[col]
            if kind == "remove_outliers_iqr":
                low, high = series.quantile([0.25, 0.75])
                margin = (high - low) * params.get("factor", 1.5)
                keep &= series.between(low - margin, high + margin)
            else:
                scale = series.std()
                if pd.notna(scale) and scale > 0:
                    keep &= ((series - series.mean()) / scale).abs() <= params.get("threshold", 3.0)
        return frame.loc[keep]

    @staticmethod
    def _fit_operation(frame, kind, cols, params):
        if kind == "drop_column":
            return None
        if kind in FILL_STEPS:
            values = {}
            for col in cols:
                series = frame[col]
                if kind == "fill_constant":
                    values[col] = params.get("value", 0)
                elif kind == "fill_mean":
                    values[col] = numeric_column(series).mean()
                elif kind == "fill_median":
                    values[col] = numeric_column(series).median()
                else:
                    modes = series.mode()
                    if not modes.empty:
                        values[col] = modes.iloc[0]
                if col in values and pd.isna(values[col]):
                    raise ValueError(f"Cannot learn an imputation value for '{col}' from the training rows.")
            return values
        if kind in SCALERS:
            return SCALERS[kind]().fit(frame[cols].apply(numeric_column))
        if kind == "encode_label":
            return OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1).fit(_category_frame(frame[cols]))
        if kind == "encode_onehot":
            categories = _category_frame(frame[cols])
            width = int(categories.nunique().sum()) + len(frame.columns) - len(cols)
            if width * len(frame) > 12_000_000:
                raise ValueError('The one-hot encoding would exceed the feature matrix limit.')
            return OneHotEncoder(
                handle_unknown="ignore", sparse_output=False,
                drop="first" if params.get("drop_first", True) else None,
            ).fit(categories)
        raise ValueError(f"Unknown preprocessing operation '{kind}'.")

    @staticmethod
    def _apply(frame, kind, cols, state):
        if kind == "drop_column":
            return frame.drop(columns=cols)
        if kind in FILL_STEPS:
            for col, value in state.items():
                frame[col] = frame[col].fillna(value)
        elif kind in SCALERS:
            frame[cols] = state.transform(frame[cols].apply(numeric_column))
        elif kind == "encode_label":
            frame[cols] = state.transform(_category_frame(frame[cols]))
        else:
            encoded = pd.DataFrame(
                state.transform(_category_frame(frame[cols])),
                index=frame.index, columns=state.get_feature_names_out(cols),
            )
            frame = pd.concat([frame.drop(columns=cols), encoded], axis=1, verify_integrity=True)
        return frame

    @staticmethod
    def _numeric_output(frame):
        try:
            return frame.apply(numeric_column)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Use an encoding step for categorical features and valid numeric inputs: {exc}") from exc


class TrainingPipeline(Pipeline):
    """A sklearn pipeline that keeps target rows aligned during training-only filtering."""

    def fit(self, X, y):
        y = pd.Series(y, index=X.index)
        recipe, model = self.named_steps["preprocess"], self.named_steps["model"]
        transformed = recipe.fit_training(X, y)
        model.fit(transformed, y.loc[transformed.index])
        return self
