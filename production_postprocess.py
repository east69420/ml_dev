"""Lightweight helpers for turning engineered features into model-driven predictions.

This module provides two focused utilities:

1. ``append_model_predictions``
   Takes a DataFrame of engineered features and appends all configured model
   prediction columns, respecting stage ordering and inter-model dependencies.

2. ``convert_predictions_to_prices``
   Translates percentage / log-return style predictions into absolute price
   levels so downstream consumers can reason in native price units.

The implementation is adapted from ``production_inference.py`` but trimmed down
and modernised to take full advantage of the incremental caches now built into
``featureEngineer.Features``.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import joblib
import numpy as np
import pandas as pd

from ML_setup import CONFIG

# ---------------------------------------------------------------------------
# Model bundle utilities
# ---------------------------------------------------------------------------

_MODEL_BUNDLE_CACHE: Dict[Path, Dict] = {}


def _extract_stage_number(stage_value) -> int:
    """Extract the integer stage identifier from config metadata."""
    if stage_value is None:
        return 0
    if isinstance(stage_value, (int, float)):
        return int(stage_value)
    digits = "".join(ch for ch in str(stage_value) if ch.isdigit())
    return int(digits) if digits else 0


def load_model_bundle(bundle_path: str | Path) -> Dict:
    """Load a model bundle (.pkl) from disk, caching subsequent requests."""
    canonical_path = Path(bundle_path).resolve()
    if canonical_path in _MODEL_BUNDLE_CACHE:
        return _MODEL_BUNDLE_CACHE[canonical_path]

    bundle = joblib.load(canonical_path)
    if not isinstance(bundle, dict) or "model" not in bundle or "features" not in bundle:
        raise ValueError(
            f"Model bundle at {canonical_path} must be a dict with 'model' and 'features'."
        )

    _MODEL_BUNDLE_CACHE[canonical_path] = bundle
    return bundle


def predict_from_bundle(bundle: Dict, feature_frame: pd.DataFrame) -> np.ndarray:
    """Generate predictions for ``feature_frame`` using the supplied bundle."""
    feature_list = bundle["features"]
    missing = [name for name in feature_list if name not in feature_frame.columns]
    if missing:
        preview = ", ".join(missing[:5])
        if len(missing) > 5:
            preview += f", ... ({len(missing) - 5} more)"
        raise KeyError(f"Missing {len(missing)} required features: {preview}")

    X_input = feature_frame[feature_list]
    model = bundle["model"]

    if hasattr(model, "predict_proba"):
        preds = model.predict_proba(X_input)
        preds = np.asarray(preds)
        if preds.ndim == 2:
            preds = preds[:, 1] if preds.shape[1] == 2 else preds[:, 0]
    else:
        preds = model.predict(X_input)

    return np.asarray(preds).ravel()


# ---------------------------------------------------------------------------
# Core public helpers
# ---------------------------------------------------------------------------

def append_model_predictions(
    features_df: pd.DataFrame,
    model_config: Optional[Dict] = None,
    *,
    verbose: bool = False,
) -> pd.DataFrame:
    """Append all configured model predictions to ``features_df``.

    Parameters
    ----------
    features_df:
        DataFrame produced by ``featureEngineer.Features`` (or equivalent).
        This frame is *not* mutated; a new DataFrame copy is returned.
    model_config:
        Optional override for ``CONFIG['features']['derived_probability_features']``.
        The config is expected to expose ``enabled`` and ``models_to_use`` keys.
    verbose:
        When ``True`` prints a short execution summary.

    Returns
    -------
    pandas.DataFrame
        Copy of ``features_df`` with ``model_*`` prediction columns appended.
    """

    cfg = model_config or CONFIG["features"].get("derived_probability_features", {})
    if not cfg.get("enabled", False):
        if verbose:
            print("Model inference disabled in config; returning original features.")
        return features_df.copy()

    models_to_use = cfg.get("models_to_use", {})
    if not models_to_use:
        if verbose:
            print("No models configured; returning original features.")
        return features_df.copy()

    ordered_models = sorted(
        models_to_use.items(),
        key=lambda item: (
            _extract_stage_number(item[1].get("stage")),
            item[1].get("target_type") or "",
            item[1].get("percentile") if item[1].get("percentile") is not None else -1,
            item[0],
        ),
    )

    base_features = features_df.copy()
    working_features = base_features.copy()
    prediction_columns: Dict[str, np.ndarray] = {}
    stage_predictions: list[tuple[str, np.ndarray]] = []
    stage_stats: Dict[int, int] = {}
    current_stage: Optional[int] = None
    skipped: list[tuple[str, str]] = []

    for model_key, model_info in ordered_models:
        feature_name = (
            model_info.get("feature_name")
            or model_info.get("source_model_name")
            or model_key
        )

        bundle_path = model_info.get("model_artifact_path")
        if not bundle_path:
            skipped.append((feature_name, "missing model path"))
            continue

        try:
            bundle = load_model_bundle(bundle_path)
            preds = predict_from_bundle(bundle, working_features)
            preds_array = np.asarray(preds, dtype=np.float32)
            prediction_columns[feature_name] = preds_array

            stage_num = _extract_stage_number(model_info.get("stage"))
            stage_stats[stage_num] = stage_stats.get(stage_num, 0) + 1

            stage_predictions.append((feature_name, preds_array))

            if current_stage is not None and stage_num != current_stage:
                if stage_predictions:
                    stage_df = pd.DataFrame(
                        {name: arr for name, arr in stage_predictions[:-1]},
                        index=working_features.index,
                    )
                    working_features = pd.concat([working_features, stage_df], axis=1)
                    stage_predictions = [(feature_name, preds_array)]

            current_stage = stage_num

        except FileNotFoundError:
            skipped.append((feature_name, f"file not found: {Path(bundle_path).name}"))
        except KeyError as exc:
            skipped.append((feature_name, f"missing features: {str(exc)[:50]}"))
        except Exception as exc:  # pragma: no cover - defensive logging
            skipped.append((feature_name, f"error: {type(exc).__name__}: {str(exc)[:50]}"))

    if stage_predictions:
        stage_df = pd.DataFrame({name: arr for name, arr in stage_predictions}, index=working_features.index)
        working_features = pd.concat([working_features, stage_df], axis=1)

    if not prediction_columns:
        if verbose:
            print("No predictions generated; returning original features.")
        return base_features

    predictions_df = pd.DataFrame(prediction_columns, index=base_features.index)
    result_df = pd.concat([base_features, predictions_df], axis=1)

    if skipped:
        result_df.attrs["skipped_models"] = skipped

    if verbose:
        total_models = len(models_to_use)
        successful = len(prediction_columns)
        print(f"Generated predictions from {successful}/{total_models} models")
        if stage_stats:
            stage_summary = ", ".join(
                f"stage {stage}: {count}" for stage, count in sorted(stage_stats.items())
            )
            print(f"  Stage coverage: {stage_summary}")
        if skipped:
            preview = ", ".join(f"{name} ({reason})" for name, reason in skipped[:3])
            more = f", ... ({len(skipped) - 3} more)" if len(skipped) > 3 else ""
            print(f"  Skipped {len(skipped)} model(s): {preview}{more}")

    return result_df


def convert_predictions_to_prices(
    predictions_df: pd.DataFrame,
    *,
    include_context_cols: bool = True,
    verbose: bool = False,
    next_row: Optional[Dict[str, Any] | pd.Series | pd.DataFrame] = None,
) -> pd.DataFrame:
    """Convert percentage-based model outputs into absolute price levels.

    Parameters
    ----------
    predictions_df:
        DataFrame containing the latest engineered features and model predictions.
    include_context_cols:
        When ``True`` (default) keeps OHLCV + temporal context columns alongside
        converted prediction prices.
    verbose:
        Emits a short conversion summary when enabled.
    next_row:
        Optional mapping / Series / single-row DataFrame that, when supplied,
        appends a *placeholder* "next" timestamp row to the returned frame. The
        payload must include ``timestamp`` (datetime-like). The hour and
        day-of-week values are inferred unless explicitly provided. Only the
        following columns are populated on the extra row: ``hour``,
        ``day_of_week``, ``prev_close``, ``window_prev_close``, and ``o``. All
        other columns are filled with ``pd.NA`` so downstream logic can spot the
        boundary cleanly.
    """

    required_cols = ["prev_close", "window_prev_close"]
    missing = [col for col in required_cols if col not in predictions_df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    output_df = pd.DataFrame(index=predictions_df.index)

    if include_context_cols:
        context_cols = ["s", "o", "h", "l", "c", "v"]
        for col in context_cols:
            if col in predictions_df.columns:
                output_df[col] = predictions_df[col]
        output_df["hour"] = predictions_df.index.hour
        output_df["day_of_week"] = predictions_df.index.dayofweek
        output_df["prev_close"] = predictions_df["prev_close"]
        output_df["window_prev_close"] = predictions_df["window_prev_close"]

    model_cols = [col for col in predictions_df.columns if col.startswith("model_")]
    if not model_cols:
        if verbose:
            print("No model_* columns detected; returning context-only frame.")
        return output_df

    conversions = {"abs_exp": 0, "exp1": 0, "logret": 0, "hours_to_expiry": 0, "other": 0}
    price_columns: Dict[str, pd.Series] = {}
    time_columns: Dict[str, np.ndarray] = {}

    for model_col in model_cols:
        values = predictions_df[model_col].values

        if "hours_to_expiry" in model_col:
            time_columns[model_col] = values.astype(np.int32)
            conversions["hours_to_expiry"] += 1
            continue

        if model_col.startswith("model_abs_exp"):
            reference = predictions_df["window_prev_close"].values
            price_values = reference * (1.0 + values)
            conversions["abs_exp"] += 1
        elif model_col.startswith("model_exp1"):
            reference = predictions_df["window_prev_close"].values
            price_values = reference * (1.0 + values)
            conversions["exp1"] += 1
        elif model_col.startswith("model_logret"):
            reference = predictions_df["prev_close"].values
            price_values = reference * np.exp(values)
            conversions["logret"] += 1
        else:
            reference = predictions_df["prev_close"].values
            price_values = reference * (1.0 + values)
            conversions["other"] += 1

        price_array = np.asarray(price_values, dtype=np.float64)
        rounded = np.round(price_array)
        formatted = []
        for val in rounded:
            if np.isnan(val):
                formatted.append(pd.NA)
            else:
                formatted.append(f"{int(val):,}")
        price_series = pd.Series(formatted, index=predictions_df.index, dtype="string")
        price_columns[f"{model_col}_price"] = price_series

    if price_columns:
        price_df = pd.DataFrame(price_columns, index=predictions_df.index)
        output_df = pd.concat([output_df, price_df], axis=1)

    if time_columns:
        time_df = pd.DataFrame(time_columns, index=predictions_df.index)
        output_df = pd.concat([output_df, time_df], axis=1)

    if next_row is not None:
        if isinstance(next_row, pd.DataFrame):
            if len(next_row) != 1:
                raise ValueError("next_row DataFrame must contain exactly one row")
            payload: Dict[str, Any] = next_row.iloc[0].to_dict()
        elif isinstance(next_row, pd.Series):
            payload = next_row.to_dict()
        elif isinstance(next_row, dict):
            payload = dict(next_row)
        else:
            raise TypeError("next_row must be a dict, Series, or single-row DataFrame")

        timestamp = payload.pop("timestamp", None)
        if timestamp is None:
            raise ValueError("next_row payload must include a 'timestamp'")
        timestamp = pd.to_datetime(timestamp)

        if include_context_cols:
            for col in ("o", "hour", "day_of_week", "prev_close", "window_prev_close"):
                if col not in output_df.columns:
                    output_df[col] = pd.NA

        append_dict = {col: pd.NA for col in output_df.columns}

        hour_value = payload.get("hour", timestamp.hour)
        day_value = payload.get("day_of_week", timestamp.dayofweek)
        prev_close_value = payload.get("prev_close")
        if prev_close_value is None and "prev_close" in output_df.columns and len(output_df):
            prev_close_value = output_df["prev_close"].iloc[-1]
        window_prev_close_value = payload.get("window_prev_close")
        if (
            window_prev_close_value is None
            and "window_prev_close" in output_df.columns
            and len(output_df)
        ):
            window_prev_close_value = output_df["window_prev_close"].iloc[-1]
        open_value = payload.get("o")

        value_assignments = {
            "hour": hour_value,
            "day_of_week": day_value,
            "prev_close": prev_close_value,
            "window_prev_close": window_prev_close_value,
            "o": open_value,
        }

        for col, value in value_assignments.items():
            if col in append_dict and value is not None:
                append_dict[col] = value

        next_row_series = pd.Series(append_dict, name=timestamp)
        output_df = pd.concat([output_df, next_row_series.to_frame().T])

    if verbose:
        print("\n=== Prediction → Price Conversion Summary ===")
        print(f"  abs_exp*: {conversions['abs_exp']}")
        print(f"  exp1*:   {conversions['exp1']}")
        print(f"  logret*: {conversions['logret']}")
        if conversions['hours_to_expiry']:
            print(f"  hours_to_expiry: {conversions['hours_to_expiry']} (kept as hours)")
        if conversions['other']:
            print(f"  other: {conversions['other']}")
        print(f"Output shape: {output_df.shape}")

    return output_df


__all__ = [
    "append_model_predictions",
    "convert_predictions_to_prices",
    "load_model_bundle",
    "predict_from_bundle",
]
