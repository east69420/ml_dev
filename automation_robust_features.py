"""Command-line automation for robust feature generation across multiple targets.

This script mirrors the notebook workflow used for the robust feature automation
cell and exposes it through a CLI. It loads historical data, engineers features
and targets, runs the iterative family search with CV-only selection, aggregates
robust features across multiple stochastic reruns, and writes artefacts to disk.
"""

from __future__ import annotations

import argparse
import json
import logging
import random
import re
from collections import defaultdict
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import ElasticNet, Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import lightgbm as lgb
import xgboost as xgb

from data_pipeline import load_data
from featureEngineer import FeatureEngineer
from targetEngineer import ExpirationTargetEngineer
from ML_setup import CONFIG

logger = logging.getLogger("robust_feature_automation")

STANDARD_FEATURES: Sequence[str] = [
    "cCProgActP",
    "cCProgMaxP",
    "cCProgMinP",
    "cCProgVlm",
    "hour_of_week_cos",
    "hour_of_week_sin",
    "tte_phase_sin"

]

FAMILY_REGEXES: Dict[str, str] = {
    "volatility": r"^vol_",
    "empirical_pct": r"^emp_pct_",
    "empirical_freq": r"^emp_freq_",
    "tte_cycle": r"^tte_",
    "progression_current": r"^cCProg",
    "progression_prev_weekday": r"^prev_weekday_",
    "progression_prev_saturday": r"^prev_saturday_",
    "progression_prev_sunday": r"^prev_sunday_",
    "compressed_range": r"compressed",
    "volume_surprises": r"volume",
    "returns": r"return",
}


@dataclass
class DatasetSplits:
    features: pd.DataFrame
    targets: pd.DataFrame
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    train_len: int
    val_len: int


def prepare_datasets(config: Dict[str, Any]) -> DatasetSplits:
    """Load raw history, engineer features/targets, and create time-based splits."""

    logger.info("Loading raw history and engineering features/targets")
    raw_history = load_data(config["data"]["path"])

    slice_start = config["data"].get("slice_start", 0)
    slice_end = config["data"].get("slice_end", None)
    if isinstance(slice_start, int) and isinstance(slice_end, int):
        history_slice = raw_history.iloc[slice_start:] if slice_end == -1 else raw_history.iloc[slice_start:slice_end]
    else:
        history_slice = raw_history.loc[slice_start:slice_end]
    history_slice = history_slice.sort_index().copy()

    feature_params = dict(config["features"]["params"])
    verbose = feature_params.pop("verbose", False)
    feature_engineer = FeatureEngineer(verbose=verbose, **feature_params)
    feature_engineer.fit(history_slice)
    features = feature_engineer.transform(history_slice)

    target_engineer = ExpirationTargetEngineer(**config["targets"]["params"])
    targets = target_engineer.fit_transform(features).reindex(features.index)

    combined_df = features.join(targets, how="inner").dropna()

    raw_price_cols = [col for col in ("o", "h", "l", "c") if col in features.columns]
    if raw_price_cols:
        features = features.drop(columns=raw_price_cols)

    features = features.reindex(combined_df.index)
    targets = targets.reindex(combined_df.index)

    split_cfg = config["splitting"]
    train_pct = split_cfg["train_pct"]
    val_pct = split_cfg["val_pct"]

    n_rows = len(combined_df)
    train_end = int(n_rows * train_pct)
    val_end = train_end + int(n_rows * val_pct)

    X_train = features.iloc[:train_end]
    X_val = features.iloc[train_end:val_end]
    X_test = features.iloc[val_end:]

    logger.info(
        "Dataset shapes -> features: %s, targets: %s, X_train/X_val/X_test: %s/%s/%s",
        features.shape,
        targets.shape,
        X_train.shape,
        X_val.shape,
        X_test.shape,
    )

    return DatasetSplits(
        features=features,
        targets=targets,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        train_len=len(X_train),
        val_len=len(X_val),
    )


def build_core_and_families(features: pd.DataFrame) -> Tuple[List[str], Dict[str, List[str]], pd.DataFrame]:
    """Return core feature list, family mapping, and family summary DataFrame."""

    available = [f for f in STANDARD_FEATURES if f in features.columns]
    missing = sorted(set(STANDARD_FEATURES) - set(available))
    if missing:
        logger.warning("Missing standard features: %s", ", ".join(missing))
    if not available:
        raise ValueError("Core feature list is empty; ensure STANDARD_FEATURES exist in engineered set")

    candidate_features = [f for f in features.columns if f not in set(available)]
    feature_families: Dict[str, List[str]] = defaultdict(list)
    for feat in candidate_features:
        matched = False
        for family_name, pattern in FAMILY_REGEXES.items():
            if re.search(pattern, feat):
                feature_families[family_name].append(feat)
                matched = True
                break
        if not matched:
            prefix = feat.split("_")[0]
            feature_families[f"prefix:{prefix}"].append(feat)

    feature_families = {k: sorted(v) for k, v in feature_families.items() if v}
    family_summary = (
        pd.DataFrame([(family, len(cols)) for family, cols in feature_families.items()], columns=["family", "feature_count"])
        .sort_values("feature_count", ascending=False)
        .reset_index(drop=True)
    )

    logger.info("Core features: %d, candidate families: %d", len(available), len(feature_families))
    return sorted(available), feature_families, family_summary


def discover_targets_from_config(config: Dict[str, Any]) -> List[str]:
    """Extract percentile-based target names from CONFIG."""

    to_process = config.get("targets", {}).get("to_process", {})
    if not isinstance(to_process, dict):
        return []
    discovered = [
        name
        for name, payload in to_process.items()
        if isinstance(payload, (list, tuple, set)) and len(payload) > 0
    ]
    return sorted(discovered)


def create_model_specs() -> Dict[str, Any]:
    """Construct the regression model dictionary used throughout the automation."""

    return {
        "ridge": Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=1.0))]),
        "lasso": Pipeline([("scaler", StandardScaler()), ("reg", Lasso(alpha=0.0005, max_iter=10000))]),
        "elasticnet": Pipeline([("scaler", StandardScaler()), ("reg", ElasticNet(alpha=0.0005, l1_ratio=0.5, max_iter=10000))]),
        "random_forest": RandomForestRegressor(n_estimators=200, max_depth=None, random_state=42, n_jobs=-1),
        "hist_gradient_boosting": HistGradientBoostingRegressor(max_depth=6, learning_rate=0.05, max_leaf_nodes=31, random_state=42),
        "lightgbm": lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=42,
        ),
        "xgboost": xgb.XGBRegressor(
            n_estimators=200,
            learning_rate=0.05,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            tree_method="hist",
            random_state=42,
            n_jobs=-1,
        ),
    }


def summarise_regression(y_true: pd.Series, y_pred: np.ndarray) -> Dict[str, float]:
    if len(y_true) == 0:
        return {"mae": np.nan, "rmse": np.nan, "r2": np.nan}
    mse = mean_squared_error(y_true, y_pred)
    try:
        r2 = r2_score(y_true, y_pred)
    except ValueError:
        r2 = np.nan
    return {
        "mae": mean_absolute_error(y_true, y_pred),
        "rmse": float(np.sqrt(mse)),
        "r2": r2,
    }


def evaluate_regression(X_train_df: pd.DataFrame, y_train: pd.Series, estimator: Any, cv_splits: int = 3) -> List[Dict[str, Any]]:
    if len(X_train_df) <= cv_splits:
        return []
    tscv = TimeSeriesSplit(n_splits=cv_splits)
    cv_results = []
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X_train_df), start=1):
        X_tr, X_va = X_train_df.iloc[train_idx], X_train_df.iloc[val_idx]
        y_tr, y_va = y_train.iloc[train_idx], y_train.iloc[val_idx]
        fitted = clone(estimator).fit(X_tr, y_tr)
        preds = fitted.predict(X_va)
        metrics = summarise_regression(y_va, preds)
        metrics["fold"] = fold
        cv_results.append(metrics)
    return cv_results


def evaluate_ridge_feature_set(
    feature_names: Sequence[str],
    label: str,
    data: DatasetSplits,
    model_specs: Dict[str, Any],
    *,
    cv_splits: int = 3,
    target_names: Optional[Sequence[str]] = None,
    include_validation: bool = True,
    include_holdout: bool = False,
) -> List[Dict[str, Any]]:
    feature_list = sorted(set(feature_names))
    if not feature_list:
        raise ValueError("Feature list is empty")
    missing = [f for f in feature_list if f not in data.features.columns]
    if missing:
        raise ValueError(f"Features not found in engineered set: {missing}")

    target_list = list(target_names) if target_names is not None else list(data.targets.columns)
    if not target_list:
        raise ValueError("No target names provided for evaluation")
    unavailable_targets = [t for t in target_list if t not in data.targets.columns]
    if unavailable_targets:
        raise ValueError(f"Targets not found in engineered set: {unavailable_targets}")

    train_len = data.train_len
    val_len = data.val_len

    X_train_sub = data.X_train[feature_list]
    X_val_sub = data.X_val[feature_list] if val_len else pd.DataFrame(columns=feature_list)
    X_test_sub = data.X_test[feature_list] if len(data.X_test) else pd.DataFrame(columns=feature_list)

    results: List[Dict[str, Any]] = []
    for target_name in target_list:
        target_series = data.targets[target_name].reindex(data.features.index)
        y_train_cont = target_series.iloc[:train_len]
        y_val_cont = target_series.iloc[train_len : train_len + val_len]
        y_test_cont = target_series.iloc[train_len + val_len :]

        cv_metrics = evaluate_regression(X_train_sub, y_train_cont, model_specs["ridge"], cv_splits=cv_splits)
        cv_df = pd.DataFrame(cv_metrics) if cv_metrics else pd.DataFrame([{k: np.nan for k in ["mae", "rmse", "r2"]}])
        cv_summary = cv_df.mean(numeric_only=True).to_dict()

        if include_validation and val_len:
            val_model = clone(model_specs["ridge"]).fit(X_train_sub, y_train_cont)
            val_preds = val_model.predict(X_val_sub)
            val_metrics = summarise_regression(y_val_cont, val_preds)
        else:
            val_metrics = {"mae": np.nan, "rmse": np.nan, "r2": np.nan}

        if include_holdout and len(X_test_sub):
            if include_validation and val_len:
                combined_X = pd.concat([X_train_sub, X_val_sub])
                combined_y = pd.concat([y_train_cont, y_val_cont])
            else:
                combined_X = X_train_sub
                combined_y = y_train_cont
            holdout_model = clone(model_specs["ridge"]).fit(combined_X, combined_y)
            test_preds = holdout_model.predict(X_test_sub)
            test_metrics = summarise_regression(y_test_cont, test_preds)
        else:
            test_metrics = {"mae": np.nan, "rmse": np.nan, "r2": np.nan}

        results.append(
            {
                "feature_set": label,
                "target": target_name,
                "feature_count": len(feature_list),
                "cv_mae": cv_summary.get("mae"),
                "cv_rmse": cv_summary.get("rmse"),
                "cv_r2": cv_summary.get("r2"),
                "val_mae": val_metrics.get("mae"),
                "val_rmse": val_metrics.get("rmse"),
                "val_r2": val_metrics.get("r2"),
                "test_mae": test_metrics.get("mae"),
                "test_rmse": test_metrics.get("rmse"),
                "test_r2": test_metrics.get("r2"),
            }
        )
    return results


@dataclass
class FamilySearchConfig:
    prioritize_metric: str = "cv_r2"
    min_metric_delta: float = 0.01
    max_iterations: int = 5
    subsets_per_family: int = 5
    subset_frac_range: Tuple[float, float] = (0.3, 0.8)
    random_state: int = 42
    allow_family_reuse: bool = True
    max_feature_cap: Optional[int] = None
    cv_splits: int = 3


def automated_family_search(
    base_features: Sequence[str],
    families: Dict[str, Sequence[str]],
    data: DatasetSplits,
    model_specs: Dict[str, Any],
    config: FamilySearchConfig,
    *,
    families_to_consider: Optional[Iterable[str]] = None,
    target_names: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    if not 0 < config.subset_frac_range[0] <= config.subset_frac_range[1] <= 1:
        raise ValueError("subset_frac_range must be within (0, 1] with min <= max")

    rng = random.Random(config.random_state)
    current_feature_set = set(base_features)
    baseline_label = "core_automation"

    baseline_selection_df = pd.DataFrame(
        evaluate_ridge_feature_set(
            current_feature_set,
            label=baseline_label,
            data=data,
            model_specs=model_specs,
            target_names=target_names,
            include_validation=True,
            include_holdout=False,
            cv_splits=config.cv_splits,
        )
    )
    current_metrics_df = baseline_selection_df.copy()
    current_label = baseline_label
    candidates_log: List[Dict[str, Any]] = []
    history_log: List[Dict[str, Any]] = []

    if families_to_consider is None:
        families_scope = {name: list(cols) for name, cols in families.items() if cols}
    else:
        scope_names = set(families_to_consider)
        families_scope = {name: list(families[name]) for name in scope_names if name in families and families[name]}

    for iteration in range(1, config.max_iterations + 1):
        if config.max_feature_cap and len(current_feature_set) >= config.max_feature_cap:
            break
        baseline_metrics = current_metrics_df.set_index("target")
        seen_feature_keys: set = set()
        iteration_candidates: List[Tuple[Dict[str, Any], pd.DataFrame]] = []
        for family_name, columns in families_scope.items():
            remaining_columns = [col for col in columns if col not in current_feature_set]
            if not remaining_columns:
                continue
            combos: List[Tuple[str, List[str]]] = [("full", list(remaining_columns))]
            for subset_idx in range(config.subsets_per_family):
                frac = rng.uniform(*config.subset_frac_range)
                subset_size = max(1, min(len(remaining_columns), int(round(len(remaining_columns) * frac))))
                subset_cols = rng.sample(remaining_columns, subset_size)
                combos.append((f"rand{subset_idx + 1}", subset_cols))
            for tag, subset_cols in combos:
                augmented_features = tuple(sorted(current_feature_set.union(subset_cols)))
                if config.max_feature_cap and len(augmented_features) > config.max_feature_cap:
                    continue
                if augmented_features in seen_feature_keys:
                    continue
                seen_feature_keys.add(augmented_features)
                candidate_label = f"iter{iteration}_{family_name}_{tag}"
                candidate_df = pd.DataFrame(
                    evaluate_ridge_feature_set(
                        augmented_features,
                        label=candidate_label,
                        data=data,
                        model_specs=model_specs,
                        target_names=target_names,
                        include_validation=True,
                        include_holdout=False,
                        cv_splits=config.cv_splits,
                    )
                )
                candidate_metrics = candidate_df.set_index("target")
                delta_series = candidate_metrics[config.prioritize_metric] - baseline_metrics[config.prioritize_metric]
                mean_delta = float(delta_series.mean())
                min_delta = float(delta_series.min())
                new_feature_names = sorted(set(subset_cols) - current_feature_set)
                summary_row: Dict[str, Any] = {
                    "iteration": iteration,
                    "family": family_name,
                    "tag": tag,
                    "subset_size": len(subset_cols),
                    "new_features_added": len(new_feature_names),
                    "total_features": len(augmented_features),
                    "mean_delta": mean_delta,
                    "min_delta": min_delta,
                    "candidate_label": candidate_label,
                    "feature_key": augmented_features,
                    "new_feature_names": new_feature_names,
                }
                for target_name in candidate_metrics.index:
                    baseline_target = baseline_metrics.loc[target_name]
                    candidate_target = candidate_metrics.loc[target_name]
                    summary_row[f"{target_name}_metric"] = float(candidate_target[config.prioritize_metric])
                    summary_row[f"{target_name}_delta"] = float(
                        candidate_target[config.prioritize_metric] - baseline_target[config.prioritize_metric]
                    )
                    summary_row[f"test_r2_{target_name}"] = np.nan
                    summary_row[f"test_r2_delta_{target_name}"] = np.nan
                iteration_candidates.append((summary_row, candidate_df))
        if not iteration_candidates:
            break
        iteration_candidates.sort(key=lambda x: (x[0]["mean_delta"], x[0]["min_delta"]), reverse=True)
        best_summary, best_df = iteration_candidates[0]
        for summary_row, _ in iteration_candidates:
            record = dict(summary_row)
            record["accepted"] = summary_row is best_summary
            candidates_log.append(record)
        if best_summary["mean_delta"] < config.min_metric_delta:
            break
        accepted_summary = dict(best_summary)
        accepted_summary["accepted"] = True
        history_log.append(accepted_summary)
        current_feature_set = set(accepted_summary["feature_key"])
        current_metrics_df = best_df
        current_label = accepted_summary["candidate_label"]
        if not config.allow_family_reuse:
            families_scope = {k: v for k, v in families_scope.items() if k != accepted_summary["family"]}
        if config.max_feature_cap and len(current_feature_set) >= config.max_feature_cap:
            break

    final_holdout_df = pd.DataFrame(
        evaluate_ridge_feature_set(
            current_feature_set,
            label=current_label,
            data=data,
            model_specs=model_specs,
            target_names=target_names,
            include_validation=True,
            include_holdout=True,
            cv_splits=config.cv_splits,
        )
    )

    return {
        "baseline_metrics": baseline_selection_df,
        "history": pd.DataFrame(history_log),
        "candidates": pd.DataFrame(candidates_log),
        "final_features": sorted(current_feature_set),
        "selection_metrics": current_metrics_df,
        "final_metrics": final_holdout_df,
        "final_label": current_label,
    }


def write_dataframe(df: Optional[pd.DataFrame], path: Path, description: str) -> None:
    if df is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    logger.info("Saved %s (%d rows) to %s", description, len(df), path)


def run_target_feature_pipeline(
    target_name: str,
    data: DatasetSplits,
    core_features: Sequence[str],
    feature_families: Dict[str, Sequence[str]],
    model_specs: Dict[str, Any],
    config: FamilySearchConfig,
    *,
    reruns: int,
    robust_threshold: int,
    output_directory: Path,
    families_in_scope: Optional[Sequence[str]],
    save_details: bool,
) -> Dict[str, Any]:
    output_directory.mkdir(parents=True, exist_ok=True)
    if target_name not in data.targets.columns:
        raise ValueError(f"Target {target_name} not available in engineered targets")

    logger.info("=== Target: %s ===", target_name)
    core_feature_set = set(core_features)

    def perform_run(label: str, seed: int, cfg: FamilySearchConfig) -> Dict[str, Any]:
        run_results = automated_family_search(
            base_features=core_features,
            families=feature_families,
            data=data,
            model_specs=model_specs,
            config=cfg,
            families_to_consider=families_in_scope,
            target_names=[target_name],
        )
        final_features = run_results["final_features"]
        selection_metrics = run_results["selection_metrics"].copy()
        holdout_metrics = run_results["final_metrics"].copy()
        selection_metrics["run_label"] = label
        selection_metrics["random_state"] = seed
        holdout_metrics["run_label"] = label
        holdout_metrics["random_state"] = seed
        automation_run_summaries.append(
            {
                "label": label,
                "random_state": seed,
                "feature_count": len(final_features),
                "new_feature_count": len(set(final_features) - core_feature_set),
                "final_features": final_features,
                "selection_metrics": selection_metrics,
                "final_metrics": holdout_metrics,
            }
        )
        return run_results

    automation_run_summaries: List[Dict[str, Any]] = []
    perform_run("latest", config.random_state, config)
    for idx in range(1, reruns + 1):
        seed = config.random_state + idx
        run_config = replace(config, random_state=seed)
        logger.info("Running rerun_%d with seed=%d", idx, seed)
        perform_run(f"rerun_{idx}", seed, run_config)

    run_level_summary = pd.DataFrame(
        [
            {
                "run_label": entry["label"],
                "random_state": entry["random_state"],
                "feature_count": entry["feature_count"],
                "new_feature_count": entry["new_feature_count"],
            }
            for entry in automation_run_summaries
        ]
    )
    logger.info("Run-level summary:\n%s", run_level_summary.to_string(index=False))

    selection_summary_df = (
        pd.concat([entry["selection_metrics"] for entry in automation_run_summaries], ignore_index=True)
        .sort_values(["target", "run_label"])
        .reset_index(drop=True)
    )
    metrics_summary_df = (
        pd.concat([entry["final_metrics"] for entry in automation_run_summaries], ignore_index=True)
        .sort_values(["target", "run_label"])
        .reset_index(drop=True)
    )

    metrics_columns = [
        "cv_mae",
        "cv_rmse",
        "cv_r2",
        "val_mae",
        "val_rmse",
        "val_r2",
        "test_mae",
        "test_rmse",
        "test_r2",
    ]
    baseline_metrics = automation_run_summaries[0]["final_metrics"].set_index("target")
    delta_frames = []
    for entry in automation_run_summaries[1:]:
        run_metrics = entry["final_metrics"].set_index("target")
        delta_df = run_metrics[metrics_columns] - baseline_metrics[metrics_columns]
        delta_df["run_label"] = entry["label"]
        delta_df["random_state"] = entry["random_state"]
        delta_frames.append(delta_df.reset_index())
    comparison_delta_df = pd.concat(delta_frames, ignore_index=True) if delta_frames else pd.DataFrame()

    feature_presence_records = [
        {"run_label": entry["label"], "feature": feature}
        for entry in automation_run_summaries
        for feature in entry["final_features"]
    ]
    feature_presence_df = (
        pd.DataFrame(feature_presence_records)
        .assign(value=1)
        .pivot_table(index="feature", columns="run_label", values="value", aggfunc="max", fill_value=0)
        .astype(int)
    )
    feature_presence_df["num_runs_present"] = feature_presence_df.sum(axis=1)
    feature_presence_df = feature_presence_df.sort_values("num_runs_present", ascending=False)

    baseline_features = set(automation_run_summaries[0]["final_features"])
    overlap_rows = []
    for entry in automation_run_summaries[1:]:
        run_features = set(entry["final_features"])
        overlap = len(baseline_features & run_features)
        union = len(baseline_features | run_features)
        overlap_rows.append(
            {
                "run_label": entry["label"],
                "overlap_with_latest": overlap,
                "union_with_latest": union,
                "jaccard_with_latest": overlap / union if union else np.nan,
            }
        )
    overlap_df = pd.DataFrame(overlap_rows)

    robust_auto = sorted(feature_presence_df.loc[feature_presence_df["num_runs_present"] >= robust_threshold].index)
    logger.info(
        "Robust features (threshold >= %d): %d", robust_threshold, len(robust_auto)
    )

    robust_presence_snapshot = feature_presence_df.loc[robust_auto].copy() if robust_auto else pd.DataFrame()
    robust_auto_metrics = pd.DataFrame(
        evaluate_ridge_feature_set(
            robust_auto,
            label="robust_auto",
            data=data,
            model_specs=model_specs,
            target_names=[target_name],
            include_validation=True,
            include_holdout=True,
            cv_splits=config.cv_splits,
        )
    ) if robust_auto else pd.DataFrame()

    y_train_target = data.targets[target_name].iloc[: len(data.X_train)]
    y_val_target = data.targets[target_name].iloc[len(data.X_train) : len(data.X_train) + len(data.X_val)]
    y_test_target = data.targets[target_name].iloc[len(data.X_train) + len(data.X_val) :]

    X_train_robust = data.X_train[robust_auto] if robust_auto else pd.DataFrame(columns=[])  # empty handled later
    X_val_robust = data.X_val[robust_auto] if robust_auto and len(data.X_val) else pd.DataFrame(columns=robust_auto)
    X_test_robust = data.X_test[robust_auto] if robust_auto and len(data.X_test) else pd.DataFrame(columns=robust_auto)

    model_dict = {
        "ridge": model_specs["ridge"],
        "lasso": model_specs["lasso"],
        "elasticnet": model_specs["elasticnet"],
        "hist_gradient_boosting": model_specs["hist_gradient_boosting"],
        "random_forest": model_specs["random_forest"],
        "lightgbm": model_specs["lightgbm"],
        "xgboost": model_specs["xgboost"],
    }
    try:
        from catboost import CatBoostRegressor as _CatBoostRegressor  # type: ignore

        model_dict["catboost"] = _CatBoostRegressor(
            iterations=500,
            depth=6,
            learning_rate=0.05,
            loss_function="RMSE",
            random_seed=42,
            rsm=0.8,
            subsample=0.8,
            l2_leaf_reg=3.0,
            allow_writing_files=False,
            verbose=False,
        )
        catboost_cls = _CatBoostRegressor
    except ImportError:
        catboost_cls = None

    robust_model_rows = []
    importance_rows: List[pd.DataFrame] = []

    if robust_auto:
        for model_name, estimator in model_dict.items():
            cv_metrics = evaluate_regression(X_train_robust, y_train_target, estimator, cv_splits=config.cv_splits)
            cv_df = pd.DataFrame(cv_metrics) if cv_metrics else pd.DataFrame([{k: np.nan for k in ["mae", "rmse", "r2"]}])
            cv_summary = cv_df.mean(numeric_only=True).to_dict()

            val_model = clone(estimator).fit(X_train_robust, y_train_target)
            val_preds = val_model.predict(X_val_robust) if len(X_val_robust) else np.array([])
            val_metrics = summarise_regression(y_val_target, val_preds) if len(X_val_robust) else {
                "mae": np.nan,
                "rmse": np.nan,
                "r2": np.nan,
            }

            if len(X_val_robust):
                combined_X = pd.concat([X_train_robust, X_val_robust])
                combined_y = pd.concat([y_train_target, y_val_target])
            else:
                combined_X = X_train_robust
                combined_y = y_train_target

            test_model = clone(estimator).fit(combined_X, combined_y)
            test_preds = test_model.predict(X_test_robust) if len(X_test_robust) else np.array([])
            test_metrics = summarise_regression(y_test_target, test_preds) if len(X_test_robust) else {
                "mae": np.nan,
                "rmse": np.nan,
                "r2": np.nan,
            }

            robust_model_rows.append(
                {
                    "target": target_name,
                    "model": model_name,
                    "cv_mae": cv_summary.get("mae"),
                    "cv_rmse": cv_summary.get("rmse"),
                    "cv_r2": cv_summary.get("r2"),
                    "val_mae": val_metrics.get("mae"),
                    "val_rmse": val_metrics.get("rmse"),
                    "val_r2": val_metrics.get("r2"),
                    "test_mae": test_metrics.get("mae"),
                    "test_rmse": test_metrics.get("rmse"),
                    "test_r2": test_metrics.get("r2"),
                }
            )

            base_estimator = test_model
            if isinstance(test_model, Pipeline):
                base_estimator = test_model.steps[-1][1]
            if hasattr(base_estimator, "coef_"):
                values = np.ravel(base_estimator.coef_)
                series = pd.Series(values, index=robust_auto)
            elif hasattr(base_estimator, "feature_importances_"):
                values = np.ravel(base_estimator.feature_importances_)
                series = pd.Series(values, index=robust_auto)
            elif catboost_cls is not None and isinstance(base_estimator, catboost_cls):
                values = base_estimator.get_feature_importance(type="FeatureImportance")
                series = pd.Series(values, index=robust_auto)
            else:
                series = None

            if series is not None:
                df_imp = series.reset_index()
                df_imp.columns = ["feature", "importance"]
                df_imp["abs_importance"] = df_imp["importance"].abs()
                df_imp["target"] = target_name
                df_imp["model"] = model_name
                importance_rows.append(df_imp)

    robust_model_eval = pd.DataFrame(robust_model_rows)
    if not robust_model_eval.empty:
        ridge_rows = robust_model_eval[robust_model_eval["model"] == "ridge"].set_index("target")
        if not ridge_rows.empty:
            ridge_baseline = ridge_rows[["cv_r2", "val_r2", "test_r2"]].rename(
                columns={
                    "cv_r2": "cv_r2_ridge",
                    "val_r2": "val_r2_ridge",
                    "test_r2": "test_r2_ridge",
                }
            )
            robust_model_eval = robust_model_eval.merge(
                ridge_baseline, left_on="target", right_index=True, how="left"
            )
            robust_model_eval["delta_val_r2_vs_ridge"] = (
                robust_model_eval["val_r2"] - robust_model_eval["val_r2_ridge"]
            )
            robust_model_eval["delta_test_r2_vs_ridge"] = (
                robust_model_eval["test_r2"] - robust_model_eval["test_r2_ridge"]
            )
        robust_model_eval = robust_model_eval.sort_values(["target", "val_r2"], ascending=[True, False]).reset_index(drop=True)
        model_best = (
            robust_model_eval.sort_values(["target", "val_r2"], ascending=[True, False])
            .groupby("target", as_index=False)
            .first()
        )
    else:
        model_best = pd.DataFrame()

    robust_model_importances = (
        pd.concat(importance_rows, ignore_index=True)
        .sort_values(["target", "model", "abs_importance"], ascending=[True, True, False])
        .groupby(["target", "model"])
        .head(20)
        .reset_index(drop=True)
        if importance_rows
        else pd.DataFrame()
    )

    csv_path = output_directory / f"robust_auto_{target_name}.csv"
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"feature": robust_auto}).to_csv(csv_path, index=False)
    logger.info("Robust feature list written to %s", csv_path)

    if save_details:
        detail_dir = output_directory / f"{target_name}_details"
        write_dataframe(run_level_summary, detail_dir / "run_level_summary.csv", "run-level summary")
        write_dataframe(selection_summary_df, detail_dir / "selection_metrics.csv", "selection metrics")
        write_dataframe(metrics_summary_df, detail_dir / "holdout_metrics.csv", "holdout metrics")
        if not comparison_delta_df.empty:
            write_dataframe(comparison_delta_df, detail_dir / "rerun_deltas.csv", "rerun deltas")
        write_dataframe(feature_presence_df.reset_index(), detail_dir / "feature_presence.csv", "feature presence")
        if not overlap_df.empty:
            write_dataframe(overlap_df, detail_dir / "overlap_vs_latest.csv", "overlap vs latest")
        if not robust_presence_snapshot.empty:
            write_dataframe(
                robust_presence_snapshot.reset_index(),
                detail_dir / "robust_presence_snapshot.csv",
                "robust presence snapshot",
            )
        if not robust_auto_metrics.empty:
            write_dataframe(robust_auto_metrics, detail_dir / "robust_auto_metrics.csv", "robust metrics")
        if not robust_model_eval.empty:
            write_dataframe(robust_model_eval, detail_dir / "robust_model_eval.csv", "robust model eval")
        if not model_best.empty:
            write_dataframe(model_best, detail_dir / "robust_model_best.csv", "best models")
        if not robust_model_importances.empty:
            write_dataframe(
                robust_model_importances,
                detail_dir / "robust_model_importances.csv",
                "model importances",
            )

    return {
        "target": target_name,
        "robust_feature_count": len(robust_auto),
        "csv_path": str(csv_path),
        "run_level_summary": run_level_summary,
        "selection_summary": selection_summary_df,
        "metrics_summary": metrics_summary_df,
        "comparison_delta": comparison_delta_df,
        "feature_presence": feature_presence_df,
        "overlap": overlap_df,
        "robust_features": robust_auto,
        "robust_metrics": robust_auto_metrics,
        "robust_model_eval": robust_model_eval,
        "robust_model_importances": robust_model_importances,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Automate robust feature generation across targets")
    parser.add_argument(
        "--targets",
        nargs="+",
        default=None,
        help="Target column names to process (default: discovered from CONFIG['targets']['to_process'])",
    )
    parser.add_argument(
        "--reruns",
        type=int,
        default=3,
        help="Number of additional reruns beyond the baseline (default: 3)",
    )
    parser.add_argument(
        "--robust-threshold",
        type=int,
        default=3,
        help="Minimum number of runs a feature must appear in to be considered robust (default: 3)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output/robust_feature_sets"),
        help="Directory to write robust feature CSVs and supporting artefacts (default: output/robust_feature_sets)",
    )
    parser.add_argument(
        "--families",
        nargs="+",
        help="Restrict automation to these feature family names (default: all families)",
    )
    parser.add_argument(
        "--max-iterations",
        type=int,
        default=20,
        help="Maximum number of family iterations per run (default: 20)",
    )
    parser.add_argument(
        "--subsets-per-family",
        type=int,
        default=25,
        help="Number of random subsets per family per iteration (default: 25)",
    )
    parser.add_argument(
        "--subset-frac-min",
        type=float,
        default=0.05,
        help="Minimum fraction of a family to sample when building random subsets (default: 0.05)",
    )
    parser.add_argument(
        "--subset-frac-max",
        type=float,
        default=1.0,
        help="Maximum fraction of a family to sample when building random subsets (default: 1.0)",
    )
    parser.add_argument(
        "--min-metric-delta",
        type=float,
        default=0.001,
        help="Minimum average improvement in the prioritized metric required to accept a candidate (default: 0.001)",
    )
    parser.add_argument(
        "--prioritize-metric",
        choices=["cv_r2", "cv_rmse", "cv_mae"],
        default="cv_r2",
        help="Metric to prioritize when comparing candidates (default: cv_r2)",
    )
    parser.add_argument(
        "--random-state",
        type=int,
        default=2025,
        help="Base random seed for the automation run (default: 2025)",
    )
    parser.add_argument(
        "--cv-splits",
        type=int,
        default=3,
        help="Number of TimeSeriesSplit folds used for CV evaluation (default: 3)",
    )
    parser.add_argument(
        "--max-feature-cap",
        type=int,
        help="Optional cap on total features allowed in the automation search",
    )
    parser.add_argument(
        "--no-family-reuse",
        action="store_true",
        help="Prevent reuse of a family after it has been accepted once",
    )
    parser.add_argument(
        "--skip-details",
        action="store_true",
        help="Skip writing detailed artefacts (only robust feature CSV will be written)",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        help="Optional path to write a JSON summary of results",
    )

    args = parser.parse_args()

    if args.reruns < 0:
        parser.error("--reruns must be >= 0")
    if args.robust_threshold < 1:
        parser.error("--robust-threshold must be >= 1")
    if not 0 < args.subset_frac_min <= args.subset_frac_max <= 1:
        parser.error("subset fractions must satisfy 0 < min <= max <= 1")
    if args.cv_splits < 2:
        parser.error("--cv-splits must be >= 2")
    return args


def main() -> None:
    args = parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
    logger.setLevel(logging.INFO)

    dataset = prepare_datasets(CONFIG)
    core_features, feature_families, family_summary = build_core_and_families(dataset.features)
    logger.info("Top feature families by size:\n%s", family_summary.head(15).to_string(index=False))

    model_specs = create_model_specs()
    families_in_scope = args.families
    if families_in_scope:
        missing_families = [name for name in families_in_scope if name not in feature_families]
        if missing_families:
            logger.warning("Requested families not found and will be ignored: %s", ", ".join(missing_families))
        families_in_scope = [name for name in families_in_scope if name in feature_families]
        if not families_in_scope:
            raise ValueError("No valid families remain after filtering")

    automation_config = FamilySearchConfig(
        prioritize_metric=args.prioritize_metric,
        min_metric_delta=args.min_metric_delta,
        max_iterations=args.max_iterations,
        subsets_per_family=args.subsets_per_family,
        subset_frac_range=(args.subset_frac_min, args.subset_frac_max),
        random_state=args.random_state,
        allow_family_reuse=not args.no_family_reuse,
        max_feature_cap=args.max_feature_cap,
        cv_splits=args.cv_splits,
    )

    targets_from_args = args.targets
    if targets_from_args is None:
        targets_from_args = discover_targets_from_config(CONFIG)
        if not targets_from_args:
            raise ValueError("No percentile targets found in CONFIG['targets']['to_process'] and none provided via --targets")
        logger.info(
            "Targets inferred from CONFIG['targets']['to_process']: %s",
            ", ".join(targets_from_args),
        )

    results = []
    for target_name in targets_from_args:
        if target_name not in dataset.targets.columns:
            logger.warning("Skipping %s; target not present in engineered DataFrame", target_name)
            continue
        result = run_target_feature_pipeline(
            target_name=target_name,
            data=dataset,
            core_features=core_features,
            feature_families=feature_families,
            model_specs=model_specs,
            config=automation_config,
            reruns=args.reruns,
            robust_threshold=args.robust_threshold,
            output_directory=args.output_dir,
            families_in_scope=families_in_scope,
            save_details=not args.skip_details,
        )
        results.append({"target": result["target"], "robust_feature_count": result["robust_feature_count"], "csv_path": result["csv_path"]})

    if not results:
        logger.warning("No targets were processed. Nothing to do.")
        return

    for item in results:
        logger.info("Target %s -> %d robust features (%s)", item["target"], item["robust_feature_count"], item["csv_path"])

    if args.summary_json:
        summary_path = args.summary_json
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        with summary_path.open("w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        logger.info("Summary JSON written to %s", summary_path)


if __name__ == "__main__":
    main()
