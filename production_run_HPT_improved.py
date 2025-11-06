# Standard Library Imports
import functools
import json
import time
import warnings
from pathlib import Path

import functools
import json
import os
import pickle
import time
import warnings
from pathlib import Path

import catboost as cb
import joblib
import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import xgboost as xgb
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_selection import RFECV
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from data_pipeline import load_data
from featureEngineer import FeatureEngineer
from ML_general_tools import *
from ML_general_tools import (
    calculate_weights,
    count_consecutive_nan_rows,
    optuna_objective_func_regression,
)
from ML_setup import CONFIG, paths, storage
from targetEngineer import ExpirationTargetEngineer
# --- Utility Functions ---
def debug_print(msg): print(f"\033[96m{msg}\033[0m")
def warn_print(msg): print(f"\033[93m{msg}\033[0m")
def error_print(msg): print(f"\033[91m{msg}\033[0m")

def get_percentiles(target):
    # Use CONFIG targets to_process if available
    from ML_setup import CONFIG
    to_process = CONFIG["targets"]["to_process"]
    if target in to_process:
        return to_process[target]


# --- Setup Output Paths ---
current_output_root_path = Path(CONFIG["output"]["directory"])
paths = {
    "root": current_output_root_path,
    "feature_selection": current_output_root_path / CONFIG["output"]["subdirectories"]["features"],
    "trained_models": current_output_root_path / CONFIG["output"]["subdirectories"]["models"],
    "hpt_studies": current_output_root_path / CONFIG["output"]["subdirectories"]["hpt"],
    "feature_cache": current_output_root_path / CONFIG["output"]["subdirectories"]["cache"]
}

for path_obj in paths.values():
    path_obj.mkdir(parents=True, exist_ok=True)

# --- Feature Subset Artifacts ---
PROJECT_ROOT = Path(__file__).resolve().parent
FEATURE_INSIGHTS_DIR = PROJECT_ROOT / "improved_versions1" / "feature_selection" / "insights"
FEATURE_SUBSET_LIST_DIR = FEATURE_INSIGHTS_DIR / "subset_feature_lists"
ROBUST_FEATURE_SETS_DIR = PROJECT_ROOT / "output" / "robust_feature_sets"
TARGET_FEATURE_LIST_CACHE: dict[str, tuple[list[str], Path | None]] = {}

# --- Load or Generate Data ---
features_path = paths["root"] / "features.pkl"
targets_path = paths["root"] / "targets.pkl"
combined_df_path = paths["root"] / "combined_df.pkl"

if all(p.exists() for p in [features_path, targets_path, combined_df_path]) and not CONFIG["data"]["force_refresh"]:
    print("Loading features, targets, and combined_df from cache...")
    features = pickle.load(open(features_path, "rb"))
    targets = pickle.load(open(targets_path, "rb"))
    combined_df = pickle.load(open(combined_df_path, "rb"))
else:
    print("Generating features and targets from scratch...")
    df = load_data(CONFIG["data"]["path"])

    feature_params = dict(CONFIG["features"]["params"])
    verbose = feature_params.pop("verbose", False)

    feature_generator = FeatureEngineer(
        **feature_params,
    )


    feature_generator.fit_transform(df)
    features = feature_generator._reference_features.copy()

    target_engineer = ExpirationTargetEngineer(**CONFIG["targets"]["params"])
    target_engineer.fit(features)
    targets = target_engineer.transform(features)
    combined_df = pd.concat([features, targets], axis=1)
    drop_cols = [col for col in ['o', 'h', 'l', 'c'] if col in features.columns]
    if drop_cols: features = features.drop(columns=drop_cols)
    pickle.dump(features, open(features_path, "wb"))
    pickle.dump(targets, open(targets_path, "wb"))
    pickle.dump(combined_df, open(combined_df_path, "wb"))

# --- Intelligent Data Cleaning Based on Actual Engineering Parameters ---
def calculate_intelligent_nan_boundaries(config, features_df=None, targets_df=None):
    """
    Calculate intelligent NaN cleaning boundaries based on actual feature and target engineering parameters.
    
    Returns:
        dict: Contains 'start_boundary_hours' and 'end_boundary_hours' for intelligent cleaning
    """
    
    # === FEATURE ENGINEERING BACKWARD LOOKBACK REQUIREMENTS ===
    feature_params = config["features"]["params"]
    
    # Get maximum window sizes from vol and vlm calculations
    max_vol_window = max(feature_params.get("vol_window_sizes", [0]))
    max_vlm_window = max(feature_params.get("vlm_window_sizes", [0]))
    
    print(f"Max volatility window: {max_vol_window} hours")
    print(f"Max volume window: {max_vlm_window} hours")
    
    # Calculate maximum rolling window requirement
    max_rolling_window_hours = max(max_vol_window, max_vlm_window)
    
    # Add buffer for additional feature engineering requirements
    # Include previous week cycle features if enabled
    prev_week_buffer = 0
    if feature_params.get("include_prev_week_cycle", False):
        # Assume 30 weeks as mentioned in the engineering code
        prev_week_buffer = 30 * 7 * 24  # 30 weeks in hours
        print(f"Previous week cycle buffer: {prev_week_buffer} hours ({prev_week_buffer // (7*24)} weeks)")
    
    # Calculate total backward lookback requirement
    total_backward_hours = max(max_rolling_window_hours, prev_week_buffer)
    
    # Add safety margin for robust feature calculation
    safety_multiplier = 1.5  # More intelligent than the 3x used in hard-coded version
    start_boundary_hours = int(total_backward_hours * safety_multiplier)
    
    print(f"Calculated start boundary: {start_boundary_hours} hours ({start_boundary_hours // (30*24):.1f} months)")
    
    # === TARGET ENGINEERING FORWARD-LOOKING REQUIREMENTS ===
    
    # Check for target configuration
    target_config = config.get("targets", {})
    
    # Look for time-to-expiry configuration
    time_to_expiry_col = config.get("hpt", {}).get("time_to_expiry_col", "time_to_exp1_hr")
    
    # Estimate forward-looking requirements based on model naming patterns
    # From the model names, we can see exp1, exp2, and various hour horizons (1h, 3h, 6h, 12h, 24h)
    max_forward_hours = 0
    
    # Check derived model configurations for forward-looking periods
    derived_models = config.get("features", {}).get("derived_probability_features", {}).get("models_to_use", {})

    forward_horizons = []
    for model_name, model_info in derived_models.items():
        if isinstance(model_info, dict):
            horizon_token = model_info.get("horizon")
            target_type_token = model_info.get("target_type", "")
        else:
            horizon_token = None
            target_type_token = model_name

        if horizon_token and horizon_token.endswith('h') and horizon_token[:-1].isdigit():
            forward_horizons.append(int(horizon_token[:-1]))
        elif "_1h_" in model_name:
            forward_horizons.append(1)
        elif "_3h_" in model_name:
            forward_horizons.append(3)
        elif "_6h_" in model_name:
            forward_horizons.append(6)
        elif "_12h_" in model_name:
            forward_horizons.append(12)
        elif "_24h_" in model_name:
            forward_horizons.append(24)
        elif "exp1" in target_type_token or "exp1" in model_name:
            forward_horizons.append(168)
        elif "exp2" in target_type_token or "exp2" in model_name:
            forward_horizons.append(336)
    
    if forward_horizons:
        max_forward_hours = max(forward_horizons)
        print(f"Maximum forward-looking requirement: {max_forward_hours} hours")
    else:
        # Conservative estimate if no models found
        max_forward_hours = 168  # 1 week
        print(f"Using conservative forward estimate: {max_forward_hours} hours")
    
    # Add safety margin for forward-looking requirements
    end_boundary_hours = int(max_forward_hours * 1.2)  # 20% safety margin
    
    print(f"Calculated end boundary: {end_boundary_hours} hours")
    
    return {
        'start_boundary_hours': start_boundary_hours,
        'end_boundary_hours': end_boundary_hours,
        'max_rolling_window_hours': max_rolling_window_hours,
        'max_forward_hours': max_forward_hours,
        'prev_week_buffer_hours': prev_week_buffer
    }

def apply_intelligent_nan_cleaning(df, boundaries_dict, datetime_col='datetime'):
    """
    Apply intelligent NaN cleaning based on calculated boundaries.
    
    Args:
        df: DataFrame to clean
        boundaries_dict: Result from calculate_intelligent_nan_boundaries
        datetime_col: Name of datetime column
    
    Returns:
        DataFrame: Cleaned data
    """
    original_length = len(df)
    
    # Calculate start and end indices
    start_rows_to_drop = boundaries_dict['start_boundary_hours']
    end_rows_to_drop = boundaries_dict['end_boundary_hours'] 
    
    # Apply cleaning
    if end_rows_to_drop > 0:
        cleaned_df = df.iloc[start_rows_to_drop:-end_rows_to_drop].copy()
    else:
        cleaned_df = df.iloc[start_rows_to_drop:].copy()
    
    cleaned_length = len(cleaned_df)
    dropped_start = start_rows_to_drop
    dropped_end = end_rows_to_drop
    
    print(f"\n=== INTELLIGENT NaN CLEANING RESULTS ===")
    print(f"Original data length: {original_length:,} rows")
    print(f"Dropped from start: {dropped_start:,} rows ({dropped_start/24:.1f} days)")
    print(f"Dropped from end: {dropped_end:,} rows ({dropped_end/24:.1f} days)")
    print(f"Final data length: {cleaned_length:,} rows")
    print(f"Data retention: {(cleaned_length/original_length)*100:.1f}%")
    
    if datetime_col in df.columns:
        print(f"Date range: {cleaned_df[datetime_col].min()} to {cleaned_df[datetime_col].max()}")
    elif hasattr(df.index, 'min'):  # DateTime index
        print(f"Date range: {cleaned_df.index.min()} to {cleaned_df.index.max()}")
    
    return cleaned_df

# Calculate intelligent boundaries
print("\n=== CALCULATING INTELLIGENT NaN CLEANING BOUNDARIES ===")
boundaries = calculate_intelligent_nan_boundaries(CONFIG)

print(f"\n=== BOUNDARY SUMMARY ===")
print(f"Start boundary: {boundaries['start_boundary_hours']:,} hours ({boundaries['start_boundary_hours']/(30*24):.1f} months)")
print(f"End boundary: {boundaries['end_boundary_hours']:,} hours ({boundaries['end_boundary_hours']/24:.1f} days)")
print(f"vs. Hard-coded: 4,320 hours (6 months) start, 11 rows end")

# Apply intelligent cleaning
combined_df_clean = apply_intelligent_nan_cleaning(combined_df, boundaries)

# --- Essential Data Checks ---
freq = pd.infer_freq(combined_df_clean.index)
print(f"Inferred frequency: {freq}")
expected_range = pd.date_range(combined_df_clean.index.min(), combined_df_clean.index.max(), freq=freq or 'H')
missing_timestamps = expected_range.difference(combined_df_clean.index)
if len(missing_timestamps) == 0:
    print("No missing timestamps. Index is consecutive.")
else:
    print(f"Missing {len(missing_timestamps)} timestamps.")

problem_cols = []
for col in combined_df_clean.columns:
    sample = combined_df_clean[col].dropna().head(100)
    for v in sample:
        if isinstance(v, (np.ndarray, list, tuple)):
            print(f"Column '{col}' contains non-scalar value: type={type(v)}, example={v}")
            problem_cols.append(col)
            break
if not problem_cols:
    print("All columns contain only scalar values.")

nan_diag_df = count_consecutive_nan_rows(combined_df_clean)
nan_cols = nan_diag_df[nan_diag_df['total_nans'] != 0]
print(nan_cols)

# --- Train/Val/Test Split ---
train_pct = CONFIG["splitting"]["train_pct"]
val_pct = CONFIG["splitting"]["val_pct"]

# Override for HPT - temporarily use validation split
if val_pct == 0:
    print("Overriding CONFIG splits to enable HPT...")
    train_pct = 0.99
    val_pct = 0.01
    print(f"Using HPT splits: train_pct={train_pct}, val_pct={val_pct}, test_pct={1-train_pct-val_pct}")

n_samples = len(combined_df_clean)
train_end_idx = int(n_samples * train_pct)
val_end_idx = train_end_idx + int(n_samples * val_pct)

features_clean = combined_df_clean[features.columns.intersection(combined_df_clean.columns)]
targets_clean = combined_df_clean[targets.columns.intersection(combined_df_clean.columns)]

X_train = features_clean.iloc[:train_end_idx]
X_val = features_clean.iloc[train_end_idx:val_end_idx]
X_test = features_clean.iloc[val_end_idx:]
y_train = targets_clean.iloc[:train_end_idx]
y_val = targets_clean.iloc[train_end_idx:val_end_idx]
y_test = targets_clean.iloc[val_end_idx:]

print(f"Split shapes: X_train: {X_train.shape}, X_val: {X_val.shape}, X_test: {X_test.shape}")
print(f"y_train: {y_train.shape}, y_val: {y_val.shape}, y_test: {y_test.shape}")

debug_issues = []  # Add this near the top

# --- Stage Definitions & Feature Selection Files ---
TARGETS_TO_PROCESS = CONFIG["targets"]["to_process"]
STAGES_CONFIG = CONFIG.get("stages", {})


def _load_feature_list(file_spec: str, default_dir: Path) -> tuple[list[str], Path]:
    resolved_path = Path(file_spec)
    if not resolved_path.is_absolute():
        resolved_path = default_dir / file_spec
    if not resolved_path.exists():
        raise FileNotFoundError(f"Feature list file not found: {resolved_path}")
    with resolved_path.open("r") as f:
        payload = json.load(f)
    features = payload.get("features", payload) if isinstance(payload, dict) else payload
    if isinstance(features, dict):
        features = list(features)
    if not isinstance(features, list):
        raise ValueError(f"Feature list in {resolved_path} must resolve to a list of column names.")
    return features, resolved_path


def _resolve_dir(path_str: str | None, default_dir: Path) -> Path:
    if not path_str:
        return default_dir
    candidate = Path(path_str)
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate


def _is_model_target(target_name: str) -> bool:
    value = TARGETS_TO_PROCESS.get(target_name)
    return isinstance(value, (list, tuple)) and len(value) > 0


def _resolve_stage_targets(stage_cfg: dict) -> list[str]:
    if not stage_cfg:
        return []
    explicit_targets = [t for t in stage_cfg.get("targets", []) if t in TARGETS_TO_PROCESS and _is_model_target(t)]
    prefixes = stage_cfg.get("target_prefixes", [])
    stage_targets: list[str] = []
    seen: set[str] = set()
    for target in explicit_targets:
        if target not in seen:
            stage_targets.append(target)
            seen.add(target)
    for target in TARGETS_TO_PROCESS:
        if target in seen or not _is_model_target(target):
            continue
        if any(target.startswith(prefix) for prefix in prefixes):
            stage_targets.append(target)
            seen.add(target)
    return stage_targets


def _load_target_specific_feature_list(target_name: str) -> tuple[list[str], Path | None]:
    if target_name in TARGET_FEATURE_LIST_CACHE:
        return TARGET_FEATURE_LIST_CACHE[target_name]

    if not ROBUST_FEATURE_SETS_DIR.exists():
        TARGET_FEATURE_LIST_CACHE[target_name] = ([], None)
        return TARGET_FEATURE_LIST_CACHE[target_name]

    candidate = ROBUST_FEATURE_SETS_DIR / f"robust_auto_{target_name}.csv"
    if candidate.exists():
        try:
            df = pd.read_csv(candidate)
        except Exception as exc:
            warn_print(
                f"[WARN] Failed to load target-specific feature list for '{target_name}' from {candidate}: {exc}"
            )
            TARGET_FEATURE_LIST_CACHE[target_name] = ([], None)
            return TARGET_FEATURE_LIST_CACHE[target_name]

        if df.empty or not df.columns.tolist():
            warn_print(
                f"[WARN] Target-specific feature list for '{target_name}' at {candidate} is empty."
            )
            TARGET_FEATURE_LIST_CACHE[target_name] = ([], None)
            return TARGET_FEATURE_LIST_CACHE[target_name]

        column_to_use = "feature" if "feature" in df.columns else df.columns[0]
        features = df[column_to_use].dropna().astype(str).tolist()
        features = [feat for feat in features if feat]
        TARGET_FEATURE_LIST_CACHE[target_name] = (features, candidate)
        print(
            f"[INFO] Target-specific feature list for '{target_name}' loaded from {candidate} "
            f"({len(features)} features)."
        )
        return TARGET_FEATURE_LIST_CACHE[target_name]

    TARGET_FEATURE_LIST_CACHE[target_name] = ([], None)
    return TARGET_FEATURE_LIST_CACHE[target_name]


def _infer_family(target_name: str, stage_cfg: dict) -> str:
    depth = stage_cfg.get("family_depth", 2)
    parts = target_name.split("_")
    if depth <= 0:
        depth = 1
    depth = min(depth, len(parts))
    return "_".join(parts[:depth]) if parts else target_name


def _load_feature_map(feature_map: dict[str, str], stage_cfg: dict, stage_label: str) -> tuple[dict[str, list[str]], dict[str, Path]]:
    if not feature_map:
        return {}, {}
    lists_dir = _resolve_dir(stage_cfg.get("feature_lists_dir"), FEATURE_SUBSET_LIST_DIR)
    feature_lists: dict[str, list[str]] = {}
    feature_sources: dict[str, Path] = {}
    for family, file_spec in feature_map.items():
        features, resolved_path = _load_feature_list(file_spec, lists_dir)
        feature_lists[family] = features
        feature_sources[family] = resolved_path
        print(
            f"[INFO] {stage_label} feature list for '{family}' loaded from {resolved_path} "
            f"({len(features)} features)."
        )
    return feature_lists, feature_sources


def _load_feature_file_from_stage(stage_cfg: dict, stage_label: str) -> tuple[list[str], Path | None]:
    feature_file = stage_cfg.get("feature_file")
    if not feature_file:
        return [], None
    base_dir = _resolve_dir(stage_cfg.get("feature_file_dir"), paths["feature_selection"])
    try:
        features, resolved_path = _load_feature_list(feature_file, base_dir)
        print(
            f"[INFO] {stage_label} feature list loaded from {resolved_path} "
            f"({len(features)} features)."
        )
        return features, resolved_path
    except FileNotFoundError:
        warn_print(
            f"[WARN] {stage_label} feature file '{feature_file}' not found in {base_dir}. "
            "Falling back to all available features."
        )
        return list(features_clean.columns), None


stage1_cfg = STAGES_CONFIG.get("stage1", {})
stage2_cfg = STAGES_CONFIG.get("stage2", {})
stage3_cfg = STAGES_CONFIG.get("stage3", {})

stage1_targets = _resolve_stage_targets(stage1_cfg)
stage2_targets = _resolve_stage_targets(stage2_cfg)
stage3_targets = _resolve_stage_targets(stage3_cfg)

stage1_feature_lists, stage1_feature_sources = _load_feature_map(stage1_cfg.get("feature_lists", {}), stage1_cfg, "Stage 1")
stage1_feature_list, stage1_feature_file_source = ([], None)
if not stage1_feature_lists:
    stage1_feature_list, stage1_feature_file_source = _load_feature_file_from_stage(stage1_cfg, "Stage 1")
if not stage1_feature_lists and not stage1_feature_list:
    stage1_feature_list = list(features_clean.columns)
    stage1_feature_file_source = None
    print(f"[INFO] Stage 1 using all available features ({len(stage1_feature_list)}).")

stage2_feature_lists, stage2_feature_sources = _load_feature_map(stage2_cfg.get("feature_lists", {}), stage2_cfg, "Stage 2")
stage2_feature_list, stage2_feature_file_source = ([], None)
if not stage2_feature_lists:
    stage2_feature_list, stage2_feature_file_source = _load_feature_file_from_stage(stage2_cfg, "Stage 2")
if not stage2_feature_lists and not stage2_feature_list:
    stage2_feature_list = list(features_clean.columns)
    stage2_feature_file_source = None
    print(f"[INFO] Stage 2 using all available features ({len(stage2_feature_list)}).")

stage3_feature_lists, stage3_feature_sources = _load_feature_map(stage3_cfg.get("feature_lists", {}), stage3_cfg, "Stage 3")
stage3_feature_list, stage3_feature_file_source = ([], None)
if not stage3_feature_lists:
    stage3_feature_list, stage3_feature_file_source = _load_feature_file_from_stage(stage3_cfg, "Stage 3")
if not stage3_feature_lists and not stage3_feature_list:
    stage3_feature_list = list(features_clean.columns)
    stage3_feature_file_source = None
    print(f"[INFO] Stage 3 using all available features ({len(stage3_feature_list)}).")

# --- Weighted Loss Config ---
stage_weighted_loss = {1: False, 2: False, 3: False}  # Set True to enable weighted loss per stage
weight_method = "linear"
max_weight = 5

# --- Model Training Functions ---
def run_hpt_for_target(target, percentile, X_train, y_train, X_val, y_val, p_suffix, stage, model_params, paths, use_weighted_loss):
    import optuna

    # Check if we have validation data for HPT
    if len(X_val) == 0 or len(y_val) == 0:
        warn_print(f"No validation data available for HPT on {target}_{p_suffix}. Training with pre-configured parameters.")
        return run_direct_training(target, percentile, X_train, y_train, p_suffix, model_params)

    # Optionally calculate sample weights
    sample_weights_train = None
    sample_weights_val = None
    if use_weighted_loss:
        # Example: Use a column 'time_to_expiry' if available
        if "time_to_expiry" in X_train.columns:
            sample_weights_train = calculate_weights(X_train["time_to_expiry"], method=weight_method, max_weight=max_weight)
        if "time_to_expiry" in X_val.columns:
            sample_weights_val = calculate_weights(X_val["time_to_expiry"], method=weight_method, max_weight=max_weight)

    # Optuna objective
    def objective(trial):
        return optuna_objective_func_regression(
            trial,
            X_train, y_train, X_val, y_val,
            None,  # time_to_expiry_val_series (optional)
            "catboost",
            model_params,
            early_stopping_rounds_config=50,
            hpt_use_weighted_loss_config=use_weighted_loss,
            hpt_weight_method_config=weight_method,
            hpt_weight_max_multiplier_config=max_weight,
            optimization_metric='mae'
        )

    study_name = f"catboost_{target}_{p_suffix}_stage{stage}_hpt"
    storage_path = paths["hpt_studies"] / f"{study_name}.db"
    storage_url = f"sqlite:///{storage_path}"
    study = optuna.create_study(
        study_name=study_name,
        storage=storage_url,
        direction="minimize",
        load_if_exists=True
    )
    study.optimize(objective, n_trials=50, show_progress_bar=True)
    best_params = study.best_trial.params
    final_params = model_params.copy()
    final_params.update(best_params)
    final_params['loss_function'] = f'Quantile:alpha={percentile}'
    final_params['iterations'] = final_params.get('iterations', 2000)
    final_params['verbose'] = 0

    # Train final model with sample weights if available
    model = cb.CatBoostRegressor(**final_params)
    fit_kwargs = {
        "X": X_train, "y": y_train,
        "eval_set": (X_val, y_val),
        "early_stopping_rounds": 50,
        "verbose": 100
    }
    if sample_weights_train is not None:
        fit_kwargs["sample_weight"] = sample_weights_train
    if sample_weights_val is not None:
        fit_kwargs["sample_weight_eval_set"] = [sample_weights_val]
    model.fit(**fit_kwargs)

    preds = model.predict(X_val)
    from sklearn.metrics import mean_absolute_error, mean_squared_error
    mae = mean_absolute_error(y_val, preds)
    rmse = np.sqrt(mean_squared_error(y_val, preds))

    return {
        "model": model,
        "mae": mae,
        "rmse": rmse,
        "target": target,
        "p_suffix": p_suffix,
        "features": list(X_train.columns)
    }

def run_baseline_for_target(target, percentile, X_train, y_train, X_val, y_val, model_params):
    # Skip baseline if no validation data
    if len(X_val) == 0 or len(y_val) == 0:
        return {"mae": None, "rmse": None, "preds": None}
    
    q = percentile
    baseline_pred = np.full_like(y_val, np.nanquantile(y_train, q), dtype=float)
    mae = mean_absolute_error(y_val, baseline_pred)
    rmse = np.sqrt(mean_squared_error(y_val, baseline_pred))
    return {"mae": mae, "rmse": rmse, "preds": baseline_pred}

def run_direct_training(target, percentile, X_train, y_train, p_suffix, model_params):
    """
    Train model directly with pre-configured parameters (no HPT).
    Used when validation data is not available or HPT is disabled.
    """
    final_params = model_params.copy()
    final_params['loss_function'] = f'Quantile:alpha={percentile}'
    final_params['iterations'] = final_params.get('iterations', 2000)
    final_params['verbose'] = 0

    # Train model on all training data
    model = cb.CatBoostRegressor(**final_params)
    model.fit(X_train, y_train, verbose=False)

    print(f"Trained {target}_{p_suffix} with pre-configured parameters (no validation)")
    
    return {
        "model": model,
        "mae": None,  # No validation data to calculate MAE
        "rmse": None,  # No validation data to calculate RMSE
        "target": target,
        "p_suffix": p_suffix,
        "features": list(X_train.columns)
    }

def summarize_results(baseline_results, hpt_results, stage_name):
    import pandas as pd
    if not hpt_results:
        return f"No HPT results for {stage_name}"
    df = pd.DataFrame([
        {
            "target": hpt["target"],
            "p_suffix": hpt["p_suffix"],
            "HPT_MAE": hpt["mae"],
            "HPT_RMSE": hpt["rmse"],
        }
        for hpt in hpt_results
    ])
    if baseline_results:
        df_baseline = pd.DataFrame(baseline_results)
        df = df.merge(
            df_baseline[["target", "p_suffix", "mae", "rmse"]],
            on=["target", "p_suffix"],
            how="left",
            suffixes=("", "_baseline")
        )
        df.rename(columns={"mae": "Baseline_MAE", "rmse": "Baseline_RMSE"}, inplace=True)
        df["MAE_Improvement_%"] = 100 * (df["Baseline_MAE"] - df["HPT_MAE"]) / df["Baseline_MAE"]
        df["RMSE_Improvement_%"] = 100 * (df["Baseline_RMSE"] - df["HPT_RMSE"]) / df["Baseline_RMSE"]
    return df

# --- Stage 1 ---
stage1_models, stage1_baseline_results, stage1_hpt_results, stage1_preds_val = {}, [], [], {}
stage1_target_feature_registry: dict[str, tuple[list[str], Path | None]] = {}
stage1_missing_feature_warnings_logged: set[str] = set()
for target in stage1_targets:
    percentiles = get_percentiles(target)
    preds_val_dict = {}
    family = _infer_family(target, stage1_cfg)
    target_specific_features, target_specific_source = _load_target_specific_feature_list(target)
    feature_source: Path | None = None
    if target_specific_features:
        selected_list = target_specific_features
        feature_source = target_specific_source
    elif stage1_feature_lists:
        selected_list = stage1_feature_lists.get(family)
        feature_source = stage1_feature_sources.get(family)
        if selected_list is None:
            warn_print(
                f"[WARN] No Stage 1 feature list configured for family '{family}'. "
                "Falling back to global Stage 1 feature list."
            )
            selected_list = stage1_feature_list if stage1_feature_list else list(X_train.columns)
            feature_source = stage1_feature_file_source
    else:
        selected_list = stage1_feature_list if stage1_feature_list else list(X_train.columns)
        feature_source = stage1_feature_file_source

    if not selected_list:
        selected_list = list(X_train.columns)

    stage1_target_feature_registry[target] = (selected_list, feature_source)

    for percentile in percentiles:
        p_suffix = f"p{int(round(percentile*100)):02d}"
        features_this = [col for col in selected_list if col in X_train.columns]
        missing_features = [col for col in selected_list if col not in X_train.columns]
        if missing_features and feature_source and target not in stage1_missing_feature_warnings_logged:
            preview = ", ".join(missing_features[:10])
            source_label = feature_source.name if isinstance(feature_source, Path) else str(feature_source)
            warn_print(
                f"[WARN] {len(missing_features)} Stage 1 features from {source_label} "
                f"missing in training data for {target}_{p_suffix}: {preview}"
                + ("..." if len(missing_features) > 10 else "")
            )
            stage1_missing_feature_warnings_logged.add(target)
        if not features_this:
            error_print(f"[ERROR] No features selected for {target}_{p_suffix} in Stage 1. Skipping this model.")
            continue
        X_train_fs = X_train[features_this]
        X_val_fs = X_val[features_this]
        y_train_target = y_train[target]
        y_val_target = y_val[target]
        baseline = run_baseline_for_target(target, percentile, X_train_fs, y_train_target, X_val_fs, y_val_target, CONFIG["model"]["params"]["catboost"])
        stage1_baseline_results.append({
            "target": target, "percentile": percentile, "p_suffix": p_suffix,
            "mae": baseline["mae"], "rmse": baseline["rmse"]
        })
        hpt = run_hpt_for_target(target, percentile, X_train_fs, y_train_target, X_val_fs, y_val_target, p_suffix, 1, CONFIG["model"]["params"]["catboost"], paths, stage_weighted_loss[1])
        stage1_models[f"{target}_{p_suffix}"] = hpt["model"]
        stage1_hpt_results.append(hpt)
        preds_val_dict[p_suffix] = hpt["model"].predict(X_val_fs)
    stage1_preds_val[target] = preds_val_dict

# --- Stage 2 ---
print("\n[INFO] Generating derived features from Stage 1 models for Stage 2...")
derived_train_1 = pd.DataFrame(index=X_train.index)
derived_val_1 = pd.DataFrame(index=X_val.index)
for target in stage1_targets:
    percentiles = get_percentiles(target)
    for percentile in percentiles:
        p_suffix = f"p{int(round(percentile*100)):02d}"
        model_key = f"{target}_{p_suffix}"
        if model_key not in stage1_models:
            warn_print(
                f"[WARN] Stage 1 model '{model_key}' not available when generating derived features. Skipping."
            )
            continue
        model = stage1_models[model_key]
        derived_train_1[model_key] = model.predict(X_train)
        derived_val_1[model_key] = model.predict(X_val)
print(f"[INFO] Derived features for Stage 2: {list(derived_train_1.columns)}")

stage2_train_full = pd.concat([X_train, derived_train_1], axis=1)
stage2_val_full = pd.concat([X_val, derived_val_1], axis=1)
stage2_available_columns = set(stage2_train_full.columns)

stage2_models, stage2_baseline_results, stage2_hpt_results, stage2_preds_val = {}, [], [], {}
for target in stage2_targets:
    percentiles = get_percentiles(target)
    preds_val_dict = {}
    family = _infer_family(target, stage2_cfg)
    if stage2_feature_lists:
        selected_list = stage2_feature_lists.get(family)
        feature_source = stage2_feature_sources.get(family)
        if selected_list is None:
            warn_print(
                f"[WARN] No Stage 2 feature list configured for family '{family}'. "
                "Falling back to global Stage 2 feature list."
            )
            selected_list = stage2_feature_list
            feature_source = stage2_feature_file_source
    else:
        selected_list = stage2_feature_list
        feature_source = stage2_feature_file_source
    for percentile in percentiles:
        p_suffix = f"p{int(round(percentile*100)):02d}"
        available_columns = stage2_available_columns
        source_list = selected_list if selected_list else list(available_columns)
        features_this = [col for col in source_list if col in available_columns]
        missing_features = [col for col in (selected_list or []) if col not in available_columns]
        if missing_features and feature_source:
            preview = ", ".join(missing_features[:10])
            warn_print(
                f"[WARN] {len(missing_features)} Stage 2 features from {feature_source.name if isinstance(feature_source, Path) else feature_source} "
                f"missing in training data for {target}_{p_suffix}: {preview}"
                + ("..." if len(missing_features) > 10 else "")
            )
        if not features_this:
            error_print(f"[ERROR] No features selected for {target}_{p_suffix} in Stage 2. Skipping this model.")
            continue
        X_train_fs = stage2_train_full[features_this]
        X_val_fs = stage2_val_full[features_this]
        y_train_target = y_train[target]
        y_val_target = y_val[target]
        baseline = run_baseline_for_target(target, percentile, X_train_fs, y_train_target, X_val_fs, y_val_target, CONFIG["model"]["params"]["catboost"])
        stage2_baseline_results.append({
            "target": target, "percentile": percentile, "p_suffix": p_suffix,
            "mae": baseline["mae"], "rmse": baseline["rmse"]
        })
        hpt = run_hpt_for_target(target, percentile, X_train_fs, y_train_target, X_val_fs, y_val_target, p_suffix, 2, CONFIG["model"]["params"]["catboost"], paths, stage_weighted_loss[2])
        stage2_models[f"{target}_{p_suffix}"] = hpt["model"]
        stage2_hpt_results.append(hpt)
        preds_val_dict[p_suffix] = hpt["model"].predict(X_val_fs)
    stage2_preds_val[target] = preds_val_dict

# --- Stage 3 ---
print("\n[INFO] Generating derived features from Stage 2 models for Stage 3...")
derived_train_2 = pd.DataFrame(index=X_train.index)
derived_val_2 = pd.DataFrame(index=X_val.index)
X_train_stage2 = stage2_train_full
X_val_stage2 = stage2_val_full
for target in stage2_targets:
    percentiles = get_percentiles(target)
    for percentile in percentiles:
        p_suffix = f"p{int(round(percentile*100)):02d}"
        model_key = f"{target}_{p_suffix}"
        if model_key not in stage2_models:
            error_print(f"[ERROR] Model {model_key} not found in Stage 2. Skipping derived feature.")
            continue
        model = stage2_models[model_key]
        derived_train_2[model_key] = model.predict(X_train_stage2)
        derived_val_2[model_key] = model.predict(X_val_stage2)
print(f"[INFO] Derived features for Stage 3: {list(derived_train_2.columns)}")

stage3_train_full = pd.concat([X_train, derived_train_1, derived_train_2], axis=1)
stage3_val_full = pd.concat([X_val, derived_val_1, derived_val_2], axis=1)
stage3_available_columns = set(stage3_train_full.columns)

stage3_models, stage3_baseline_results, stage3_hpt_results, stage3_preds_val = {}, [], [], {}
for target in stage3_targets:
    percentiles = get_percentiles(target)
    preds_val_dict = {}
    family = _infer_family(target, stage3_cfg)
    if stage3_feature_lists:
        selected_list = stage3_feature_lists.get(family)
        feature_source = stage3_feature_sources.get(family)
        if selected_list is None:
            warn_print(
                f"[WARN] No Stage 3 feature list configured for family '{family}'. "
                "Falling back to global Stage 3 feature list."
            )
            selected_list = stage3_feature_list
            feature_source = stage3_feature_file_source
    else:
        selected_list = stage3_feature_list
        feature_source = stage3_feature_file_source
    for percentile in percentiles:
        p_suffix = f"p{int(round(percentile*100)):02d}"
        source_list = selected_list if selected_list else list(stage3_available_columns)
        features_this = [col for col in source_list if col in stage3_available_columns]
        missing_features = [col for col in (selected_list or []) if col not in stage3_available_columns]
        if missing_features and feature_source:
            preview = ", ".join(missing_features[:10])
            warn_print(
                f"[WARN] {len(missing_features)} Stage 3 features from {feature_source.name if isinstance(feature_source, Path) else feature_source} "
                f"missing in training data for {target}_{p_suffix}: {preview}"
                + ("..." if len(missing_features) > 10 else "")
            )
        if not features_this:
            error_print(f"[ERROR] No features selected for {target}_{p_suffix} in Stage 3. Skipping this model.")
            continue
        X_train_fs = stage3_train_full[features_this]
        X_val_fs = stage3_val_full[features_this]
        y_train_target = y_train[target]
        y_val_target = y_val[target]
        baseline = run_baseline_for_target(target, percentile, X_train_fs, y_train_target, X_val_fs, y_val_target, CONFIG["model"]["params"]["catboost"])
        stage3_baseline_results.append({
            "target": target, "percentile": percentile, "p_suffix": p_suffix,
            "mae": baseline["mae"], "rmse": baseline["rmse"]
        })
        hpt = run_hpt_for_target(target, percentile, X_train_fs, y_train_target, X_val_fs, y_val_target, p_suffix, 3, CONFIG["model"]["params"]["catboost"], paths, stage_weighted_loss[3])
        stage3_models[f"{target}_{p_suffix}"] = hpt["model"]
        stage3_hpt_results.append(hpt)
        preds_val_dict[p_suffix] = hpt["model"].predict(X_val_fs)
    stage3_preds_val[target] = preds_val_dict

# --- Save Model Bundles ---
def save_model_bundles(stage_models, stage_hpt_results, stage_num):
    for hpt in stage_hpt_results:
        key = f"{hpt['target']}_{hpt['p_suffix']}"
        model = hpt["model"]
        features = hpt["features"]
        bundle = {"model": model, "features": features}
        model_filename = f"catboost_{hpt['target']}_{hpt['p_suffix']}_stage{stage_num}_hpt_bundle.pkl"
        model_save_path = paths["trained_models"] / model_filename
        joblib.dump(bundle, model_save_path)
        debug_print(f"Saved model bundle: {model_save_path}")

save_model_bundles(stage1_models, stage1_hpt_results, 1)
save_model_bundles(stage2_models, stage2_hpt_results, 2)
save_model_bundles(stage3_models, stage3_hpt_results, 3)

# --- Print Summaries ---
print("\n=== Stage 1 HPT Summary ===")
print(summarize_results(stage1_baseline_results, stage1_hpt_results, "Stage 1"))
print("\n=== Stage 2 HPT Summary ===")
print(summarize_results(stage2_baseline_results, stage2_hpt_results, "Stage 2"))
print("\n=== Stage 3 HPT Summary ===")
print(summarize_results(stage3_baseline_results, stage3_hpt_results, "Stage 3"))

# --- Debugging Summary ---
print("\n\033[95m=== MODEL TRAINING DEBUGGING SUMMARY ===\033[0m")
if debug_issues:
    for issue in debug_issues:
        error_print(f"- {issue}")
else:
    debug_print("No major issues detected in model training pipeline.")

print("Stage feature configuration summary:")
stage1_available_columns = set(X_train.columns)
if stage1_target_feature_registry:
    for target, (features, source) in sorted(stage1_target_feature_registry.items()):
        intersection = [col for col in features if col in stage1_available_columns]
        source_name = source.name if isinstance(source, Path) else str(source) if source else "target-specific list"
        print(
            f"  Stage 1::{target}: {len(features)} features from {source_name} "
            f"({len(intersection)} present in training data)."
        )
if stage1_feature_lists:
    for family, features in stage1_feature_lists.items():
        source = stage1_feature_sources.get(family)
        intersection = [col for col in features if col in stage1_available_columns]
        source_name = source.name if isinstance(source, Path) else str(source)
        print(
            f"  Stage 1::{family}: {len(features)} features from {source_name} "
            f"({len(intersection)} present in training data)."
        )
elif stage1_feature_list:
    present = [col for col in stage1_feature_list if col in stage1_available_columns]
    source_name = (
        stage1_feature_file_source.name if isinstance(stage1_feature_file_source, Path)
        else str(stage1_feature_file_source)
        if stage1_feature_file_source else "all features"
    )
    print(
        f"  Stage 1: {len(stage1_feature_list)} features from {source_name} "
        f"({len(present)} present)."
    )
else:
    print(f"  Stage 1: using all available features ({len(stage1_available_columns)}).")

if stage2_feature_lists:
    for family, features in stage2_feature_lists.items():
        source = stage2_feature_sources.get(family)
        intersection = [col for col in features if col in stage2_available_columns]
        source_name = source.name if isinstance(source, Path) else str(source)
        print(
            f"  Stage 2::{family}: {len(features)} features from {source_name} "
            f"({len(intersection)} present in training data)."
        )
elif stage2_feature_list:
    present = [col for col in stage2_feature_list if col in stage2_available_columns]
    source_name = (
        stage2_feature_file_source.name if isinstance(stage2_feature_file_source, Path)
        else str(stage2_feature_file_source)
        if stage2_feature_file_source else "all features"
    )
    print(
        f"  Stage 2: {len(stage2_feature_list)} features from {source_name} "
        f"({len(present)} present)."
    )
else:
    print(f"  Stage 2: using all available features ({len(stage2_available_columns)}).")

if stage3_feature_lists:
    for family, features in stage3_feature_lists.items():
        source = stage3_feature_sources.get(family)
        intersection = [col for col in features if col in stage3_available_columns]
        source_name = source.name if isinstance(source, Path) else str(source)
        print(
            f"  Stage 3::{family}: {len(features)} features from {source_name} "
            f"({len(intersection)} present in training data)."
        )
elif stage3_feature_list:
    present = [col for col in stage3_feature_list if col in stage3_available_columns]
    source_name = (
        stage3_feature_file_source.name if isinstance(stage3_feature_file_source, Path)
        else str(stage3_feature_file_source)
        if stage3_feature_file_source else "all features"
    )
    print(
        f"  Stage 3: {len(stage3_feature_list)} features from {source_name} "
        f"({len(present)} present)."
    )
else:
    print(f"  Stage 3: using all available features ({len(stage3_available_columns)}).")