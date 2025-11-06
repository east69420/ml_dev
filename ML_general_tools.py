# ...existing code...
import os
import math
import time
import json
import pickle
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

import joblib
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from tqdm.auto import tqdm

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
# Scikit-learn
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    roc_curve, roc_auc_score, average_precision_score, f1_score,
    precision_recall_curve, classification_report, confusion_matrix,
    PrecisionRecallDisplay, RocCurveDisplay
)
from sklearn.model_selection import TimeSeriesSplit
from sklearn.feature_selection import RFECV

# ML libraries
import lightgbm as lgb
import xgboost as xgb
import catboost as cb

# Imbalanced-learn
#import imblearn

# Optuna
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

def safe_open_write(filepath, mode='wb'):
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    return open(filepath, mode)

def get_features_cache_filename(config, df):
    """Generate a unique cache filename based on config and data"""
    # Create a hash of the relevant configuration and data
    hash_input = (
        str(config["features"]["params"]) +  # Updated to match new config structure
        str(config["data"]["slice_start"]) + 
        str(config["data"]["slice_end"]) + 
        str(df.iloc[0].name) +  # First timestamp
        str(df.iloc[-1].name)   # Last timestamp
    )
    hash_digest = hashlib.md5(hash_input.encode()).hexdigest()
    return f"cached_features_{hash_digest}.pkl"


def calculate_scale_pos_weight_for_estimator(y_series):
    if y_series.nunique() != 2: return None # Only for binary
    counts = np.bincount(y_series.astype(int))
    if len(counts) < 2: return None
    neg_count, pos_count = counts[0], counts[1]
    if pos_count == 0: return None
    return neg_count / pos_count


def perform_rfecv(X_train_rfecv, y_train_single_rfecv, target_name, fs_config, available_features):
    """
    Performs RFECV with a progress bar using tqdm.

    Args:
        X_train_rfecv (pd.DataFrame): Training features.
        y_train_single_rfecv (pd.Series): Training target for a single target.
        target_name (str): Name of the target.
        fs_config (dict): Feature selection config.
        available_features (list): List of available feature names.

    Returns:
        selector_rfecv: Fitted RFECV selector.
        feature_importances_df: DataFrame with feature importances and selection info.
    """
    print(f"--- Running RFECV for Target: {target_name} ---")
    start_time = time.time()

    # --- Config checks ---
    required_sections = ['rfecv_settings', 'estimator_params']
    for section in required_sections:
        if section not in fs_config:
            raise ValueError(f"Missing required config section: '{section}' in fs_config for RFECV")

    rfecv_settings = fs_config['rfecv_settings']
    base_estimator_params = fs_config['estimator_params'].copy()

    required_rfecv_params = ['n_cv_splits', 'scoring_metric', 'step', 'min_features']
    for param in required_rfecv_params:
        if param not in rfecv_settings:
            raise ValueError(f"Missing required RFECV parameter: '{param}' in rfecv_settings")

    # --- NaN Handling ---
    print(f"    Initial X_train_rfecv shape: {X_train_rfecv.shape}, y_train_single_rfecv length: {len(y_train_single_rfecv)}")
    if y_train_single_rfecv.isnull().any() or X_train_rfecv.isnull().values.any():
        print("    Warning: NaNs found in target or features for RFECV. Dropping rows with NaNs in EITHER.")
        temp_df = pd.concat([X_train_rfecv, y_train_single_rfecv.rename('target_temp')], axis=1)
        temp_df.dropna(subset=['target_temp'] + list(X_train_rfecv.columns), inplace=True)
        if temp_df.empty:
            raise ValueError(f"No data after NaN removal for RFECV target '{target_name}'.")
        X_train_clean = temp_df.drop(columns=['target_temp'])
        y_train_clean = temp_df['target_temp']
        print(f"    Shape after NaN removal: X_train_clean: {X_train_clean.shape}, y_train_clean: {len(y_train_clean)}")
        if len(X_train_clean) < rfecv_settings.get('min_features', 1) * rfecv_settings.get('n_cv_splits', 2) or len(X_train_clean) < 10:
            raise ValueError(f"Insufficient samples ({len(X_train_clean)}) after NaN removal for RFECV.")
    else:
        X_train_clean = X_train_rfecv
        y_train_clean = y_train_single_rfecv

    # --- Task type ---
    is_regression_task = y_train_clean.nunique() > 10
    if not is_regression_task and y_train_clean.nunique() != 2:
        print(f"Warning: Target '{target_name}' for RFECV is not clearly binary or regression (unique values: {y_train_clean.nunique()}). Assuming classification if not regression.")

    # --- Estimator params ---
    rfecv_engine = fs_config.get('rfecv_engine', 'lightgbm').lower()
    final_estimator_params = {}

    if rfecv_engine == 'lightgbm':
        final_estimator_params['objective'] = base_estimator_params.get('objective', 'regression' if is_regression_task else 'binary')
        final_estimator_params['metric'] = base_estimator_params.get('metric', 'l2' if is_regression_task else 'binary_logloss')
        final_estimator_params['n_estimators'] = base_estimator_params.get('n_estimators', 100)
        final_estimator_params['random_state'] = base_estimator_params.get('random_state', 42)
        final_estimator_params['n_jobs'] = base_estimator_params.get('n_jobs', 1)
        final_estimator_params['verbose'] = base_estimator_params.get('verbose', 0)
        for p in ['learning_rate', 'num_leaves', 'max_depth', 'min_child_samples', 'feature_fraction', 'bagging_fraction', 'bagging_freq', 'lambda_l1', 'lambda_l2']:
            if p in base_estimator_params:
                final_estimator_params[p] = base_estimator_params[p]
        if not is_regression_task and y_train_clean.nunique() == 2:
            scale_pos_weight_val = calculate_scale_pos_weight_for_estimator(y_train_clean)
            if scale_pos_weight_val is not None:
                final_estimator_params["scale_pos_weight"] = scale_pos_weight_val

    elif rfecv_engine == 'xgboost':
        final_estimator_params['objective'] = base_estimator_params.get('objective', 'reg:squarederror' if is_regression_task else 'binary:logistic')
        final_estimator_params['n_estimators'] = base_estimator_params.get('n_estimators', 100)
        final_estimator_params['random_state'] = base_estimator_params.get('random_state', 42)
        final_estimator_params['n_jobs'] = base_estimator_params.get('n_jobs', 1)
        final_estimator_params['verbosity'] = base_estimator_params.get('verbose', 0)
        for p in ['learning_rate', 'max_depth', 'subsample', 'colsample_bytree', 'gamma', 'reg_alpha', 'reg_lambda', 'min_child_weight']:
            if p in base_estimator_params:
                final_estimator_params[p] = base_estimator_params[p]
        if not is_regression_task and y_train_clean.nunique() == 2:
            scale_pos_weight_val = calculate_scale_pos_weight_for_estimator(y_train_clean)
            if scale_pos_weight_val is not None:
                final_estimator_params["scale_pos_weight"] = scale_pos_weight_val

    elif rfecv_engine == 'catboost':
        final_estimator_params['loss_function'] = base_estimator_params.get('loss_function', 'RMSE' if is_regression_task else 'Logloss')
        final_estimator_params['eval_metric'] = base_estimator_params.get('eval_metric', 'RMSE' if is_regression_task else 'Logloss')
        final_estimator_params['iterations'] = base_estimator_params.get('iterations', 100)
        final_estimator_params['random_seed'] = base_estimator_params.get('random_seed', 42)
        final_estimator_params['logging_level'] = base_estimator_params.get('logging_level', 'Silent')
        final_estimator_params['thread_count'] = base_estimator_params.get('thread_count', 1)
        for p in ['learning_rate', 'depth', 'l2_leaf_reg', 'border_count']:
            if p in base_estimator_params:
                final_estimator_params[p] = base_estimator_params[p]
        if not is_regression_task and y_train_clean.nunique() == 2:
            scale_pos_weight_val = calculate_scale_pos_weight_for_estimator(y_train_clean)
            if scale_pos_weight_val is not None:
                final_estimator_params["scale_pos_weight"] = scale_pos_weight_val
    else:
        raise ValueError(f"Unsupported rfecv_engine: {rfecv_engine}")

    # --- Estimator instantiation ---
    print(f"    RFECV Engine: {rfecv_engine.upper()}")
    print(f"    Instantiating RFECV estimator with params: {final_estimator_params}")
    if rfecv_engine == 'lightgbm':
        estimator = lgb.LGBMRegressor(**final_estimator_params) if is_regression_task else lgb.LGBMClassifier(**final_estimator_params)
    elif rfecv_engine == 'xgboost':
        estimator = xgb.XGBRegressor(**final_estimator_params) if is_regression_task else xgb.XGBClassifier(**final_estimator_params)
    elif rfecv_engine == 'catboost':
        estimator = cb.CatBoostRegressor(**final_estimator_params) if is_regression_task else cb.CatBoostClassifier(**final_estimator_params)

    # --- TimeSeriesSplit with tqdm progress bar ---
    n_splits = rfecv_settings['n_cv_splits']
    tscv = TimeSeriesSplit(n_splits=n_splits, gap=0)
    print(f"    Using TimeSeriesSplit with n_splits={n_splits}")

    # Wrap the split generator with tqdm for progress bar
    splits = list(tscv.split(X_train_clean, y_train_clean))
    tqdm_splits = tqdm(splits, total=n_splits, desc=f"RFECV CV [{target_name}]", leave=True)

    # Custom generator for RFECV to use tqdm progress bar
    def tqdm_cv_generator():
        for split in tqdm_splits:
            yield split

    selector_rfecv = RFECV(
        estimator=estimator,
        step=rfecv_settings['step'],
        cv=tqdm_cv_generator(),
        scoring=rfecv_settings['scoring_metric'],
        min_features_to_select=rfecv_settings['min_features'],
        n_jobs=final_estimator_params.get('n_jobs', 1) if rfecv_engine != 'catboost' else 1,
        verbose=0
    )

    # --- Fit RFECV ---
    print(f"    Fitting RFECV on {X_train_clean.shape[0]} samples and {X_train_clean.shape[1]} features...")
    selector_rfecv.fit(X_train_clean, y_train_clean)

    # --- Results ---
    if hasattr(selector_rfecv, 'estimator_') and selector_rfecv.estimator_ is not None:
        best_estimator_importances = selector_rfecv.estimator_.feature_importances_
    else:
        print("    Warning: selector_rfecv.estimator_ not found.")
        best_estimator_importances = np.zeros(X_train_clean.shape[1] if selector_rfecv.support_.sum() == 0 else selector_rfecv.n_features_in_)

    used_features_mask = selector_rfecv.support_
    selected_feature_names = X_train_clean.columns[used_features_mask].tolist()

    feature_importances_df = pd.DataFrame(index=available_features)
    feature_importances_df['importance'] = 0.0
    feature_importances_df['selected'] = False
    ranking_map = dict(zip(X_train_clean.columns, selector_rfecv.ranking_))
    feature_importances_df['ranking'] = [ranking_map.get(f, 999) for f in available_features]

    importance_map_selected = {}
    if len(selected_feature_names) == len(best_estimator_importances):
        importance_map_selected = dict(zip(selected_feature_names, best_estimator_importances))
    else:
        print(f"    Warning: Mismatch in length of selected features ({len(selected_feature_names)}) and importances ({len(best_estimator_importances)}). Importances might be unreliable.")

    for feature_name in available_features:
        if feature_name in selected_feature_names:
            feature_importances_df.loc[feature_name, 'selected'] = True
            feature_importances_df.loc[feature_name, 'importance'] = importance_map_selected.get(feature_name, 0.0)

    feature_importances_df.sort_values(by=['ranking', 'importance'], ascending=[True, False], inplace=True)
    if 'feature' not in feature_importances_df.columns:
        feature_importances_df.reset_index(inplace=True)
        feature_importances_df.rename(columns={'index': 'feature'}, inplace=True)

    end_time = time.time()
    print(f"    RFECV completed in {end_time - start_time:.2f} seconds")
    print(f"    Optimal number of features selected by RFECV: {selector_rfecv.n_features_}")
    print(f"    Actual selected features count: {len(selected_feature_names)}")
    print("\n    Top 10 Features (ranked by RFECV, importance from final fit on selected):")
    print(feature_importances_df.head(10)[['feature', 'importance', 'selected', 'ranking']].to_string(index=False))

    return selector_rfecv, feature_importances_df


def optimize_threshold(y_true, y_proba, metric='recall'):
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)

    if metric == 'f1':
        # Calculate F1 for each threshold, excluding the last dummy precision/recall values
        # Ensure no division by zero for F1 calculation
        f1_scores = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-9)
        if len(f1_scores) == 0: return 0.5 # Fallback if no valid scores
        optimal_idx = np.argmax(f1_scores)
        if f1_scores[optimal_idx] < 1e-6 and len(thresholds) > 0: # if best F1 is effectively 0
             # Try to find a threshold that at least gives some recall if possible
             non_zero_recall_indices = np.where(recall[:-1] > 1e-6)[0]
             if len(non_zero_recall_indices) > 0:
                 # Among those with some recall, pick one (e.g., highest precision or first one)
                 optimal_idx = non_zero_recall_indices[np.argmax(precision[:-1][non_zero_recall_indices])]
             else: # If no recall at all, default to highest threshold (most conservative) or 0.5
                 return thresholds[-1] if len(thresholds) > 0 else 0.5

    elif metric == 'recall': # Example: Max recall where precision > 0.7 for the positive class
        # Ensure we are looking at thresholds that could yield precision > 0.7
        # We use precision[:-1] and recall[:-1] to align with the 'thresholds' array
        candidate_indices = np.where(precision[:-1] > 0.3)[0] # Target precision for example
        if len(candidate_indices) == 0:
            # No threshold gives precision > 0.3; fall back to max F1 or max recall overall
            # Or just return the threshold that maximizes recall overall
            if len(recall[:-1]) == 0: return 0.5 # Fallback
            optimal_idx = np.argmax(recall[:-1])
        else:
            # Among candidates, find the one with the highest recall
            optimal_idx = candidate_indices[np.argmax(recall[:-1][candidate_indices])]
    else: # Default or unknown metric
        # Fallback to a sensible default or raise an error
        print(f"Warning: Unknown metric '{metric}' for threshold optimization. Defaulting to 0.5.")
        return 0.5

    if len(thresholds) == 0: # if y_proba only contains one class's predictions or is empty
        return 0.5 # Fallback

    # Ensure optimal_idx is within bounds of thresholds array
    if optimal_idx >= len(thresholds):
        optimal_idx = len(thresholds) - 1

    return thresholds[optimal_idx]


def add_logret_error_features(features: pd.DataFrame) -> pd.DataFrame:
    """
    Efficiently add error features for logret predictions, avoiding DataFrame fragmentation.
    """
    import numpy as np

    logret_feature_specs = [
        ("logret_up_1h_p05", 1), ("logret_up_1h_p30", 1), ("logret_up_1h_p50", 1), ("logret_up_1h_p70", 1), ("logret_up_1h_p95", 1),
        ("logret_down_1h_p05", 1), ("logret_down_1h_p30", 1), ("logret_down_1h_p50", 1), ("logret_down_1h_p70", 1), ("logret_down_1h_p95", 1),
        ("logret_up_3h_p05", 3), ("logret_up_3h_p30", 3), ("logret_up_3h_p50", 3), ("logret_up_3h_p70", 3), ("logret_up_3h_p95", 3),
        ("logret_down_3h_p05", 3), ("logret_down_3h_p30", 3), ("logret_down_3h_p50", 3), ("logret_down_3h_p70", 3), ("logret_down_3h_p95", 3),
        ("logret_up_6h_p05", 6), ("logret_up_6h_p30", 6), ("logret_up_6h_p50", 6), ("logret_up_6h_p70", 6), ("logret_up_6h_p95", 6),
        ("logret_down_6h_p05", 6), ("logret_down_6h_p30", 6), ("logret_down_6h_p50", 6), ("logret_down_6h_p70", 6), ("logret_down_6h_p95", 6),
        ("logret_up_12h_p05", 12), ("logret_up_12h_p30", 12), ("logret_up_12h_p50", 12), ("logret_up_12h_p70", 12), ("logret_up_12h_p95", 12),
        ("logret_down_12h_p05", 12), ("logret_down_12h_p30", 12), ("logret_down_12h_p50", 12), ("logret_down_12h_p70", 12), ("logret_down_12h_p95", 12),
    ]

    new_cols = {}
    for pred_col, h in logret_feature_specs:
        if pred_col in features.columns and 'c' in features.columns:
            actual_logret = np.log(features['c'].shift(-h) / features['c'])
            error = features[pred_col] - actual_logret
            error_lag = error.shift(h)
            new_cols[f"{pred_col}_error_lag{h}"] = error_lag

    # Remove any previous actual_logret_* and non-lag error columns
    drop_cols = [col for col in features.columns if col.startswith("actual_logret_")]
    drop_cols += [col for col in features.columns if col.startswith('logret') and col.endswith('_error') and not '_lag' in col]
    if drop_cols:
        features = features.drop(columns=drop_cols)

    # Add all new columns at once (avoids fragmentation)
    features = pd.concat([features, pd.DataFrame(new_cols, index=features.index)], axis=1)

    print("Added error-based features:", list(new_cols.keys()))
    return features

def load_model_bundle(bundle_path):
    bundle = joblib.load(bundle_path)
    return bundle["model"], bundle["features"]


def generate_and_add_derived_probability_features(features_df, derived_proba_config, paths, add_logret_error=True):
    """
    Adds derived probability features to features_df using pre-trained model bundles (model + feature list).
    Always uses the feature list from the bundle for correct column order.
    Optionally adds logret error features after derived features are created.
    Returns the updated DataFrame and a list of newly added feature names.
    """
    import joblib
    from pathlib import Path
    import numpy as np
    import pandas as pd

    print('generate_and_add_derived_probability_features called')
    models_to_use = derived_proba_config.get("models_to_use", {})
    newly_added_features = []
    new_feature_cols = {}  # Collect all new features to avoid fragmentation

    for model_key, model_info in models_to_use.items():
        if isinstance(model_info, dict):
            model_path_str = model_info.get("model_artifact_path")
            new_feature_name = model_info.get("feature_name", model_key)
            source_model_name = model_info.get("source_model_name", model_key)
        else:
            model_path_str = model_info
            new_feature_name = model_key
            source_model_name = model_key

        if not model_path_str:
            print(f"    ERROR: No model path specified for '{model_key}'. Skipping.")
            continue

        model_path = Path(model_path_str)

        print(f"\n  Processing model feature: '{new_feature_name}'")
        print(f"    Source model identifier: '{source_model_name}' (config key: '{model_key}')")
        print(f"    Attempting to load model bundle from: {model_path}")

        # Load model bundle (dict with 'model' and 'features')
        try:
            model_bundle = joblib.load(model_path)
            if isinstance(model_bundle, dict) and 'model' in model_bundle and 'features' in model_bundle:
                model = model_bundle['model']
                feature_list = model_bundle['features']
                print(f"    Loaded model bundle with {len(feature_list)} features.")
            else:
                print(f"    ERROR: Model bundle at {model_path} is not in expected format.")
                continue
        except Exception as e:
            print(f"    ERROR: Could not load model bundle from {model_path}: {e}")
            continue

        # Check all features exist
        missing = [f for f in feature_list if f not in features_df.columns]
        if missing:
            print(f"    ERROR: Missing features in DataFrame: {missing}")
            continue

        # Reorder DataFrame columns to match model feature order
        X_input = features_df[feature_list]
        print(f"    [DEBUG] X_input shape: {X_input.shape}")

        try:
            # Use predict_proba if classifier, else predict
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_input)
                print(f"    [DEBUG] predict_proba output shape: {proba.shape}")
                if proba.ndim == 2 and proba.shape[1] == 2:
                    proba = proba[:, 1]
                else:
                    proba = proba.ravel()
            else:
                proba = model.predict(X_input)
                print(f"    [DEBUG] predict output shape: {proba.shape}")

            # Debug: Print a sample of predictions
            print(f"    [DEBUG] Sample predictions for '{new_feature_name}': {proba[:5]}")

            # Collect feature instead of adding directly (avoids fragmentation)
            new_feature_cols[new_feature_name] = proba
            newly_added_features.append(new_feature_name)
            print(f"    Generated model feature: {new_feature_name}")
        except Exception as e:
            print(f"    ERROR: Could not generate predictions: {e}")
            continue

    # Add all new model features at once to avoid DataFrame fragmentation
    if new_feature_cols:
        print(f"\n  Adding {len(new_feature_cols)} model features to DataFrame at once...")
        new_features_df = pd.DataFrame(new_feature_cols, index=features_df.index)
        features_df = pd.concat([features_df, new_features_df], axis=1)
        print(f"    Successfully added all model features.")

    # Optionally add logret error features after all model features are added
    if add_logret_error:
        features_df = add_logret_error_features(features_df)

    return features_df, newly_added_features


def add_logret_error_features(features: pd.DataFrame) -> pd.DataFrame:
    """
    Efficiently add error features for logret predictions, avoiding DataFrame fragmentation.
    """
    import numpy as np

    logret_feature_specs = [
        ("logret_up_1h_p05", 1), ("logret_up_1h_p30", 1), ("logret_up_1h_p50", 1), ("logret_up_1h_p70", 1), ("logret_up_1h_p95", 1),
        ("logret_down_1h_p05", 1), ("logret_down_1h_p30", 1), ("logret_down_1h_p50", 1), ("logret_down_1h_p70", 1), ("logret_down_1h_p95", 1),
        ("logret_up_3h_p05", 3), ("logret_up_3h_p30", 3), ("logret_up_3h_p50", 3), ("logret_up_3h_p70", 3), ("logret_up_3h_p95", 3),
        ("logret_down_3h_p05", 3), ("logret_down_3h_p30", 3), ("logret_down_3h_p50", 3), ("logret_down_3h_p70", 3), ("logret_down_3h_p95", 3),
        ("logret_up_6h_p05", 6), ("logret_up_6h_p30", 6), ("logret_up_6h_p50", 6), ("logret_up_6h_p70", 6), ("logret_up_6h_p95", 6),
        ("logret_down_6h_p05", 6), ("logret_down_6h_p30", 6), ("logret_down_6h_p50", 6), ("logret_down_6h_p70", 6), ("logret_down_6h_p95", 6),
        ("logret_up_12h_p05", 12), ("logret_up_12h_p30", 12), ("logret_up_12h_p50", 12), ("logret_up_12h_p70", 12), ("logret_up_12h_p95", 12),
        ("logret_down_12h_p05", 12), ("logret_down_12h_p30", 12), ("logret_down_12h_p50", 12), ("logret_down_12h_p70", 12), ("logret_down_12h_p95", 12),
    ]

    new_cols = {}
    for pred_col, h in logret_feature_specs:
        if pred_col in features.columns and 'c' in features.columns:
            actual_logret = np.log(features['c'].shift(-h) / features['c'])
            error = features[pred_col] - actual_logret
            error_lag = error.shift(h)
            new_cols[f"{pred_col}_error_lag{h}"] = error_lag

    # Remove any previous actual_logret_* and non-lag error columns
    drop_cols = [col for col in features.columns if col.startswith("actual_logret_")]
    drop_cols += [col for col in features.columns if col.startswith('logret') and col.endswith('_error') and not '_lag' in col]
    if drop_cols:
        features = features.drop(columns=drop_cols)

    # Add all new columns at once (avoids fragmentation)
    features = pd.concat([features, pd.DataFrame(new_cols, index=features.index)], axis=1)

    print("Added error-based features:", list(new_cols.keys()))
    return features









def _orig_generate_and_add_derived_probability_features(features_df, derived_proba_config, paths):
    """
    Adds derived probability features to features_df using pre-trained model bundles (model + feature list).
    Always uses the feature list from the bundle for correct column order.
    Adds debugging for feature order, prediction output, and percentile logic.
    """
    print('generate_and_add_derived_probability_features called')
    models_to_use = derived_proba_config.get("models_to_use", {})
    newly_added_features = []

    for key, model_info in models_to_use.items():
        model_path = Path(model_info["model_artifact_path"])
        new_feature_name = key

        print(f"\n  Processing for new feature: '{new_feature_name}' from model '{key}'")
        print(f"    Attempting to load model bundle from: {model_path}")

        # Load model bundle (dict with 'model' and 'features')
        try:
            model_bundle = joblib.load(model_path)
            if isinstance(model_bundle, dict) and 'model' in model_bundle and 'features' in model_bundle:
                model = model_bundle['model']
                feature_list = model_bundle['features']
                print(f"    Loaded model bundle with {len(feature_list)} features.")
            else:
                print(f"    ERROR: Model bundle at {model_path} is not in expected format.")
                continue
        except Exception as e:
            print(f"    ERROR: Could not load model bundle from {model_path}: {e}")
            continue

        print("    Feature list from bundle:", feature_list[:10], "...", feature_list[-10:])
        print("    DataFrame columns:", list(features_df.columns)[:10], "...", list(features_df.columns)[-10:])

        # Check all features exist
        missing = [f for f in feature_list if f not in features_df.columns]
        if missing:
            print(f"    ERROR: Missing features in DataFrame: {missing}")
            continue

        # Check for order mismatch for debugging
        df_cols = [col for col in features_df.columns if col in feature_list]
        if df_cols != feature_list:
            print("    [WARNING] DataFrame columns order does not match model feature order!")
            for i, (a, b) in enumerate(zip(df_cols, feature_list)):
                if a != b:
                    print(f"      Mismatch at position {i}: DataFrame='{a}' vs Model='{b}'")
                    break

        # Reorder DataFrame columns to match model feature order
        X_input = features_df[feature_list]
        print(f"    [DEBUG] X_input shape: {X_input.shape}")

        try:
            # Use predict_proba if classifier, else predict
            if hasattr(model, "predict_proba"):
                proba = model.predict_proba(X_input)
                print(f"    [DEBUG] predict_proba output shape: {proba.shape}")
                if proba.shape[1] == 2:
                    proba = proba[:, 1]
                else:
                    proba = proba.ravel()
            else:
                proba = model.predict(X_input)
                print(f"    [DEBUG] predict output shape: {proba.shape}")

            # Debug: Print a sample of predictions
            print(f"    [DEBUG] Sample predictions for '{new_feature_name}': {proba[:5]}")

            # If this is a percentile feature, check ordering with related percentiles
            if "min_ret_p30" in new_feature_name or "min_ret_p50" in new_feature_name:
                # Try to compare p30 and p50 if both exist in features_df
                col_p30 = [col for col in features_df.columns if "min_ret_p30" in col]
                col_p50 = [col for col in features_df.columns if "min_ret_p50" in col]
                if col_p30 and col_p50:
                    vals_p30 = features_df[col_p30[0]].values
                    vals_p50 = features_df[col_p50[0]].values
                    bad_order = np.where(vals_p30 > vals_p50)[0]
                    if len(bad_order) > 0:
                        print(f"    [WARNING] {len(bad_order)} rows where min_ret_p30 > min_ret_p50 (should not happen). Example indices: {bad_order[:5]}")
                        print(f"      Sample values: p30={vals_p30[bad_order[:5]]}, p50={vals_p50[bad_order[:5]]}")

            features_df[new_feature_name] = proba
            newly_added_features.append(new_feature_name)
            print(f"    Added derived feature: {new_feature_name}")
        except Exception as e:
            print(f"    ERROR: Could not generate predictions: {e}")
            continue

    return features_df, newly_added_features





# def create_probability_interaction_features(df, proba_up_col=None, proba_down_col=None):
#     """
#     Creates interaction and non-linear features based on tail probability features.
#     Args:
#         df (pd.DataFrame): DataFrame containing the base features and the probability features.
#         proba_up_col (str, optional): Name of the column with upward tail probability.
#         proba_down_col (str, optional): Name of the column with downward tail probability.
#     Returns:
#         pd.DataFrame: DataFrame with new interaction/non-linear features added.
#         list: List of names of the newly created features.
#     """
#     if proba_up_col is None and proba_down_col is None:
#         print("  No probability columns provided for interaction feature creation. Returning original DataFrame.")
#         return df.copy(), []
#     if proba_up_col and proba_up_col not in df.columns:
#         print(f"    Warning: Upward probability column '{proba_up_col}' not found in DataFrame. Skipping its interactions.")
#         proba_up_col = None # Prevent errors later
#     if proba_down_col and proba_down_col not in df.columns:
#         print(f"    Warning: Downward probability column '{proba_down_col}' not found in DataFrame. Skipping its interactions.")
#         proba_down_col = None # Prevent errors later
#     if proba_up_col is None and proba_down_col is None: # Check again if both became None
#         print("  Neither up nor down probability columns are valid. Returning original DataFrame.")
#         return df.copy(), []

#     print(f"  Creating interaction features based on (Up: '{proba_up_col}', Down: '{proba_down_col}') if available.")
#     new_features_df = pd.DataFrame(index=df.index)
#     new_feature_names = []

#     # Non-Linear Transformations of Probabilities
#     if proba_up_col:
#         col_name_sq = f'{proba_up_col}_sq'
#         new_features_df[col_name_sq] = df[proba_up_col] ** 2
#         new_feature_names.append(col_name_sq)

#         col_name_cub = f'{proba_up_col}_cub'
#         new_features_df[col_name_cub] = df[proba_up_col] ** 3
#         new_feature_names.append(col_name_cub)

#     if proba_down_col:
#         col_name_sq = f'{proba_down_col}_sq'
#         new_features_df[col_name_sq] = df[proba_down_col] ** 2
#         new_feature_names.append(col_name_sq)

#         col_name_cub = f'{proba_down_col}_cub'
#         new_features_df[col_name_cub] = df[proba_down_col] ** 3
#         new_feature_names.append(col_name_cub)

#     # Interactions with Volatility
#     vol_features_to_interact = [
#         col for col in ['vol_raw_24h', 'vol_gkyz_24h', 'vol_weighted_vol', 'time_adj_vol', 'range_pct']
#         if col in df.columns
#     ]
#     for vol_feat in vol_features_to_interact:
#         if proba_up_col:
#             name = f'{proba_up_col}_x_{vol_feat}'
#             new_features_df[name] = df[proba_up_col] * df[vol_feat]
#             new_feature_names.append(name)
#         if proba_down_col:
#             name = f'{proba_down_col}_x_{vol_feat}'
#             new_features_df[name] = df[proba_down_col] * df[vol_feat]
#             new_feature_names.append(name)

#     # Interactions with Momentum
#     mom_features_to_interact = [
#         col for col in ['momentum_24h', 'momentum_signed_sqrt_24h', 'trend_slope_medium', 'macd_hist', 'returns_1h', 'returns_6h']
#         if col in df.columns
#     ]
#     for mom_feat in mom_features_to_interact:
#         if proba_up_col:
#             name = f'{proba_up_col}_x_{mom_feat}'
#             new_features_df[name] = df[proba_up_col] * df[mom_feat]
#             new_feature_names.append(name)
#         if proba_down_col:
#             name = f'{proba_down_col}_x_{mom_feat}'
#             new_features_df[name] = df[proba_down_col] * df[mom_feat]
#             new_feature_names.append(name)

#     # Interactions with Distance from High/Low
#     dist_features_to_interact = [
#         col for col in ['dist_from_high_24h', 'dist_from_low_24h']
#         if col in df.columns
#     ]
#     for dist_feat in dist_features_to_interact:
#         if proba_up_col:
#             name = f'{proba_up_col}_x_{dist_feat}'
#             new_features_df[name] = df[proba_up_col] * df[dist_feat]
#             new_feature_names.append(name)
#         if proba_down_col:
#             name = f'{proba_down_col}_x_{dist_feat}'
#             new_features_df[name] = df[proba_down_col] * df[dist_feat]
#             new_feature_names.append(name)
            
#     # Interaction with volume surprise
#     if 'volume_surprise' in df.columns:
#         if proba_up_col:
#             name = f'{proba_up_col}_x_vol_surprise'
#             new_features_df[name] = df[proba_up_col] * df['volume_surprise']
#             new_feature_names.append(name)
#         if proba_down_col:
#             name = f'{proba_down_col}_x_vol_surprise'
#             new_features_df[name] = df[proba_down_col] * df['volume_surprise']
#             new_feature_names.append(name)

#     # Interaction with time to expiry
#     if 'time_to_exp1_hr' in df.columns:
#         if proba_up_col:
#             name = f'{proba_up_col}_x_tte'
#             new_features_df[name] = df[proba_up_col] * df['time_to_exp1_hr']
#             new_feature_names.append(name)
#         if proba_down_col:
#             name = f'{proba_down_col}_x_tte'
#             new_features_df[name] = df[proba_down_col] * df['time_to_exp1_hr']
#             new_feature_names.append(name)

#     # Interactions between the two probabilities
#     if proba_up_col and proba_down_col: # Both must be valid
#         name_diff = f'{proba_up_col}_minus_{proba_down_col}'
#         new_features_df[name_diff] = df[proba_up_col] - df[proba_down_col]
#         new_feature_names.append(name_diff)

#         name_prod = f'{proba_up_col}_x_{proba_down_col}'
#         new_features_df[name_prod] = df[proba_up_col] * df[proba_down_col]
#         new_feature_names.append(name_prod)
        
#         name_up_clear = f'{proba_up_col}_clear_direction'
#         new_features_df[name_up_clear] = df[proba_up_col] * (1 - df[proba_down_col])
#         new_feature_names.append(name_up_clear)

#         name_down_clear = f'{proba_down_col}_clear_direction' # Added for symmetry
#         new_features_df[name_down_clear] = df[proba_down_col] * (1 - df[proba_up_col])
#         new_feature_names.append(name_down_clear)

#     if not new_feature_names:
#         print("    No new interaction features were generated (likely due to missing input probability columns).")
#         return df.copy(), [] # Return original df copy if nothing was created

#     # Remove duplicate columns from new_features_df if any arose (shouldn't with this logic)
#     new_features_df = new_features_df.loc[:,~new_features_df.columns.duplicated()]
#     new_feature_names = list(new_features_df.columns) # Update list after potential de-duplication

#     print(f"    Created {len(new_feature_names)} new interaction/non-linear features.")
    
#     # Concatenate new features with original DataFrame, avoiding duplicate columns if they somehow exist in df
#     # by prioritizing columns from the original df.
#     # However, new_features_df should only contain newly named columns.
#     df_with_interactions = pd.concat([df, new_features_df], axis=1)
#     # Check for duplicate columns from the concat operation itself (if a new name matched an old name)
#     df_with_interactions = df_with_interactions.loc[:,~df_with_interactions.columns.duplicated(keep='first')]

#     print('    >completed df prob interaction features')
#     return df_with_interactions, new_feature_names







# Calculate class weights (add this after your train/val/test split)
def calculate_class_weights_CHECK(y_train):
    neg, pos = np.bincount(y_train)
    total = neg + pos
    weight_for_0 = (1 / neg) * (total / 2.0)
    weight_for_1 = (1 / pos) * (total / 2.0)
    return {0: weight_for_0, 1: weight_for_1}


# Placeholder for calculate_weights
def calculate_weights(time_to_expiry_series, method='linear', max_weight=5.0):
    if time_to_expiry_series is None or time_to_expiry_series.empty:
        return None
    if len(time_to_expiry_series) == 0: return np.array([])
    min_val = time_to_expiry_series.min()
    max_val = time_to_expiry_series.max()
    if max_val == min_val:
        return np.ones(len(time_to_expiry_series))
    normalized_time = (time_to_expiry_series - min_val) / (max_val - min_val)
    weights = 1.0 + (max_weight - 1.0) * normalized_time
    if weights.sum() == 0: return np.ones(len(time_to_expiry_series)) # Avoid division by zero if all weights are zero
    return weights.values / weights.mean() if weights.mean() != 0 else np.ones(len(time_to_expiry_series))


def optimize_threshold(y_true, y_proba, metric='f1'):
    from sklearn.metrics import precision_recall_curve, accuracy_score
    precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
    if len(thresholds) == 0: return 0.5
    if metric == 'f1':
        f1_scores = 2 * (precision[:-1] * recall[:-1]) / (precision[:-1] + recall[:-1] + 1e-9)
        if len(f1_scores) == 0: return 0.5
        optimal_idx = np.argmax(f1_scores)
        return thresholds[optimal_idx]
    elif metric == 'accuracy':
        # Compute accuracy for each threshold
        accuracies = [accuracy_score(y_true, (y_proba >= t).astype(int)) for t in thresholds]
        optimal_idx = np.argmax(accuracies)
        return thresholds[optimal_idx]
    return 0.5


def optuna_objective_func(trial, X_train, y_train, X_val, y_val,
                          time_to_expiry_val_series,
                          model_engine_config,
                          base_model_params_config,
                          early_stopping_rounds_config,
                          hpt_use_weighted_loss_config,
                          hpt_weight_method_config,
                          hpt_weight_max_multiplier_config,
                          positive_class_label=1,
                          optimization_metric='recall'
                         ):
    engine = model_engine_config.lower()
    params = base_model_params_config.copy()

    params['objective'] = 'binary'
    params['random_state'] = params.get('seed', trial.number) # Use trial.number for different seed per trial
    params.pop('seed', None)
    params['n_estimators'] = params.get('n_estimators', 1000) # Keep this high for early stopping
    params['verbosity'] = -1 # Suppress LightGBM's own verbosity

    print("\n========== Optuna Objective Function ==========")
    print(f"Trial #{trial.number}")
    
    if engine == 'lightgbm':
        pruning_metric_lgbm = 'auc'
        params['metric'] = ['auc'] 

        neg_train, pos_train = np.bincount(y_train.astype(int))
        if pos_train > 0 and neg_train > 0:
            calculated_spw = neg_train / pos_train
            params['scale_pos_weight'] = trial.suggest_float('scale_pos_weight',
                                                             max(0.1, calculated_spw * 0.5),
                                                             min(20.0, calculated_spw * 2.0),
                                                             log=True)
        else:
            params['scale_pos_weight'] = 1.0

        params.update({
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 10, 80),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 1.0),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.4, 1.0),
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 10),
            'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 10.0, log=True),
            'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 10.0, log=True),
        })
        model = lgb.LGBMClassifier(**params)
        fit_params = {
            'eval_set': [(X_val, y_val)],
            'eval_metric': params['metric'],
            'callbacks': [
                lgb.early_stopping(
                    stopping_rounds=early_stopping_rounds_config,
                    first_metric_only=True,
                    verbose=False
                ),
                optuna.integration.LightGBMPruningCallback(trial, metric=pruning_metric_lgbm)
            ]
        }

    elif engine == 'xgboost':
        pruning_metric_xgb = 'auc'
        params['eval_metric'] = pruning_metric_xgb

        neg_train, pos_train = np.bincount(y_train.astype(int))
        if pos_train > 0 and neg_train > 0:
            calculated_spw = neg_train / pos_train
            params['scale_pos_weight'] = trial.suggest_float('scale_pos_weight',
                                                             max(0.1, calculated_spw * 0.5),
                                                             min(20.0, calculated_spw * 2.0),
                                                             log=True)
        else:
            params['scale_pos_weight'] = 1.0

        params.update({
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 10),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'gamma': trial.suggest_float('gamma', 1e-8, 5.0, log=True),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 5.0, log=True),
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 5.0, log=True),
            'min_child_weight': trial.suggest_int('min_child_weight', 1, 20),
        })
        model = xgb.XGBClassifier(**params)
        fit_params = {
            'eval_set': [(X_val, y_val)],
            'early_stopping_rounds': early_stopping_rounds_config,
            'verbose': False,
            'callbacks': [optuna.integration.XGBoostPruningCallback(trial, f"valid_0-{pruning_metric_xgb}")]
        }

    elif engine == 'catboost':
        print("[CatBoost] DEBUG HPT Objective: Entered 'catboost' block.")
        # Decide classifier vs regressor based on y_train
        is_classification = y_train.nunique() == 2
        params['loss_function'] = base_model_params_config.get('loss_function', 'Logloss' if is_classification else 'RMSE')
        params['eval_metric'] = base_model_params_config.get('eval_metric', params['loss_function'])
        params['logging_level'] = base_model_params_config.get('logging_level', 'Silent')
        params.pop('verbosity', None)
        params.pop('verbose', None)
    
        # Enhanced search space for powerful server (wider, deeper, more iterations)
        params.update({
            'learning_rate': trial.suggest_float('learning_rate', 0.003, 0.07, log=True),
            'depth': trial.suggest_int('depth', 6, 12),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-8, 20.0, log=True),
            'border_count': trial.suggest_int('border_count', 64, 255),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 2.0),
            'random_strength': trial.suggest_float('random_strength', 1e-8, 2.0, log=True),
            'iterations': trial.suggest_int('iterations', 1000, 4000),  # More trees for better fit
            'grow_policy': trial.suggest_categorical('grow_policy', ['SymmetricTree', 'Depthwise', 'Lossguide']),
            'bootstrap_type': trial.suggest_categorical('bootstrap_type', ['Bayesian', 'Bernoulli', 'MVS']),
            'thread_count': base_model_params_config.get('thread_count', 16),  # Use more threads if available
            'early_stopping_rounds': early_stopping_rounds_config,
            'task_type': 'CPU',  # Use 'GPU' if CatBoost is built with GPU support and you want to use it
        })
        if params['bootstrap_type'] in ['Bernoulli', 'MVS']:
            params['subsample'] = trial.suggest_float('subsample', 0.5, 1.0)
    
        # Allow explicit override of iterations from config if set
        if 'iterations' in base_model_params_config:
            params['iterations'] = base_model_params_config['iterations']
    
        print(f"[CatBoost] Params: {params}")
    
        # Remove XGBoost/LGBM params
        for bad_param in ['objective', 'eval_metric']:
            if bad_param in params:
                del params[bad_param]
    
        # Instantiate model
        if is_classification:
            model = cb.CatBoostClassifier(**params)
        else:
            model = cb.CatBoostRegressor(**params)
    
        fit_params = {
            'eval_set': [(X_val, y_val)],
            'early_stopping_rounds': early_stopping_rounds_config,
            'verbose': 100,  # Print progress every 100 iterations
        }
        print(f"[CatBoost] Fit Params: {fit_params}")
    
    else:
        print(f"DEBUG HPT Objective: Engine '{engine}' did not match 'lightgbm', 'xgboost', or 'catboost'. Raising error.")
        raise ValueError(f"Unsupported model engine for HPT: {engine}")

    try:
        print(f"Fitting model for trial #{trial.number} ...")
        model.fit(X_train, y_train, **fit_params)
        print("Model fit complete.")
    except optuna.exceptions.TrialPruned:
        print("Trial pruned during model.fit.")
        raise
    except Exception as e_fit:
        print(f"Trial {trial.number} failed during model.fit: {str(e_fit)}. Returning worst score.")
        return -float('inf') if trial.study.direction == optuna.study.StudyDirection.MAXIMIZE else float('inf')

    try:
        y_pred_proba_val = model.predict_proba(X_val)[:, positive_class_label]
        print("Predicted probabilities computed.")
    except Exception as e_pred:
        print(f"Trial {trial.number} failed during predict_proba: {str(e_pred)}. Returning worst score.")
        return -float('inf') if trial.study.direction == optuna.study.StudyDirection.MAXIMIZE else float('inf')

    score = 0.0
    sample_weights_val = None
    if hpt_use_weighted_loss_config and time_to_expiry_val_series is not None and not time_to_expiry_val_series.empty:
        sample_weights_val = calculate_weights(
            time_to_expiry_val_series,
            method=hpt_weight_method_config,
            max_weight=hpt_weight_max_multiplier_config
        )
        print(f"Sample weights (first 5): {sample_weights_val[:5] if sample_weights_val is not None else 'None'}")
        if sample_weights_val is not None and len(sample_weights_val) != len(y_val):
            print(f"Warning: Length mismatch y_val/sample_weights_val. Discarding weights. y_val: {len(y_val)}, weights: {len(sample_weights_val)}")
            sample_weights_val = None

    print(f"Scoring with metric: {optimization_metric}")
    if optimization_metric == 'average_precision':
        score = average_precision_score(y_val, y_pred_proba_val, sample_weight=sample_weights_val)
    elif optimization_metric == 'roc_auc':
        score = roc_auc_score(y_val, y_pred_proba_val, sample_weight=sample_weights_val)
    elif optimization_metric == 'f1_positive':
        try:
            optimal_trial_thresh = optimize_threshold(y_val, y_pred_proba_val, metric='f1')
            y_pred_binary_val = (y_pred_proba_val >= optimal_trial_thresh).astype(int)
        except NameError:
            y_pred_binary_val = (y_pred_proba_val >= 0.5).astype(int)
        score = f1_score(y_val, y_pred_binary_val, pos_label=positive_class_label, average='binary', zero_division=0, sample_weight=sample_weights_val)
    else:
        print(f"Warning: Unknown optimization_metric '{optimization_metric}'. Defaulting to average_precision.")
        score = average_precision_score(y_val, y_pred_proba_val, sample_weight=sample_weights_val)

    print(f"Trial #{trial.number} - Final Score: {score:.5f}")
    print("===============================================\n")
    return score











# Assume calculate_weights and optimize_threshold are defined elsewhere if still needed
# For regression, optimize_threshold is NOT needed.
# calculate_weights might still be used if you apply sample_weight to the regressor's fit method.

def optuna_objective_func_regression(trial, X_train, y_train, X_val, y_val,
                                     time_to_expiry_val_series, # For sample weights during FIT
                                     model_engine_config,
                                     base_model_params_config, # Base REGRESSION params
                                     early_stopping_rounds_config,
                                     hpt_use_weighted_loss_config, # If True, weights applied to .fit()
                                     hpt_weight_method_config,
                                     hpt_weight_max_multiplier_config,
                                     optimization_metric='neg_mean_squared_error' # e.g., 'mse', 'mae', 'r2'
                                    ):
    engine = model_engine_config.lower()
    params = base_model_params_config.copy() # Base params should already be for regression

    # --- Common Regression Parameters ---
    params['objective'] = params.get('objective', 'regression' if engine == 'lightgbm' else 'reg:squarederror') # Ensure regression objective
    params['random_state'] = params.get('seed', trial.number)
    params.pop('seed', None)
    params['n_estimators'] = params.get('n_estimators', 1000) # High for early stopping
    params['verbosity'] = -1 # Suppress model's own verbosity during HPT

    # REMOVE any classification-specific params that might be in base_model_params_config
    for cls_param in ['scale_pos_weight', 'class_weight', 'is_unbalance']:
        params.pop(cls_param, None)

    sample_weights_train = None # For fitting the model
    if hpt_use_weighted_loss_config and time_to_expiry_val_series is not None: # This series is for X_val
        pass


    if engine == 'lightgbm':
        # --- Pruning and Metric Setup for LightGBM Regressor ---
        # Optuna pruner will monitor the first metric in 'eval_metric' list by default
        # Common regression metrics for LightGBM: 'l2' (MSE), 'l1' (MAE), 'rmse'
        lgbm_eval_metric_for_pruning = 'l2' # Example: pruner monitors MSE
        params['metric'] = [lgbm_eval_metric_for_pruning] # Metric(s) for LightGBM to calculate and report

        # Regression Hyperparameters for LightGBM
        params.update({
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
            'num_leaves': trial.suggest_int('num_leaves', 10, 100), # Can go higher for regression
            'max_depth': trial.suggest_int('max_depth', 3, 15),
            'min_child_samples': trial.suggest_int('min_child_samples', 5, 100),
            'feature_fraction': trial.suggest_float('feature_fraction', 0.4, 1.0),
            'bagging_fraction': trial.suggest_float('bagging_fraction', 0.4, 1.0),
            'bagging_freq': trial.suggest_int('bagging_freq', 1, 10),
            'lambda_l1': trial.suggest_float('lambda_l1', 1e-8, 10.0, log=True),
            'lambda_l2': trial.suggest_float('lambda_l2', 1e-8, 10.0, log=True),
            # Consider 'min_sum_hessian_in_leaf' (min_child_weight in XGBoost)
            # 'min_gain_to_split'
        })
        model = lgb.LGBMRegressor(**params)

        fit_params = {
            'eval_set': [(X_val, y_val)],
            'eval_metric': params['metric'], # Uses the metric(s) defined above
            'callbacks': [
                lgb.early_stopping(
                    stopping_rounds=early_stopping_rounds_config,
                    first_metric_only=True, # Stop based on the first metric (e.g., 'l2')
                    verbose=False
                ),
                optuna.integration.LightGBMPruningCallback(trial, metric=lgbm_eval_metric_for_pruning) # Pruner monitors this
            ]
        }
        # If using sample_weights_train for fitting:
        # if sample_weights_train is not None:
        #     fit_params['sample_weight'] = sample_weights_train


    elif engine == 'xgboost':
        # --- Pruning and Metric Setup for XGBoost Regressor ---
        # Common regression metrics for XGBoost: 'rmse', 'mae'
        xgb_eval_metric_for_pruning = 'rmse' # Example: pruner monitors RMSE
        params['eval_metric'] = xgb_eval_metric_for_pruning # Metric for XGBoost to calculate and report

        # Regression Hyperparameters for XGBoost
        params.update({
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
            'max_depth': trial.suggest_int('max_depth', 3, 12),
            'subsample': trial.suggest_float('subsample', 0.5, 1.0),
            'colsample_bytree': trial.suggest_float('colsample_bytree', 0.5, 1.0),
            'gamma': trial.suggest_float('gamma', 1e-8, 5.0, log=True),
            'reg_alpha': trial.suggest_float('reg_alpha', 1e-8, 5.0, log=True), # L1
            'reg_lambda': trial.suggest_float('reg_lambda', 1e-8, 5.0, log=True), # L2
            'min_child_weight': trial.suggest_float('min_child_weight', 0.5, 20.0), # Float for XGBoost
        })
        model = xgb.XGBRegressor(**params)

        fit_params = {
            'eval_set': [(X_val, y_val)],
            'early_stopping_rounds': early_stopping_rounds_config,
            'verbose': False,
            'callbacks': [optuna.integration.XGBoostPruningCallback(trial, f"valid_0-{xgb_eval_metric_for_pruning}")]
        }
        # If using sample_weights_train for fitting:
        # if sample_weights_train is not None:
        #     fit_params['sample_weight'] = sample_weights_train

    elif engine == 'catboost':
        print("DEBUG HPT Objective: Matched engine 'catboost'")
        params.pop('objective', None)  
     
        # CatBoost uses 'loss_function', 'iterations', 'random_seed', 'logging_level'/'verbose'
        params['loss_function'] = params.get('loss_function', 'RMSE')
        params['eval_metric'] = params.get('eval_metric', params['loss_function'])
        params['random_seed'] = params.get('random_seed', trial.number) # CatBoost uses random_seed
        params.pop('seed', None); params.pop('random_state', None) # Clean up alternatives
        
        # Handle iterations vs n_estimators
        if 'iterations' not in params: # If 'iterations' isn't in base_model_params_config for catboost
            params['iterations'] = params.get('n_estimators', 1000) # Use n_estimators as fallback
        params.pop('n_estimators', None) # Remove n_estimators if it was there

        params['logging_level'] = params.get('logging_level', 'Silent') # Keep HPT trials quiet
        params.pop('verbose', None); params.pop('verbosity', None) # Remove other verbosity params

        # HPT suggestions for CatBoost
        params.update({
            'learning_rate': trial.suggest_float('learning_rate', 0.005, 0.1, log=True),
            'depth': trial.suggest_int('depth', 4, 10),
            'l2_leaf_reg': trial.suggest_float('l2_leaf_reg', 1e-8, 10.0, log=True),
            'border_count': trial.suggest_int('border_count', 32, 255),
            'bagging_temperature': trial.suggest_float('bagging_temperature', 0.0, 1.0),
            'random_strength': trial.suggest_float('random_strength', 1e-8, 1.0, log=True),
        })
        
        print(f"  Final CatBoost params for trial: {params}") # Debug final params for CatBoost
        model = cb.CatBoostRegressor(**params)
        fit_params = {
            'eval_set': [(X_val, y_val)],
            'early_stopping_rounds': early_stopping_rounds_config,
            'verbose': 0, # Fit call verbosity
        }

    
    else:
        raise ValueError(f"Unsupported model engine for HPT (Regression): {engine}")

    # --- Model Fitting ---
    try:
        model.fit(X_train, y_train, **fit_params)
    except optuna.exceptions.TrialPruned:
        raise # Optuna handles this
    except Exception as e_fit:
        print(f"Trial {trial.number} failed during model.fit: {str(e_fit)}. Returning worst score for direction.")
        # Return a score that Optuna will consider bad based on study direction
        return float('inf') if trial.study.direction == optuna.study.StudyDirection.MINIMIZE else -float('inf')


    # --- Prediction and Scoring ---
    try:
        y_pred_val = model.predict(X_val)
    except Exception as e_pred:
        print(f"Trial {trial.number} failed during model.predict: {str(e_pred)}. Returning worst score for direction.")
        return float('inf') if trial.study.direction == optuna.study.StudyDirection.MINIMIZE else -float('inf')

    # Calculate sample weights for the VALIDATION set if configured (for evaluation metric)
    sample_weights_val_eval = None
    if hpt_use_weighted_loss_config and time_to_expiry_val_series is not None and not time_to_expiry_val_series.empty:
        # Assuming calculate_weights is available in this scope
        from .utils_general_tools import calculate_weights # Example import if it's a sibling module
        # Or define calculate_weights in this file or pass it as an argument.
        # For now, let's assume it exists or we mock it.
        try:
             sample_weights_val_eval = calculate_weights(
                 time_to_expiry_val_series,
                 method=hpt_weight_method_config,
                 max_weight=hpt_weight_max_multiplier_config
             )
             if sample_weights_val_eval is not None and len(sample_weights_val_eval) != len(y_val):
                 print(f"Warning: Length mismatch y_val/sample_weights_val_eval. Discarding weights for eval. y_val: {len(y_val)}, weights: {len(sample_weights_val_eval)}")
                 sample_weights_val_eval = None
        except NameError: # If calculate_weights is not defined
            print("Warning: `calculate_weights` function not found. Cannot apply sample weights to HPT metric calculation.")
            sample_weights_val_eval = None


    # Calculate the desired regression score
    score = 0.0
    if optimization_metric == 'mse':
        score = mean_squared_error(y_val, y_pred_val, sample_weight=sample_weights_val_eval)
    elif optimization_metric == 'neg_mean_squared_error':
        score = -mean_squared_error(y_val, y_pred_val, sample_weight=sample_weights_val_eval) # Negative for Optuna maximization
    elif optimization_metric == 'mae':
        score = mean_absolute_error(y_val, y_pred_val, sample_weight=sample_weights_val_eval)
    elif optimization_metric == 'neg_mean_absolute_error':
        score = -mean_absolute_error(y_val, y_pred_val, sample_weight=sample_weights_val_eval) # Negative for Optuna maximization
    elif optimization_metric == 'r2':
        score = r2_score(y_val, y_pred_val, sample_weight=sample_weights_val_eval)
    elif optimization_metric == 'rmse':
        score = np.sqrt(mean_squared_error(y_val, y_pred_val, sample_weight=sample_weights_val_eval))
    elif optimization_metric == 'neg_root_mean_squared_error':
        score = -np.sqrt(mean_squared_error(y_val, y_pred_val, sample_weight=sample_weights_val_eval)) # Negative for Optuna maximization
    else:
        print(f"Warning: Unknown optimization_metric '{optimization_metric}' for regression. Defaulting to 'neg_mean_squared_error'.")
        score = -mean_squared_error(y_val, y_pred_val, sample_weight=sample_weights_val_eval)

    return score




def count_consecutive_nan_rows(df):
    """
    For each column, count:
      - total_nans: total NaNs in the column
      - start_nans: consecutive NaNs from the start
      - end_nans: consecutive NaNs from the end
    Returns a DataFrame indexed by column name.
    Includes debugging for ambiguous truth values and non-scalar entries.
    """
    import numpy as np

    import numpy as np

    results = []

    def _resolve_isna(flag, value, column, index_label, position):
        """Normalize pandas.isna outputs (including array-likes) to a boolean."""
        if isinstance(flag, (np.ndarray, list, tuple)):
            arr = np.asarray(flag)
            if arr.size == 1:
                return bool(arr.reshape(()))
            if np.all(arr == True):  # noqa: E712 - intentional identity comparison
                return True
            if np.all(arr == False):  # noqa: E712 - intentional identity comparison
                return False
            print(
                f"[DEBUG] Ambiguous isna {position} in column '{column}', row {index_label}: "
                f"type={type(value)}, value={repr(value)}, is_nan={flag}"
            )
            raise ValueError(
                f"Ambiguous isna result at {position} in column '{column}', row {index_label}: {flag}"
            )
        return bool(flag)
    for col in df.columns:
        s = df[col]
        total_nans = s.isna().sum()

        # --- Count consecutive NaNs from start ---
        start_nans = 0
        for idx, v in enumerate(s):
            try:
                is_nan = pd.isna(v)
                is_nan = _resolve_isna(is_nan, v, col, s.index[idx], "START")
            except Exception as e:
                print(f"[DEBUG] Exception at START in column '{col}', row {s.index[idx]}: type={type(v)}, value={repr(v)}, error={e}")
                raise
            if is_nan:
                start_nans += 1
            else:
                break

        # --- Count consecutive NaNs from end ---
        end_nans = 0
        for rev_idx, v in enumerate(reversed(s.values)):
            try:
                is_nan = pd.isna(v)
                index_label = s.index[-(rev_idx+1)]
                is_nan = _resolve_isna(is_nan, v, col, index_label, "END")
            except Exception as e:
                print(f"[DEBUG] Exception at END in column '{col}', row {index_label}: type={type(v)}, value={repr(v)}, error={e}")
                raise
            if is_nan:
                end_nans += 1
            else:
                break

        results.append({
            'column': col,
            'total_nans': total_nans,
            'start_nans': start_nans,
            'end_nans': end_nans
        })
    df_out = pd.DataFrame(results).set_index('column')
    return df_out

# --- MASE Helper Function (Needs to be defined/imported too) ---
def mean_absolute_scaled_error(y_true, y_pred, y_train):
    """
    Calculates Mean Absolute Scaled Error (MASE).
    Uses naive forecast predicting 0 return on the training set for scaling.
    Assumes y_train represents the relevant training target series.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_train = np.asarray(y_train) # Ensure y_train is passed correctly

    if len(y_true) == 0 or len(y_train) <= 1: # Need > 1 for naive diff if using persistence
        return np.nan # Cannot compute

    # MAE of the model on the evaluation set
    mae_model = np.mean(np.abs(y_true - y_pred))

    # MAE of a naive forecast (predicting 0) on the training set
    # Suitable for return-based targets where 0 is a reasonable baseline
    mae_naive_train = np.mean(np.abs(y_train - 0.0))

    # Alternative naive for non-return targets (persistence):
    # if len(y_train) > 1:
    #     mae_naive_train = np.mean(np.abs(y_train[1:] - y_train[:-1]))
    # else: mae_naive_train = 0 # Or handle differently

    if mae_naive_train == 0:
        # Avoid division by zero
        return 0.0 if mae_model == 0 else np.inf # Or np.nan if preferred

    return mae_model / mae_naive_train
# --- End MASE Helper ---


def load_predict_score_standard_UNUSED(target_name, X_val_final, y_val_target, y_train_target, # Added y_train_target
                                 model_save_path, config):
    """
    Loads model, predicts, calculates MAE, MSE, R2, and MASE.

    Args:
        target_name (str): The name of the target variable.
        X_val_final (pd.DataFrame): Validation features (already selected).
        y_val_target (pd.Series): Validation target values.
        y_train_target (pd.Series): Training target values (for MASE).
        model_save_path (Path): Path object to the directory where models are saved.
        config (dict): The main configuration dictionary.

    Returns:
        tuple: (loaded_model, validation_scores_dict, y_pred_validation)
               validation_scores_dict contains 'MAE', 'MSE', 'R2', 'MASE'.
               Returns (None, None, None) on failure.
    """
    print(f"    Attempting to load existing standard model for: {target_name}")
    model_filename = f'model_{target_name}.pkl' # Standard model name
    model_file_path = model_save_path / model_filename

    if not model_file_path.exists():
        print(f"      Model file not found: {model_filename}. Will proceed to training.")
        return None, None, None

    try:
        print(f"      Loading model from: {model_filename}")
        loaded_model = joblib.load(model_file_path)

        print(f"      Generating predictions on {X_val_final.shape[1]} features...")
        y_pred_val_target = loaded_model.predict(X_val_final)

        print(f"      Calculating validation scores...")
        # Calculate standard metrics
        mae_score = mean_absolute_error(y_val_target, y_pred_val_target)
        mse_score = mean_squared_error(y_val_target, y_pred_val_target)
        r2_val = r2_score(y_val_target, y_pred_val_target)
        # Calculate MASE
        mase_score = mean_absolute_scaled_error(y_val_target, y_pred_val_target, y_train_target)

        print(f"      Evaluated using MAE : {mae_score:.6f}")
        print(f"      Evaluated using MSE : {mse_score:.6f}")
        print(f"      Evaluated using R2  : {r2_val:.4f}")
        print(f"      Evaluated using MASE: {mase_score:.4f}")

        # Store scores in a dictionary
        validation_scores_dict = {
            'MAE': mae_score,
            'MSE': mse_score,
            'R2': r2_val,
            'MASE': mase_score
        }

        print(f"      Successfully loaded, predicted, and scored.")
        # Return model, scores dict, and predictions
        return loaded_model, validation_scores_dict, y_pred_val_target

    except FileNotFoundError:
         print(f"      Model file check failed unexpectedly during load. Will proceed to training.")
         return None, None, None
    except ValueError as ve: # Catches dimension mismatch etc.
         print(f"      Error during prediction (check features/model): {ve}")
         print(f"      Will proceed to training.")
         return None, None, None
    except Exception as e:
        print(f"      Error during loading/predicting/scoring for {target_name}: {e}")
        # import traceback
        # print(traceback.format_exc())
        print(f"      Will proceed to training.")
        return None, None, None


class stat_tools:
    def __init__(self):
        self.name = 'stat_tools'
    def get_EMA(self, price_data, window, clean=True):
        result = price_data['c'].ewm(span=window, adjust=False).mean()

        if clean:
            return result.dropna()
        else:
            return result

    def get_SMA(self, price_data, window, clean=True):
        # Calculate exponentially smoothed moving average
        result = price_data['c'].rolling(window=window, center=False).mean()

        if clean:
            return result.dropna()
        else:
            return result

    def get_raw(self, price_data, window, trading_periods, clean=True):
        # get the raw vol
        log_return = (price_data['c'] / price_data['c'].shift(1)).apply(np.log)

        result = log_return.rolling(window=window, center=False).std() * math.sqrt(trading_periods)

        if clean:
            return result.dropna()
        else:
            return result


    def get_skew(self, price_data, window, clean=True):

        log_return = (price_data['c'] / price_data['c'].shift(1)).apply(np.log)

        result = log_return.rolling(
            window=window,
            center=False
        ).skew()

        if clean:
            return result.dropna()
        else:
            return result


    def get_kurtosis(self, price_data, window, clean=True):

        log_return = (price_data['c'] / price_data['c'].shift(1)).apply(np.log)

        result = log_return.rolling(
            window=window,
            center=False
        ).kurt()

        if clean:
            return result.dropna()
        else:
            return result


    def get_GKYZ(self, price_data, window, trading_periods, clean=True):
        # Calculated Garman-Klass-Yang Zhang vol (which takes into consideration high vs low, open/clooses, jumps
        log_ho = (price_data['h'] / price_data['o']).apply(np.log) # exteme high
        log_lo = (price_data['l'] / price_data['o']).apply(np.log) # extreme low
        log_co = (price_data['c'] / price_data['o']).apply(np.log)  # regular vol (i.e close open)

        log_oc = (price_data['o'] / price_data['c'].shift(1)).apply(np.log)  # overnight jumpps
        log_oc_sq = log_oc**2  # oc squared

        log_cc = (price_data['c'] / price_data['c'].shift(1)).apply(np.log)  # close over close, normal vol
        log_cc_sq = log_cc**2  # normal vol squared

        rs = log_ho * (log_ho - log_co) + log_lo * (log_lo - log_co)

        close_vol = log_cc_sq.rolling(window=window, center=False).sum() * (1.0 / (window - 1.0))
        open_vol = log_oc_sq.rolling(window=window, center=False).sum() * (1.0 / (window - 1.0))
        window_rs = rs.rolling(window=window, center=False).sum() * (1.0 / (window - 1.0))

        k = 0.34 / (1.34 + (window + 1) / (window - 1))

        result = (open_vol + k * close_vol + (1 - k) * window_rs).apply(np.sqrt) * math.sqrt(trading_periods)

        if clean:
            return result.dropna()
        else:
            return result


## Charts and visualisations go here


def plot_event_context(event_ts, data_full_features, data_val_features,
                       y_true_series, y_proba_series, y_pred_binary_series,
                       window_hours_before=48, window_hours_after=24,
                       features_to_plot=None, time_to_expiry_col='time_to_exp1_hr', # Added this parameter
                       title_prefix="Event Context", optimal_f1_thresh=0.5): # Added optimal_f1_thresh
    """
    Plots the price action and selected features around a specific event timestamp,
    with time_to_exp1_hr on a secondary y-axis in the first panel.

    Args:
        event_ts (pd.Timestamp): The timestamp of the event (FN or FP).
        data_full_features (pd.DataFrame): DataFrame with all features (including OHLC, time_to_expiry_col)
                                           and DatetimeIndex. This is `features_sliced`.
        data_val_features (pd.DataFrame): DataFrame with features used by the model for validation.
                                          This is `X_val_final`.
        y_true_series (pd.Series): True labels for the validation period.
        y_proba_series (pd.Series): Predicted probabilities for the validation period.
        y_pred_binary_series (pd.Series): Binary predictions for the validation period.
        window_hours_before (int): How many hours before the event to plot.
        window_hours_after (int): How many hours after the event to plot.
        features_to_plot (list, optional): List of feature names from data_val_features to plot.
        time_to_expiry_col (str): Name of the column for 'time to expiration'.
        title_prefix (str): Prefix for the plot title.
        optimal_f1_thresh (float): The decision threshold.
    """
    start_plot_ts = event_ts - pd.Timedelta(hours=window_hours_before)
    end_plot_ts = event_ts + pd.Timedelta(hours=window_hours_after)

    # Slice data for plotting period from the DataFrame that has OHLC and time_to_expiry_col
    plot_data_full = data_full_features.loc[start_plot_ts:end_plot_ts].copy()

    # Slice feature data for the model and probabilities from the validation set data
    plot_data_model_feats = data_val_features.loc[start_plot_ts:end_plot_ts].copy()
    plot_y_true = y_true_series.loc[start_plot_ts:end_plot_ts].copy()
    plot_y_proba = y_proba_series.loc[start_plot_ts:end_plot_ts].copy()
    plot_y_pred_binary = y_pred_binary_series.loc[start_plot_ts:end_plot_ts].copy()

    if plot_data_full.empty:
        print(f"No data (from data_full_features) to plot for event at {event_ts}")
        return

    num_feature_plots = 0
    if features_to_plot:
        features_to_plot = [f for f in features_to_plot if f in plot_data_model_feats.columns]
        num_feature_plots = len(features_to_plot)

    n_subplots = 2 + (1 if num_feature_plots > 0 else 0)
    fig, axes = plt.subplots(n_subplots, 1, figsize=(18, 5 * n_subplots), sharex=True)
    if n_subplots == 1:
        axes = [axes]

    # --- Plot 1: OHLC, Event Marker, and Time to Expiry ---
    ax_ohlc = axes[0]
    ohlc_cols = ['o', 'h', 'l', 'c']
    event_true_label = y_true_series.get(event_ts, 'N/A')
    event_pred_label = y_pred_binary_series.get(event_ts, 'N/A')
    title_info = f"{title_prefix} at {event_ts.strftime('%Y-%m-%d %H:%M')} (True: {event_true_label}, Pred: {event_pred_label})"

    if all(col in plot_data_full.columns for col in ohlc_cols):
        line_close, = ax_ohlc.plot(plot_data_full.index, plot_data_full['c'], label='Close', color='blue', linewidth=1.2)
        fill_hl = ax_ohlc.fill_between(plot_data_full.index, plot_data_full['l'], plot_data_full['h'],
                                       alpha=0.2, color='grey', label='High-Low Range')
        ax_ohlc.set_ylabel('Price', color='blue')
        ax_ohlc.tick_params(axis='y', labelcolor='blue')
        ax_ohlc.set_title(title_info)
        current_legends = [line_close, fill_hl]
    else:
        ax_ohlc.set_title(f"{title_info} (OHLC data missing)")
        current_legends = []

    ax_ohlc.axvline(event_ts, color='red', linestyle='--', linewidth=1.5, label=f'Event: {event_ts.strftime("%H:%M")}')
    current_legends.append(ax_ohlc.lines[-1]) # Add event line to legend items

    # Secondary Y-axis for time_to_exp1_hr
    if time_to_expiry_col in plot_data_full.columns:
        ax_tte = ax_ohlc.twinx()
        line_tte, = ax_tte.plot(plot_data_full.index, plot_data_full[time_to_expiry_col],
                     label=time_to_expiry_col, color='orange', linestyle=':', linewidth=1.5, alpha=0.8)
        ax_tte.set_ylabel(time_to_expiry_col, color='orange')
        ax_tte.tick_params(axis='y', labelcolor='orange')
        # Invert y-axis if time_to_expiry decreases over time (typical)
        if plot_data_full[time_to_expiry_col].iloc[0] > plot_data_full[time_to_expiry_col].iloc[-1]:
             ax_tte.invert_yaxis()
        current_legends.append(line_tte)
    else:
        print(f"Warning: Column '{time_to_expiry_col}' not found in data_full_features for plotting.")

    # Combine legends from both y-axes for the first subplot
    ax_ohlc.legend(handles=current_legends, loc='upper left')
    ax_ohlc.grid(True, alpha=0.3)


    # --- Plot 2: Predicted Probability ---
    ax_proba = axes[1]
    if not plot_y_proba.empty:
        ax_proba.plot(plot_y_proba.index, plot_y_proba, label='Predicted Proba (Class 1)', color='green', marker='.', markersize=3)
        ax_proba.axhline(optimal_f1_thresh, color='purple', linestyle=':', linewidth=1, label=f'Optimal Thresh ({optimal_f1_thresh:.3f})')
        ax_proba.axhline(0.5, color='grey', linestyle=':', linewidth=1, label='0.5 Thresh')
        ax_proba.set_ylabel('Probability')
        ax_proba.set_ylim(-0.05, 1.05) # Give a little padding
        ax_proba.legend(loc='upper left')
    ax_proba.axvline(event_ts, color='red', linestyle='--', linewidth=1.5)
    ax_proba.grid(True, alpha=0.3)

    # --- Plot 3: Selected Features (Optional) ---
    if num_feature_plots > 0 and len(axes) > 2: # Check if axes[2] exists
        ax_feat = axes[2]
        for i, feature_name in enumerate(features_to_plot):
            if feature_name in plot_data_model_feats.columns:
                feat_series = plot_data_model_feats[feature_name]
                # Normalize each feature for better visualization on the same axis
                # This is a simple min-max normalization for plotting purposes only
                if not feat_series.empty and feat_series.notna().any(): # Check if series is not empty and has non-NaNs
                    min_val = feat_series.min()
                    max_val = feat_series.max()
                    if max_val > min_val:
                        feat_series_normalized = (feat_series - min_val) / (max_val - min_val)
                        ax_feat.plot(feat_series_normalized.index, feat_series_normalized, label=f"{feature_name} (norm.)", marker='.', markersize=2, linestyle='-', alpha=0.7)
                    else: # Plot as is if all values are the same (or only one point)
                        ax_feat.plot(feat_series.index, feat_series, label=feature_name, marker='.', markersize=2, linestyle='-', alpha=0.7)
                else: # Plot as is if cannot normalize
                     ax_feat.plot(feat_series.index, feat_series, label=feature_name, marker='.', markersize=2, linestyle='-', alpha=0.7)


        ax_feat.set_ylabel('Normalized Feature Values')
        ax_feat.legend(loc='upper left', fontsize='small')
        ax_feat.axvline(event_ts, color='red', linestyle='--', linewidth=1.5)
        ax_feat.grid(True, alpha=0.3)
        ax_feat.set_ylim(-0.1, 1.1) # For normalized values

    # Common X-axis formatting
    for ax_idx, ax in enumerate(axes):
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%m-%d %H:%M'))
        # Adjust locator interval based on total window size
        total_window_hours = window_hours_before + window_hours_after
        hour_interval = max(1, total_window_hours // 8) # Aim for ~8 ticks
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=hour_interval))
        if ax_idx < len(axes) -1 : # Hide x-tick labels for all but the bottom plot
            ax.tick_params(axis='x', labelbottom=False)

    fig.autofmt_xdate(rotation=45, ha='right')
    # plt.tight_layout() # Can sometimes cause issues with twinx, adjust manually if needed
    fig.subplots_adjust(hspace=0.1) # Reduce space between subplots since x-axis is shared
    plt.show()





# Additional visualization
import matplotlib.pyplot as plt
def plot_error_analysis_UNUSED(res):
    error_analysis = analyze_prediction_errors(res)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Upside error percentiles
    for t in error_analysis['time_period']:
        data = error_analysis[error_analysis['time_period'] == t].iloc[0]
        percentiles = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
        values = [data[f'upside_p{q:.2f}'] for q in percentiles]
        axes[0].plot(percentiles, values, label=f'{t}h', marker='o')
    axes[0].axhline(0, color='gray', linestyle='--')
    axes[0].set_title('Upside Error Percentiles')
    axes[0].set_xlabel('Percentile')
    axes[0].set_ylabel('Prediction Error')
    axes[0].legend()
    
    # Downside error percentiles
    for t in error_analysis['time_period']:
        data = error_analysis[error_analysis['time_period'] == t].iloc[0]
        percentiles = [0.01, 0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99]
        values = [data[f'downside_p{q:.2f}'] for q in percentiles]
        axes[1].plot(percentiles, values, label=f'{t}h', marker='o')
    axes[1].axhline(0, color='gray', linestyle='--')
    axes[1].set_title('Downside Error Percentiles')
    axes[1].set_xlabel('Percentile')
    axes[1].legend()
    
    plt.tight_layout()
    plt.show()

def regression_validation_stats(
    y_true,
    y_pred,
    X_val_final,
    combined_df,
    feature_names,
    model,
    time_to_expiry_col='time_to_exp1_hr',
    actual_high_price_col='max_p1',
    print_top_n_features=20,
    print_stats=True,
    X_val=None
):
    """
    Compute and print regression validation statistics, price error metrics, TTE bucket stats (for both price and returns), and feature importances.

    Returns a dictionary with all results.
    """

    print('running stats')
    print(f"[DEBUG] X_val_final columns: {list(X_val_final.columns)}")
    print(f"[DEBUG] time_to_expiry_col requested: '{time_to_expiry_col}'")

    stats = {}
    stats['mae'] = mean_absolute_error(y_true, y_pred)
    stats['mse'] = mean_squared_error(y_true, y_pred)
    stats['rmse'] = np.sqrt(stats['mse'])
    stats['r2'] = r2_score(y_true, y_pred)

    # --- 2. Price error metrics ---
    prev_close = combined_df.loc[X_val_final.index, 'c']
    actual_high = combined_df.loc[X_val_final.index, actual_high_price_col]
    pred_high = prev_close * (1 + y_pred)
    price_error = pred_high - actual_high
    price_abs_error = np.abs(price_error)
    price_pct_error = np.abs(price_error / actual_high.replace(0, np.nan))

    stats['mae_price'] = price_abs_error.mean()
    stats['rmse_price'] = np.sqrt(np.mean(price_error**2))
    stats['mape_price'] = price_pct_error.mean()
    stats['mean_price_error'] = price_error.mean()

    # --- 3. Under/overprediction ---
    under = np.where(price_error < 0, -price_error, 0)
    over = np.where(price_error > 0, price_error, 0)
    stats['mean_underprediction'] = under[under > 0].mean() if np.any(under > 0) else 0
    stats['mean_overprediction'] = over[over > 0].mean() if np.any(over > 0) else 0
    stats['count_under'] = int((under > 0).sum())
    stats['count_over'] = int((over > 0).sum())
    stats['percent_under'] = 100 * stats['count_under'] / len(price_error)
    stats['percent_over'] = 100 * stats['count_over'] / len(price_error)

    # --- 4. Error profile by TTE bucket (Price) ---
    tte = X_val.loc[X_val_final.index, time_to_expiry_col] if (X_val is not None and time_to_expiry_col in X_val.columns) else None

    tte_bucket = None
    error_profile = None
    if tte is not None:
        print(f"[DEBUG] Found '{time_to_expiry_col}' in X_val, proceeding with TTE bucketing (price).")
        bins = [0, 6, 12, 18, 24, np.inf]
        labels = ['Up to 6h', 'Up to 12h', 'Up to 18h', 'Up to 24h', 'Over 24h']
        tte_bucket = pd.cut(tte, bins=bins, labels=labels, right=True)
        df = pd.DataFrame({
            'tte_bucket': tte_bucket,
            'price_error': price_error,
            'price_abs_error': price_abs_error,
            'under': under,
            'over': over
        })
        error_profile = df.groupby('tte_bucket', observed=True).agg(
            count=('price_abs_error', 'count'),
            mae_price=('price_abs_error', 'mean'),
            rmse_price=('price_error', lambda x: np.sqrt(np.mean(x**2))),
            mean_price_error=('price_error', 'mean'),
            mean_underprediction=('under', lambda x: x[x > 0].mean() if (x > 0).any() else 0),
            mean_overprediction=('over', lambda x: x[x > 0].mean() if (x > 0).any() else 0),
            count_under=('under', lambda x: (x > 0).sum()),
            count_over=('over', lambda x: (x > 0).sum())
        ).reset_index()
        stats['error_profile_by_tte_price'] = error_profile
    else:
        print('[DEBUG] tte missing, skipping error profile by TTE (price).')

    # --- 5. Error profile by TTE bucket (Returns) ---
    tte_bucket_returns = None
    error_profile_returns = None
    if tte is not None:
        print(f"[DEBUG] Found '{time_to_expiry_col}' in X_val, proceeding with TTE bucketing (returns).")
        bins = [0, 6, 12, 18, 24, np.inf]
        labels = ['Up to 6h', 'Up to 12h', 'Up to 18h', 'Up to 24h', 'Over 24h']
        tte_bucket_returns = pd.cut(tte, bins=bins, labels=labels, right=True)
        df_ret = pd.DataFrame({
            'tte_bucket': tte_bucket_returns,
            'y_true': y_true,
            'y_pred': y_pred,
            'return_error': y_pred - y_true,
            'abs_return_error': np.abs(y_pred - y_true)
        })
        error_profile_returns = df_ret.groupby('tte_bucket', observed=True).agg(
            count=('abs_return_error', 'count'),
            mae_return=('abs_return_error', 'mean'),
            rmse_return=('return_error', lambda x: np.sqrt(np.mean(x**2))),
            mean_return_error=('return_error', 'mean'),
            mean_underprediction=('return_error', lambda x: x[x < 0].mean() if (x < 0).any() else 0),
            mean_overprediction=('return_error', lambda x: x[x > 0].mean() if (x > 0).any() else 0),
            count_under=('return_error', lambda x: (x < 0).sum()),
            count_over=('return_error', lambda x: (x > 0).sum())
        ).reset_index()
        stats['error_profile_by_tte_returns'] = error_profile_returns
    else:
        print('[DEBUG] tte missing, skipping error profile by TTE (returns).')

    # --- 6. Feature importances ---
    importances = None
    if hasattr(model, 'feature_importances_'):
        importances = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False)
        stats['feature_importances'] = importances

    # --- Print summary ---
    if print_stats:
        print("\n--- Regression Metrics (Returns) ---")
        print(f"MAE:  {stats['mae']:.6f}")
        print(f"RMSE: {stats['rmse']:.6f}")
        print(f"R2:   {stats['r2']:.4f}")

        print("\n--- Price Error Metrics ---")
        print(f"MAE (price):  {stats['mae_price']:.2f}")
        print(f"RMSE (price): {stats['rmse_price']:.2f}")
        print(f"MAPE (price): {stats['mape_price']:.2%}")
        print(f"Mean price error (bias): {stats['mean_price_error']:.2f}")

        print("\n--- Under/Overprediction (Price) ---")
        print(f"Mean underprediction: {stats['mean_underprediction']:.2f} ({stats['count_under']} samples, {stats['percent_under']:.1f}%)")
        print(f"Mean overprediction:  {stats['mean_overprediction']:.2f} ({stats['count_over']} samples, {stats['percent_over']:.1f}%)")

        if error_profile is not None:
            print("\n--- Error Profile by Time-To-Expiry (Price) ---")
            print(error_profile.to_string(index=False, float_format='%.2f'))

        if error_profile_returns is not None:
            print("\n--- Error Profile by Time-To-Expiry (Returns) ---")
            print(error_profile_returns.to_string(index=False, float_format='%.4f'))

        if importances is not None:
            print(f"\n--- Top {print_top_n_features} Feature Importances ---")
            print(importances.head(print_top_n_features).to_string(index=False))

    return stats


def binary_classification_validation_stats(
    y_true,
    y_pred_proba,
    X_val_final,
    combined_df=None,
    feature_names=None,
    model=None,
    print_top_n_features=20,
    print_stats=True,
    target_name=None
):
    """
    Compute and print binary classification validation statistics, including threshold optimization,
    confusion matrices, ROC/PR AUC, feature importances, and TTE-bucketed breakdowns for tail event stats.

    Returns a dictionary with all results.
    """
    import numpy as np
    import pandas as pd
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
        average_precision_score, confusion_matrix, classification_report, log_loss, brier_score_loss, precision_recall_curve
    )

    stats = {}

    # --- ROC AUC, PR AUC, Log Loss, Brier Score ---
    stats['roc_auc'] = roc_auc_score(y_true, y_pred_proba)
    stats['pr_auc'] = average_precision_score(y_true, y_pred_proba)
    stats['log_loss'] = log_loss(y_true, y_pred_proba)
    stats['brier_score'] = brier_score_loss(y_true, y_pred_proba)

    # --- Threshold Optimization (F1) ---
    precisions, recalls, thresholds = precision_recall_curve(y_true, y_pred_proba)
    f1s = 2 * (precisions[:-1] * recalls[:-1]) / (precisions[:-1] + recalls[:-1] + 1e-12)
    optimal_idx = np.argmax(f1s)
    optimal_f1_thresh = thresholds[optimal_idx] if len(thresholds) > 0 else 0.5

    # --- Metrics at Default (0.5) and Optimal F1 Threshold ---
    for thresh, label in zip([0.5, optimal_f1_thresh], ['default', 'optimal_f1']):
        y_pred = (y_pred_proba >= thresh).astype(int)
        stats[f'accuracy_{label}'] = accuracy_score(y_true, y_pred)
        stats[f'precision_{label}'] = precision_score(y_true, y_pred, zero_division=0)
        stats[f'recall_{label}'] = recall_score(y_true, y_pred, zero_division=0)
        stats[f'f1_{label}'] = f1_score(y_true, y_pred, zero_division=0)
        stats[f'confusion_matrix_{label}'] = confusion_matrix(y_true, y_pred).tolist()
        stats[f'classification_report_{label}'] = classification_report(y_true, y_pred, zero_division=0, output_dict=True)

    stats['optimal_f1_threshold'] = float(optimal_f1_thresh)

    # --- Feature Importances ---
    if model is not None and feature_names is not None:
        if hasattr(model, 'feature_importances_'):
            importances = pd.DataFrame({
                'feature': feature_names,
                'importance': model.feature_importances_
            }).sort_values('importance', ascending=False)
            stats['feature_importances'] = importances
            if print_stats:
                print(f"\n--- Top {print_top_n_features} Feature Importances ---")
                print(importances.head(print_top_n_features).to_string(index=False))

    # --- PR Curve Data ---
    stats['precision_recall_curve'] = {
        'precisions': precisions.tolist(),
        'recalls': recalls.tolist(),
        'thresholds': thresholds.tolist()
    }

    # --- TTE Bucketing and Tail Event Stats ---
    if combined_df is not None:
        # Try to get TTE from X_val_final or combined_df
        tte = None
        if 'time_to_exp1_hr' in X_val_final.columns:
            tte = X_val_final['time_to_exp1_hr']
        elif 'time_to_exp1_hr' in combined_df.columns:
            tte = combined_df.loc[X_val_final.index, 'time_to_exp1_hr']

        # Try to get tail_event_up and tail_magnitude if present
        tail_event_up = combined_df.loc[X_val_final.index, 'tail_event_up'] if 'tail_event_up' in combined_df.columns else None
        tail_magnitude = combined_df.loc[X_val_final.index, 'tail_magnitude'] if 'tail_magnitude' in combined_df.columns else None

        # Use optimal F1 threshold for predictions
        y_pred = (y_pred_proba >= optimal_f1_thresh).astype(int)

        if tte is not None:
            bins = [0, 6, 12, 18, 24, np.inf]
            labels = ['Up to 6h', 'Up to 12h', 'Up to 18h', 'Up to 24h', 'Over 24h']
            tte_bucket = pd.cut(tte, bins=bins, labels=labels, right=True)
            df = pd.DataFrame({
                'tte_bucket': tte_bucket,
                'y_true': y_true,
                'y_pred': y_pred,
            })
            if tail_event_up is not None:
                df['tail_event_up'] = tail_event_up.values
            if tail_magnitude is not None:
                df['tail_magnitude'] = tail_magnitude.values

            # Group by TTE bucket and compute stats
            agg_dict = {
                'y_true': ['count', 'sum', 'mean'],
                'y_pred': ['sum', 'mean'],
            }
            if tail_event_up is not None:
                agg_dict['tail_event_up'] = ['sum', 'mean']
            if tail_magnitude is not None:
                agg_dict['tail_magnitude'] = ['mean', 'max', 'min']

            error_profile = df.groupby('tte_bucket', observed=True).agg(agg_dict)
            # Flatten columns
            error_profile.columns = ['_'.join([c for c in col if c]) for col in error_profile.columns.values]
            error_profile = error_profile.reset_index()

            # Add classification metrics per bucket
            per_bucket_metrics = []
            for bucket in error_profile['tte_bucket']:
                mask = df['tte_bucket'] == bucket
                if mask.sum() == 0:
                    per_bucket_metrics.append({'tte_bucket': bucket})
                    continue
                y_true_b = df.loc[mask, 'y_true']
                y_pred_b = df.loc[mask, 'y_pred']
                metrics = {
                    'tte_bucket': bucket,
                    'accuracy': accuracy_score(y_true_b, y_pred_b),
                    'precision': precision_score(y_true_b, y_pred_b, zero_division=0),
                    'recall': recall_score(y_true_b, y_pred_b, zero_division=0),
                    'f1': f1_score(y_true_b, y_pred_b, zero_division=0),
                }
                per_bucket_metrics.append(metrics)
            per_bucket_metrics_df = pd.DataFrame(per_bucket_metrics)
            error_profile = pd.merge(error_profile, per_bucket_metrics_df, on='tte_bucket', how='left')

            stats['tte_bucket_stats'] = error_profile

            if print_stats:
                print("\n--- TTE Bucketed Tail Event & Classification Stats ---")
                print(error_profile.to_string(index=False, float_format='%.3f'))

    return stats

def evaluate_regression_model(
    model,
    X_val_final,
    y_val_target,
    combined_df,
    price_col='c',
    actual_high_price_col='h',
    time_to_expiry_col=None,
    X_val=None,
    print_sample_rows=5,
    print_stats=True,
    reference_logret_up=None,
    reference_logret_down=None,
    label="Set"
):
    """
    Evaluate regression model on a given set, reporting both return and price-based metrics.
    Also compares to empirical percentiles (5th, 30th, 50th, 95th) for up/down using combined_df.
    Returns a dict with all computed metrics and the val_results_df DataFrame.
    """
    import pandas as pd

    results = {}

    # --- 1. Predict returns ---
    y_pred_val = model.predict(X_val_final)
    results['y_pred_val'] = y_pred_val

    # --- 2. Return-based metrics ---
    mae_ret = mean_absolute_error(y_val_target, y_pred_val)
    rmse_ret = np.sqrt(mean_squared_error(y_val_target, y_pred_val))
    r2_ret = r2_score(y_val_target, y_pred_val)
    results['mae_return'] = mae_ret
    results['rmse_return'] = rmse_ret
    results['r2_return'] = r2_ret

    # --- 3. Price-based metrics ---
    prev_close = combined_df.loc[X_val_final.index, price_col]
    actual_high = combined_df.loc[X_val_final.index, actual_high_price_col]
    pred_high = prev_close * (1 + y_pred_val)
    price_error = pred_high - actual_high

    val_results_df = pd.DataFrame({
        'prev_close': prev_close,
        'true_return_pct': y_val_target,
        'pred_return_pct': y_pred_val,
        'actual_high_price': actual_high,
        'predicted_high_price': pred_high,
        'price_error': price_error,
        'price_abs_error': np.abs(price_error)
    }, index=X_val_final.index)

    # --- 4. Empirical Percentile Reference Baselines (using actual column names) ---
    # Mapping: percentile -> (up_col, down_col)
    empirical_map = {
        5:   ('emp_pct_5_logret_h_pc', 'emp_pct_5_logret_l_pc'),
        30:  ('emp_pct_30_logret_h_pc', 'emp_pct_30_logret_l_pc'),
        50:  ('emp_pct_50_logret_h_pc', 'emp_pct_50_logret_l_pc'),
        95:  ('emp_pct_95_logret_h_pc', 'emp_pct_95_logret_l_pc'),
    }
    percentiles = [5, 30, 50, 95]
    for p in percentiles:
        col_up, col_down = empirical_map[p]
        # Up (high)
        if col_up in combined_df.columns:
            ref_up = combined_df.loc[X_val_final.index, col_up]
            ref_up_pred_high = prev_close * (1 + ref_up)
            ref_up_error = ref_up_pred_high - actual_high
            results[f'emp_p{p:02d}_logret_up_mae_price'] = ref_up_error.abs().mean()
            results[f'emp_p{p:02d}_logret_up_rmse_price'] = np.sqrt((ref_up_error ** 2).mean())
            results[f'emp_p{p:02d}_logret_up_mae_return'] = mean_absolute_error(y_val_target, ref_up)
            results[f'emp_p{p:02d}_logret_up_rmse_return'] = np.sqrt(mean_squared_error(y_val_target, ref_up))
        # Down (low, if 'l' exists)
        if col_down in combined_df.columns and 'l' in combined_df.columns:
            ref_down = combined_df.loc[X_val_final.index, col_down]
            actual_low = combined_df.loc[X_val_final.index, 'l']
            ref_down_pred_low = prev_close * (1 + ref_down)
            ref_down_error = ref_down_pred_low - actual_low
            results[f'emp_p{p:02d}_logret_down_mae_price'] = ref_down_error.abs().mean()
            results[f'emp_p{p:02d}_logret_down_rmse_price'] = np.sqrt((ref_down_error ** 2).mean())
            results[f'emp_p{p:02d}_logret_down_mae_return'] = mean_absolute_error(y_val_target, ref_down)
            results[f'emp_p{p:02d}_logret_down_rmse_return'] = np.sqrt(mean_squared_error(y_val_target, ref_down))

    # --- 5. Reference logret_up/down (if provided) ---
    ref_up_mae = ref_up_rmse = ref_down_mae = ref_down_rmse = None
    ref_up_mae_ret = ref_up_rmse_ret = None
    if reference_logret_up is not None:
        ref_up = reference_logret_up.reindex(val_results_df.index)
        ref_up_pred_high = prev_close * (1 + ref_up)
        ref_up_error = ref_up_pred_high - actual_high
        ref_up_mae = ref_up_error.abs().mean()
        ref_up_rmse = np.sqrt((ref_up_error ** 2).mean())
        ref_up_mae_ret = mean_absolute_error(y_val_target, ref_up)
        ref_up_rmse_ret = np.sqrt(mean_squared_error(y_val_target, ref_up))
        results['reference_logret_up_mae_price'] = ref_up_mae
        results['reference_logret_up_rmse_price'] = ref_up_rmse
        results['reference_logret_up_mae_return'] = ref_up_mae_ret
        results['reference_logret_up_rmse_return'] = ref_up_rmse_ret
    if reference_logret_down is not None and 'l' in combined_df.columns:
        ref_down = reference_logret_down.reindex(val_results_df.index)
        actual_low = combined_df.loc[X_val_final.index, 'l']
        ref_down_pred_low = prev_close * (1 + ref_down)
        ref_down_error = ref_down_pred_low - actual_low
        ref_down_mae = ref_down_error.abs().mean()
        ref_down_rmse = np.sqrt((ref_down_error ** 2).mean())
        results['reference_logret_down_mae_price'] = ref_down_mae
        results['reference_logret_down_rmse_price'] = ref_down_rmse

    # --- 6. Model metrics ---
    mae_price = val_results_df['price_abs_error'].mean()
    rmse_price = np.sqrt((val_results_df['price_error'] ** 2).mean())
    results['mae_price'] = mae_price
    results['rmse_price'] = rmse_price

    # --- 7. Tabular summary ---
    summary_rows = [
        {'Metric': 'MAE (Return)', 'Model': mae_ret},
        {'Metric': 'RMSE (Return)', 'Model': rmse_ret},
        {'Metric': 'R2 (Return)', 'Model': r2_ret},
        {'Metric': 'MAE (Price)', 'Model': mae_price},
        {'Metric': 'RMSE (Price)', 'Model': rmse_price},
    ]
    # Add empirical percentiles to summary
    for p in percentiles:
        summary_rows.append({
            'Metric': f'MAE (Price) Emp p{p:02d} Up',
            'Model': None,
            'Empirical': results.get(f'emp_p{p:02d}_logret_up_mae_price')
        })
        summary_rows.append({
            'Metric': f'RMSE (Price) Emp p{p:02d} Up',
            'Model': None,
            'Empirical': results.get(f'emp_p{p:02d}_logret_up_rmse_price')
        })
        summary_rows.append({
            'Metric': f'MAE (Price) Emp p{p:02d} Down',
            'Model': None,
            'Empirical': results.get(f'emp_p{p:02d}_logret_down_mae_price')
        })
        summary_rows.append({
            'Metric': f'RMSE (Price) Emp p{p:02d} Down',
            'Model': None,
            'Empirical': results.get(f'emp_p{p:02d}_logret_down_rmse_price')
        })

    # Add reference logret up/down to summary
    summary_rows.append({
        'Metric': 'MAE (Price) Reference Up',
        'Model': None,
        'Empirical': results.get('reference_logret_up_mae_price')
    })
    summary_rows.append({
        'Metric': 'RMSE (Price) Reference Up',
        'Model': None,
        'Empirical': results.get('reference_logret_up_rmse_price')
    })
    summary_rows.append({
        'Metric': 'MAE (Price) Reference Down',
        'Model': None,
        'Empirical': results.get('reference_logret_down_mae_price')
    })
    summary_rows.append({
        'Metric': 'RMSE (Price) Reference Down',
        'Model': None,
        'Empirical': results.get('reference_logret_down_rmse_price')
    })

    summary_df = pd.DataFrame(summary_rows)
    # Compute relative improvement (positive = model is better)
    def rel_impr(model, baseline):
        if model is None or baseline is None:
            return None
        return (baseline - model) / baseline * 100 if baseline != 0 else None

    # Add relative improvement columns for each empirical reference
    for p in percentiles:
        summary_df[f'Model vs Emp p{p:02d} Up (%)'] = summary_df.apply(
            lambda row: rel_impr(row['Model'], results.get(f'emp_p{p:02d}_logret_up_mae_price')) if row['Metric'] == 'MAE (Price)' else None, axis=1
        )
        summary_df[f'Model vs Emp p{p:02d} Down (%)'] = summary_df.apply(
            lambda row: rel_impr(row['Model'], results.get(f'emp_p{p:02d}_logret_down_mae_price')) if row['Metric'] == 'MAE (Price)' else None, axis=1
        )
    summary_df['Model vs Reference Up (%)'] = summary_df.apply(
        lambda row: rel_impr(row['Model'], results.get('reference_logret_up_mae_price')) if row['Metric'] == 'MAE (Price)' else None, axis=1
    )
    summary_df['Model vs Reference Down (%)'] = summary_df.apply(
        lambda row: rel_impr(row['Model'], results.get('reference_logret_down_mae_price')) if row['Metric'] == 'MAE (Price)' else None, axis=1
    )

    if print_stats:
        print(f"\n--- {label} Regression Metrics Comparison ---")
        print(summary_df.to_string(index=False, float_format="%.4f"))
        print("\n(Positive % means model is better than baseline)")

    results['summary_df'] = summary_df

    # --- 8. Print sample rows ---
    if print_sample_rows > 0:
        print(f"\nSample of {label} Predictions (rounded):")
        display_cols = ['prev_close', 'true_return_pct', 'pred_return_pct', 'actual_high_price', 'predicted_high_price', 'price_error']
        print(val_results_df[display_cols].head(print_sample_rows).to_string(formatters={
            'prev_close': "{:.0f}".format,
            'true_return_pct': "{:.4%}".format,
            'pred_return_pct': "{:.4%}".format,
            'actual_high_price': "{:.0f}".format,
            'predicted_high_price': "{:.0f}".format,
            'price_error': "{:.0f}".format,
        }))

    results['val_results_df'] = val_results_df
    return results


def analyze_regression_results(
    model,
    X_val_final,
    y_val_target,
    combined_df,
    price_col='c',
    actual_high_price_col='h',
    time_to_expiry_col=None,
    X_val=None,
    print_sample_rows=5,
    print_stats=True,
    reference_logret_up=None,
    reference_logret_down=None,
    label="Initial Model"
):
    """
    Analyze regression results: metrics, price translation, error profile, plots.
    """
    import pandas as pd
    import numpy as np
    import matplotlib.pyplot as plt
    import seaborn as sns

    results = {}
    y_pred_val = model.predict(X_val_final)
    results['mae'] = mae = np.mean(np.abs(y_val_target - y_pred_val))
    results['rmse'] = rmse = np.sqrt(np.mean((y_val_target - y_pred_val) ** 2))
    results['r2'] = r2 = 1 - np.sum((y_val_target - y_pred_val) ** 2) / np.sum((y_val_target - np.mean(y_val_target)) ** 2)
    if print_stats:
        print(f"\n--- {label} Validation Set Regression Metrics (Percentage Returns) ---")
        print(f"  MAE: {mae:.4f}")
        print(f"  RMSE: {rmse:.4f}")
        print(f"  R2: {r2:.4f}")

    # Price translation
    prev_close_prices_val = combined_df.loc[X_val_final.index, price_col]
    actual_high_prices_val = combined_df.loc[X_val_final.index, actual_high_price_col]
    val_results_df = pd.DataFrame({
        'index': X_val_final.index,
        'prev_close': prev_close_prices_val.values,
        'true_return_pct': y_val_target.values,
        'pred_return_pct': y_pred_val,
        'actual_high_price': actual_high_prices_val.values,
        'predicted_high_price': prev_close_prices_val.values * (1 + y_pred_val)
    }).set_index('index')
    val_results_df['price_error'] = val_results_df['predicted_high_price'] - val_results_df['actual_high_price']
    val_results_df['price_abs_error'] = val_results_df['price_error'].abs()
    results['val_results_df'] = val_results_df

    if print_stats:
        print("\n  Sample of Validation Price Predictions and Actuals (prices rounded to 0 decimal places):")
        cols_to_display = ['prev_close', 'true_return_pct', 'pred_return_pct', 'actual_high_price', 'predicted_high_price', 'price_error']
        formatters = {
            'prev_close': "{:.0f}".format,
            'true_return_pct': "{:.4%}".format,
            'pred_return_pct': "{:.4%}".format,
            'actual_high_price': "{:.0f}".format,
            'predicted_high_price': "{:.0f}".format,
            'price_error': "{:.0f}".format
        }
        print(val_results_df[cols_to_display].head(print_sample_rows).to_string(formatters=formatters))

    # --- Error profile by TTE (hour buckets 1-24) ---
    tte_bucket_col = None
    val_error_profile = None
    if time_to_expiry_col and X_val is not None and time_to_expiry_col in X_val.columns:
        tte_series = X_val.loc[val_results_df.index, time_to_expiry_col]
        # Integer hour buckets 1-24
        tte_hours = tte_series.round().astype(int)
        tte_hours = tte_hours.clip(lower=1, upper=24)
        val_results_df['tte_hour'] = tte_hours.values
        tte_bucket_col = 'tte_hour'

        # Determine if this is a "min" target (for low prediction, focus on overprediction)
        is_min_target = (
            'min' in actual_high_price_col.lower() or
            'min' in label.lower()
        )
        if is_min_target:
            # Overprediction: predicted low is higher than actual low (bad for min targets)
            val_results_df['overprediction_magnitude'] = np.where(val_results_df['price_error'] > 0, val_results_df['price_error'], 0)
            val_results_df['underprediction_magnitude'] = np.where(val_results_df['price_error'] < 0, -val_results_df['price_error'], 0)
        else:
            # Underprediction: predicted high is lower than actual high (bad for max targets)
            val_results_df['underprediction_magnitude'] = np.where(val_results_df['price_error'] < 0, -val_results_df['price_error'], 0)
            val_results_df['overprediction_magnitude'] = np.where(val_results_df['price_error'] > 0, val_results_df['price_error'], 0)

        # Group by hour bucket
        def r2_bucket(y_true, y_pred):
            if len(y_true) < 2:
                return np.nan
            ss_res = np.sum((y_true - y_pred) ** 2)
            ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
            return 1 - ss_res / ss_tot if ss_tot != 0 else np.nan

        grouped = val_results_df.groupby(tte_bucket_col, observed=True)
        val_error_profile = grouped.agg(
            count=('price_abs_error', 'count'),
            mae_price=('price_abs_error', 'mean'),
            rmse_price=('price_error', lambda x: np.sqrt(np.mean(x**2))),
            mean_price_error=('price_error', 'mean'),
            mean_underprediction_magnitude=('underprediction_magnitude', lambda x: x[x > 0].mean() if (x > 0).any() else 0),
            mean_overprediction_magnitude=('overprediction_magnitude', lambda x: x[x > 0].mean() if (x > 0).any() else 0),
            count_under=('underprediction_magnitude', lambda x: (x > 0).sum()),
            count_over=('overprediction_magnitude', lambda x: (x > 0).sum()),
            percent_under=('underprediction_magnitude', lambda x: 100 * (x > 0).sum() / len(x) if len(x) > 0 else 0),
            percent_over=('overprediction_magnitude', lambda x: 100 * (x > 0).sum() / len(x) if len(x) > 0 else 0),
            r2_bucket=('pred_return_pct', lambda x: r2_bucket(val_results_df.loc[x.index, 'true_return_pct'], x))
        ).reset_index()
        results['error_profile_by_tte_hour'] = val_error_profile

        if print_stats:
            print("\n  Validation Error Statistics by Time-to-Expiry Hour (Price Terms - rounded):")
            profile_formatters = {
                'mae_price': "{:.0f}".format,
                'rmse_price': "{:.0f}".format,
                'mean_price_error': "{:.0f}".format,
                'mean_underprediction_magnitude': "{:.0f}".format,
                'mean_overprediction_magnitude': "{:.0f}".format,
                'percent_under': "{:.1f}%".format,
                'percent_over': "{:.1f}%".format,
                'r2_bucket': "{:.3f}".format,
            }
            print(val_error_profile.to_string(formatters=profile_formatters, index=False))

    # --- Overall under/overprediction stats ---
    if tte_bucket_col:
        if is_min_target:
            overall_over = val_results_df['overprediction_magnitude']
            mask = overall_over > 0
            mean_over = overall_over[mask].mean() if mask.any() else 0
            count_over = mask.sum()
            percent_over = 100 * count_over / len(val_results_df)
            results['mean_overall_overprediction_magnitude'] = mean_over
            results['count_overall_overpredictions'] = count_over
            results['percent_overall_overpredictions'] = percent_over
            if print_stats:
                print(f"\n  Overall Validation - Mean Magnitude of Overprediction (when predicted > actual): {mean_over:.0f}")
                print(f"  Overall Validation - Count of Overpredictions: {count_over} ({percent_over:.2f}% of validation samples)")
        else:
            overall_under = val_results_df['underprediction_magnitude']
            mask = overall_under > 0
            mean_under = overall_under[mask].mean() if mask.any() else 0
            count_under = mask.sum()
            percent_under = 100 * count_under / len(val_results_df)
            results['mean_overall_underprediction_magnitude'] = mean_under
            results['count_overall_underpredictions'] = count_under
            results['percent_overall_underpredictions'] = percent_under
            if print_stats:
                print(f"\n  Overall Validation - Mean Magnitude of Underprediction (when actual > predicted): {mean_under:.0f}")
                print(f"  Overall Validation - Count of Underpredictions: {count_under} ({percent_under:.2f}% of validation samples)")

    # --- Charts (at the very end) ---
    if print_stats:
        return_errors = y_pred_val - y_val_target
        price_errors = val_results_df['price_error']

        plt.figure(figsize=(14, 6))
        plt.subplot(1, 2, 1)
        sns.histplot(return_errors, bins=50, kde=True, color='royalblue')
        plt.axvline(0, color='k', linestyle='--')
        plt.title("Error Histogram: Returns (Predicted - Actual)")
        plt.xlabel("Return Error")
        plt.ylabel("Frequency")
        plt.subplot(1, 2, 2)
        sns.histplot(price_errors, bins=50, kde=True, color='darkorange')
        plt.axvline(0, color='k', linestyle='--')
        plt.title("Error Histogram: Price (Predicted - Actual)")
        plt.xlabel("Price Error")
        plt.ylabel("Frequency")
        plt.tight_layout()
        plt.show()

    return results