"""Evaluation metrics for metabolic dysfunction modeling."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy import stats
from loguru import logger


def calculate_regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """Calculate comprehensive regression metrics.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        sample_weight: Optional sample weights
        
    Returns:
        Dictionary with metric values
    """
    # Remove NaN values
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]
    
    if sample_weight is not None:
        sample_weight_clean = sample_weight[mask]
    else:
        sample_weight_clean = None
    
    if len(y_true_clean) == 0:
        return {metric: np.nan for metric in [
            "rmse", "mae", "mape", "r2", "pearson_r", "spearman_r",
            "bias", "relative_bias", "concordance_cc"
        ]}
    
    # Basic metrics
    mse = mean_squared_error(y_true_clean, y_pred_clean, sample_weight=sample_weight_clean)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(y_true_clean, y_pred_clean, sample_weight=sample_weight_clean)
    
    # Percentage errors (avoid division by zero)
    mape = np.mean(np.abs((y_true_clean - y_pred_clean) / np.maximum(np.abs(y_true_clean), 1e-8))) * 100
    
    # R-squared
    r2 = r2_score(y_true_clean, y_pred_clean, sample_weight=sample_weight_clean)
    
    # Correlation coefficients
    if len(y_true_clean) > 1:
        pearson_r, _ = stats.pearsonr(y_true_clean, y_pred_clean)
        spearman_r, _ = stats.spearmanr(y_true_clean, y_pred_clean)
    else:
        pearson_r = np.nan
        spearman_r = np.nan
    
    # Bias metrics
    bias = np.mean(y_pred_clean - y_true_clean)
    relative_bias = bias / np.mean(np.abs(y_true_clean)) * 100
    
    # Concordance correlation coefficient
    concordance_cc = calculate_concordance_correlation(y_true_clean, y_pred_clean)
    
    return {
        "rmse": rmse,
        "mae": mae,
        "mape": mape,
        "r2": r2,
        "pearson_r": pearson_r,
        "spearman_r": spearman_r,
        "bias": bias,
        "relative_bias": relative_bias,
        "concordance_cc": concordance_cc,
        "n_points": len(y_true_clean),
    }


def calculate_concordance_correlation(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Calculate Lin's concordance correlation coefficient.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        
    Returns:
        Concordance correlation coefficient
    """
    if len(y_true) < 2:
        return np.nan
    
    # Pearson correlation coefficient
    r = np.corrcoef(y_true, y_pred)[0, 1]
    
    # Means
    mean_true = np.mean(y_true)
    mean_pred = np.mean(y_pred)
    
    # Variances
    var_true = np.var(y_true)
    var_pred = np.var(y_pred)
    
    # Concordance correlation coefficient
    numerator = 2 * r * np.sqrt(var_true) * np.sqrt(var_pred)
    denominator = var_true + var_pred + (mean_true - mean_pred) ** 2
    
    if denominator == 0:
        return np.nan
    
    return numerator / denominator


def evaluate_predictions(
    predictions_df: pd.DataFrame,
    target_columns: List[str],
    groupby_columns: Optional[List[str]] = None,
    prediction_suffix: str = "_pred",
) -> Dict:
    """Evaluate predictions with comprehensive metrics.
    
    Args:
        predictions_df: DataFrame with true and predicted values
        target_columns: Target columns to evaluate
        groupby_columns: Optional columns to group evaluation by
        prediction_suffix: Suffix for prediction columns
        
    Returns:
        Dictionary with evaluation results
    """
    results = {}
    
    # Overall evaluation
    overall_metrics = {}
    for target_col in target_columns:
        pred_col = f"{target_col}{prediction_suffix}"
        
        if target_col in predictions_df.columns and pred_col in predictions_df.columns:
            y_true = predictions_df[target_col].values
            y_pred = predictions_df[pred_col].values
            
            metrics = calculate_regression_metrics(y_true, y_pred)
            overall_metrics[target_col] = metrics
    
    results["overall"] = overall_metrics
    
    # Grouped evaluation
    if groupby_columns:
        for group_col in groupby_columns:
            if group_col not in predictions_df.columns:
                continue
            
            group_metrics = {}
            
            for group_value, group_df in predictions_df.groupby(group_col):
                group_value_metrics = {}
                
                for target_col in target_columns:
                    pred_col = f"{target_col}{prediction_suffix}"
                    
                    if target_col in group_df.columns and pred_col in group_df.columns:
                        y_true = group_df[target_col].values
                        y_pred = group_df[pred_col].values
                        
                        metrics = calculate_regression_metrics(y_true, y_pred)
                        group_value_metrics[target_col] = metrics
                
                group_metrics[str(group_value)] = group_value_metrics
            
            results[f"by_{group_col}"] = group_metrics
    
    return results


def calculate_calibration_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    n_bins: int = 10,
) -> Dict[str, float]:
    """Calculate calibration metrics for regression predictions.
    
    Args:
        y_true: True values
        y_pred: Predicted values
        n_bins: Number of bins for calibration
        
    Returns:
        Dictionary with calibration metrics
    """
    # Remove NaN values
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_true_clean = y_true[mask]
    y_pred_clean = y_pred[mask]
    
    if len(y_true_clean) < n_bins:
        return {"calibration_slope": np.nan, "calibration_intercept": np.nan}
    
    # Sort by predicted values
    sorted_indices = np.argsort(y_pred_clean)
    y_true_sorted = y_true_clean[sorted_indices]
    y_pred_sorted = y_pred_clean[sorted_indices]
    
    # Create bins
    bin_edges = np.linspace(0, len(y_true_sorted), n_bins + 1, dtype=int)
    
    bin_true_means = []
    bin_pred_means = []
    
    for i in range(n_bins):
        start_idx = bin_edges[i]
        end_idx = bin_edges[i + 1]
        
        if end_idx > start_idx:
            bin_true_mean = np.mean(y_true_sorted[start_idx:end_idx])
            bin_pred_mean = np.mean(y_pred_sorted[start_idx:end_idx])
            
            bin_true_means.append(bin_true_mean)
            bin_pred_means.append(bin_pred_mean)
    
    if len(bin_true_means) < 2:
        return {"calibration_slope": np.nan, "calibration_intercept": np.nan}
    
    # Fit calibration line
    calibration_slope, calibration_intercept, _, _, _ = stats.linregress(
        bin_pred_means, bin_true_means
    )
    
    return {
        "calibration_slope": calibration_slope,
        "calibration_intercept": calibration_intercept,
    }


def evaluate_time_series_predictions(
    predictions_df: pd.DataFrame,
    target_columns: List[str],
    time_column: str = "time_days",
    subject_column: str = "subject_id",
    prediction_suffix: str = "_pred",
) -> Dict:
    """Evaluate time series predictions with temporal metrics.
    
    Args:
        predictions_df: DataFrame with predictions
        target_columns: Target columns to evaluate
        time_column: Time column name
        subject_column: Subject identifier column
        prediction_suffix: Suffix for prediction columns
        
    Returns:
        Dictionary with time series evaluation results
    """
    results = {}
    
    # Overall time series metrics
    overall_metrics = {}
    
    for target_col in target_columns:
        pred_col = f"{target_col}{prediction_suffix}"
        
        if not (target_col in predictions_df.columns and pred_col in predictions_df.columns):
            continue
        
        # Calculate standard metrics
        y_true = predictions_df[target_col].values
        y_pred = predictions_df[pred_col].values
        metrics = calculate_regression_metrics(y_true, y_pred)
        
        # Time-specific metrics
        subject_metrics = []
        
        for subject_id, subject_df in predictions_df.groupby(subject_column):
            if len(subject_df) < 2:
                continue
            
            subject_df = subject_df.sort_values(time_column)
            
            y_true_subj = subject_df[target_col].values
            y_pred_subj = subject_df[pred_col].values
            
            # Skip if insufficient data
            if len(y_true_subj) < 2 or np.any(np.isnan(y_true_subj)) or np.any(np.isnan(y_pred_subj)):
                continue
            
            # Calculate trajectory metrics
            subj_metrics = calculate_trajectory_metrics(y_true_subj, y_pred_subj)
            subject_metrics.append(subj_metrics)
        
        # Aggregate subject metrics
        if subject_metrics:
            trajectory_metrics = {}
            for metric_name in subject_metrics[0].keys():
                values = [sm[metric_name] for sm in subject_metrics if not np.isnan(sm[metric_name])]
                if values:
                    trajectory_metrics[f"{metric_name}_mean"] = np.mean(values)
                    trajectory_metrics[f"{metric_name}_std"] = np.std(values)
                else:
                    trajectory_metrics[f"{metric_name}_mean"] = np.nan
                    trajectory_metrics[f"{metric_name}_std"] = np.nan
            
            metrics.update(trajectory_metrics)
        
        overall_metrics[target_col] = metrics
    
    results["time_series"] = overall_metrics
    
    # Evaluate by time periods
    if time_column in predictions_df.columns:
        time_periods = {
            "baseline": (0, 14),
            "early_intervention": (14, 60),
            "late_intervention": (60, float("inf")),
        }
        
        period_metrics = {}
        
        for period_name, (start_time, end_time) in time_periods.items():
            period_mask = (
                (predictions_df[time_column] >= start_time) &
                (predictions_df[time_column] < end_time)
            )
            
            if not period_mask.any():
                continue
            
            period_df = predictions_df[period_mask]
            period_results = evaluate_predictions(
                period_df, target_columns, prediction_suffix=prediction_suffix
            )
            
            period_metrics[period_name] = period_results["overall"]
        
        results["by_time_period"] = period_metrics
    
    return results


def calculate_trajectory_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    """Calculate metrics specific to trajectory prediction.
    
    Args:
        y_true: True trajectory values
        y_pred: Predicted trajectory values
        
    Returns:
        Dictionary with trajectory metrics
    """
    if len(y_true) < 2 or len(y_pred) < 2:
        return {
            "trend_correlation": np.nan,
            "endpoint_error": np.nan,
            "auc_error": np.nan,
            "plateau_detection": np.nan,
        }
    
    # Trend correlation (correlation of differences)
    true_diffs = np.diff(y_true)
    pred_diffs = np.diff(y_pred)
    
    if len(true_diffs) > 1:
        trend_corr, _ = stats.pearsonr(true_diffs, pred_diffs)
    else:
        trend_corr = np.nan
    
    # Endpoint error
    endpoint_error = np.abs(y_true[-1] - y_pred[-1])
    
    # Area under curve error
    true_auc = np.trapz(y_true)
    pred_auc = np.trapz(y_pred)
    auc_error = np.abs(true_auc - pred_auc)
    
    # Plateau detection (simplified)
    # Look for periods with low variability
    window_size = max(3, len(y_true) // 4)
    
    true_plateau_detected = detect_plateau(y_true, window_size)
    pred_plateau_detected = detect_plateau(y_pred, window_size)
    
    plateau_agreement = float(true_plateau_detected == pred_plateau_detected)
    
    return {
        "trend_correlation": trend_corr,
        "endpoint_error": endpoint_error,
        "auc_error": auc_error,
        "plateau_detection": plateau_agreement,
    }


def detect_plateau(trajectory: np.ndarray, window_size: int, threshold: float = 0.01) -> bool:
    """Detect if trajectory contains a plateau period.
    
    Args:
        trajectory: Time series values
        window_size: Window size for plateau detection
        threshold: Relative change threshold for plateau
        
    Returns:
        True if plateau detected, False otherwise
    """
    if len(trajectory) < window_size:
        return False
    
    # Calculate rolling coefficient of variation
    rolling_cv = []
    
    for i in range(len(trajectory) - window_size + 1):
        window_values = trajectory[i:i + window_size]
        window_mean = np.mean(window_values)
        window_std = np.std(window_values)
        
        if window_mean != 0:
            cv = window_std / np.abs(window_mean)
        else:
            cv = np.inf
        
        rolling_cv.append(cv)
    
    # Check if any window has low variability
    return any(cv < threshold for cv in rolling_cv)


def create_evaluation_report(
    evaluation_results: Dict,
    target_columns: List[str],
    model_name: str = "Model",
) -> str:
    """Create a formatted evaluation report.
    
    Args:
        evaluation_results: Results from evaluation functions
        target_columns: Target columns that were evaluated
        model_name: Name of the model being evaluated
        
    Returns:
        Formatted report string
    """
    report_lines = [
        f"Evaluation Report: {model_name}",
        "=" * (len(model_name) + 19),
        "",
    ]
    
    # Overall metrics
    if "overall" in evaluation_results:
        report_lines.extend([
            "Overall Performance:",
            "-" * 20,
            "",
        ])
        
        for target_col in target_columns:
            if target_col in evaluation_results["overall"]:
                metrics = evaluation_results["overall"][target_col]
                
                report_lines.extend([
                    f"{target_col.upper()}:",
                    f"  RMSE: {metrics.get('rmse', np.nan):.4f}",
                    f"  MAE:  {metrics.get('mae', np.nan):.4f}",
                    f"  R²:   {metrics.get('r2', np.nan):.4f}",
                    f"  Correlation: {metrics.get('pearson_r', np.nan):.4f}",
                    f"  Bias: {metrics.get('bias', np.nan):.4f}",
                    f"  N points: {metrics.get('n_points', 0)}",
                    "",
                ])
    
    # Time series metrics
    if "time_series" in evaluation_results:
        report_lines.extend([
            "Time Series Performance:",
            "-" * 25,
            "",
        ])
        
        for target_col in target_columns:
            if target_col in evaluation_results["time_series"]:
                metrics = evaluation_results["time_series"][target_col]
                
                report_lines.extend([
                    f"{target_col.upper()} Trajectories:",
                    f"  Trend correlation: {metrics.get('trend_correlation_mean', np.nan):.4f} ± {metrics.get('trend_correlation_std', np.nan):.4f}",
                    f"  Endpoint error: {metrics.get('endpoint_error_mean', np.nan):.4f} ± {metrics.get('endpoint_error_std', np.nan):.4f}",
                    f"  Plateau detection: {metrics.get('plateau_detection_mean', np.nan):.4f}",
                    "",
                ])
    
    # Group-wise performance
    for result_key, group_results in evaluation_results.items():
        if result_key.startswith("by_") and isinstance(group_results, dict):
            group_name = result_key[3:]  # Remove "by_" prefix
            
            report_lines.extend([
                f"Performance by {group_name.title()}:",
                "-" * (len(group_name) + 16),
                "",
            ])
            
            for group_value, group_metrics in group_results.items():
                report_lines.append(f"{group_value}:")
                
                for target_col in target_columns:
                    if target_col in group_metrics:
                        metrics = group_metrics[target_col]
                        rmse = metrics.get('rmse', np.nan)
                        r2 = metrics.get('r2', np.nan)
                        n = metrics.get('n_points', 0)
                        
                        report_lines.append(f"  {target_col}: RMSE={rmse:.4f}, R²={r2:.4f} (n={n})")
                
                report_lines.append("")
    
    return "\n".join(report_lines)