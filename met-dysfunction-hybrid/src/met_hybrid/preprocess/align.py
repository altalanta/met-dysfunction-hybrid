"""Temporal alignment and normalization utilities."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy.interpolate import interp1d
from sklearn.preprocessing import StandardScaler


def resample_timeseries(
    df: pd.DataFrame,
    target_frequency: str = "1D",
    method: str = "linear",
    groupby_col: str = "subject_id",
) -> pd.DataFrame:
    """Resample time series data to consistent frequency.
    
    Args:
        df: Input DataFrame with time_days column
        target_frequency: Target sampling frequency (e.g., '1D', '1W', '7D')
        method: Interpolation method ('linear', 'cubic', 'nearest')
        groupby_col: Column to group by for resampling
        
    Returns:
        Resampled DataFrame
    """
    if "time_days" not in df.columns:
        raise ValueError("DataFrame must contain 'time_days' column")
    
    resampled_dfs = []
    
    for group_id, group_df in df.groupby(groupby_col):
        # Sort by time
        group_df = group_df.sort_values("time_days")
        
        # Create target time grid
        min_time = group_df["time_days"].min()
        max_time = group_df["time_days"].max()
        
        # Convert frequency to days
        if target_frequency.endswith("D"):
            freq_days = int(target_frequency[:-1])
        elif target_frequency.endswith("W"):
            freq_days = int(target_frequency[:-1]) * 7
        else:
            raise ValueError(f"Unsupported frequency: {target_frequency}")
        
        target_times = np.arange(min_time, max_time + freq_days, freq_days)
        
        # Interpolate each numeric column
        resampled_data = {groupby_col: [group_id] * len(target_times)}
        resampled_data["time_days"] = target_times
        
        numeric_cols = group_df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_cols = group_df.select_dtypes(exclude=[np.number]).columns.tolist()
        
        # Remove time and groupby columns from processing lists
        if "time_days" in numeric_cols:
            numeric_cols.remove("time_days")
        if groupby_col in categorical_cols:
            categorical_cols.remove(groupby_col)
        
        for col in numeric_cols:
            values = group_df[col].values
            times = group_df["time_days"].values
            
            if len(np.unique(times)) < 2 or len(values) < 2:
                # Not enough points for interpolation
                resampled_data[col] = [values[0]] * len(target_times)
                continue
            
            try:
                if method == "linear":
                    interp_func = interp1d(times, values, kind="linear", 
                                         bounds_error=False, fill_value="extrapolate")
                elif method == "cubic":
                    if len(times) >= 4:  # Need at least 4 points for cubic
                        interp_func = interp1d(times, values, kind="cubic",
                                             bounds_error=False, fill_value="extrapolate")
                    else:
                        interp_func = interp1d(times, values, kind="linear",
                                             bounds_error=False, fill_value="extrapolate")
                elif method == "nearest":
                    interp_func = interp1d(times, values, kind="nearest",
                                         bounds_error=False, fill_value="extrapolate")
                else:
                    raise ValueError(f"Unknown interpolation method: {method}")
                
                resampled_values = interp_func(target_times)
                resampled_data[col] = resampled_values
                
            except Exception as e:
                logger.warning(f"Interpolation failed for {col} in group {group_id}: {e}")
                # Fall back to forward fill
                resampled_data[col] = [values[0]] * len(target_times)
        
        # Handle categorical columns (forward fill)
        for col in categorical_cols:
            if col in group_df.columns:
                resampled_data[col] = [group_df[col].iloc[0]] * len(target_times)
        
        resampled_df = pd.DataFrame(resampled_data)
        resampled_dfs.append(resampled_df)
    
    result_df = pd.concat(resampled_dfs, ignore_index=True)
    logger.info(f"Resampled data: {len(df)} -> {len(result_df)} records")
    
    return result_df


def align_study_timelines(
    df: pd.DataFrame,
    alignment_method: str = "baseline",
    baseline_window: Tuple[float, float] = (0, 14),
) -> pd.DataFrame:
    """Align study timelines to a common reference point.
    
    Args:
        df: Input DataFrame
        alignment_method: Alignment method ('baseline', 'intervention_start')
        baseline_window: Time window for baseline period (days)
        
    Returns:
        DataFrame with aligned timelines
    """
    df_aligned = df.copy()
    
    if alignment_method == "baseline":
        # Align to the start of baseline period
        for study_id, study_df in df.groupby("study_id"):
            study_mask = df_aligned["study_id"] == study_id
            min_time = study_df["time_days"].min()
            df_aligned.loc[study_mask, "time_days"] -= min_time
    
    elif alignment_method == "intervention_start":
        # Align to the start of intervention (end of baseline)
        for study_id, study_df in df.groupby("study_id"):
            study_mask = df_aligned["study_id"] == study_id
            
            # Find baseline period
            baseline_mask = (
                (study_df["time_days"] >= baseline_window[0]) &
                (study_df["time_days"] <= baseline_window[1])
            )
            
            if baseline_mask.any():
                intervention_start = baseline_window[1]
            else:
                # Fall back to minimum time + baseline window length
                intervention_start = study_df["time_days"].min() + baseline_window[1]
            
            df_aligned.loc[study_mask, "time_days"] -= intervention_start
    
    else:
        raise ValueError(f"Unknown alignment method: {alignment_method}")
    
    logger.info(f"Aligned study timelines using {alignment_method} method")
    return df_aligned


def normalize_by_baseline(
    df: pd.DataFrame,
    columns: List[str],
    baseline_window: Tuple[float, float] = (0, 14),
    method: str = "percent_change",
) -> pd.DataFrame:
    """Normalize values by baseline measurements.
    
    Args:
        df: Input DataFrame
        columns: Columns to normalize
        baseline_window: Time window for baseline calculation
        method: Normalization method ('percent_change', 'z_score', 'ratio')
        
    Returns:
        DataFrame with normalized columns
    """
    df_norm = df.copy()
    
    for subject_id, subject_df in df.groupby("subject_id"):
        subject_mask = df_norm["subject_id"] == subject_id
        
        # Get baseline values
        baseline_mask = (
            (subject_df["time_days"] >= baseline_window[0]) &
            (subject_df["time_days"] <= baseline_window[1])
        )
        
        if not baseline_mask.any():
            logger.warning(f"No baseline data for subject {subject_id}")
            continue
        
        baseline_data = subject_df[baseline_mask]
        
        for col in columns:
            if col not in subject_df.columns:
                continue
            
            baseline_mean = baseline_data[col].mean()
            baseline_std = baseline_data[col].std()
            
            if pd.isna(baseline_mean):
                continue
            
            if method == "percent_change":
                if baseline_mean != 0:
                    normalized_values = ((subject_df[col] - baseline_mean) / baseline_mean) * 100
                    df_norm.loc[subject_mask, f"{col}_pct_change"] = normalized_values
            
            elif method == "z_score":
                if baseline_std > 0:
                    normalized_values = (subject_df[col] - baseline_mean) / baseline_std
                    df_norm.loc[subject_mask, f"{col}_zscore"] = normalized_values
            
            elif method == "ratio":
                if baseline_mean > 0:
                    normalized_values = subject_df[col] / baseline_mean
                    df_norm.loc[subject_mask, f"{col}_ratio"] = normalized_values
            
            else:
                raise ValueError(f"Unknown normalization method: {method}")
    
    logger.info(f"Normalized {len(columns)} columns using {method} method")
    return df_norm


def standardize_features(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    by_study: bool = True,
    exclude_columns: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Dict[str, StandardScaler]]:
    """Standardize features using z-score normalization.
    
    Args:
        df: Input DataFrame
        columns: Columns to standardize (default: all numeric)
        by_study: Whether to standardize within each study
        exclude_columns: Columns to exclude from standardization
        
    Returns:
        Tuple of (standardized DataFrame, fitted scalers)
    """
    df_std = df.copy()
    scalers = {}
    
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if exclude_columns is None:
        exclude_columns = ["subject_id", "time_days"]
    
    # Remove excluded columns
    columns = [col for col in columns if col not in exclude_columns]
    
    if by_study and "study_id" in df.columns:
        for study_id, study_df in df.groupby("study_id"):
            study_mask = df_std["study_id"] == study_id
            
            for col in columns:
                if col not in study_df.columns:
                    continue
                
                scaler = StandardScaler()
                values = study_df[col].values.reshape(-1, 1)
                
                try:
                    standardized_values = scaler.fit_transform(values).flatten()
                    df_std.loc[study_mask, col] = standardized_values
                    scalers[f"{study_id}_{col}"] = scaler
                except Exception as e:
                    logger.warning(f"Standardization failed for {col} in study {study_id}: {e}")
    
    else:
        # Global standardization
        for col in columns:
            if col not in df.columns:
                continue
            
            scaler = StandardScaler()
            values = df[col].values.reshape(-1, 1)
            
            try:
                standardized_values = scaler.fit_transform(values).flatten()
                df_std[col] = standardized_values
                scalers[col] = scaler
            except Exception as e:
                logger.warning(f"Standardization failed for {col}: {e}")
    
    logger.info(f"Standardized {len(columns)} features")
    return df_std, scalers


def create_time_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create additional time-based features.
    
    Args:
        df: Input DataFrame with time_days column
        
    Returns:
        DataFrame with additional time features
    """
    df_features = df.copy()
    
    if "time_days" not in df.columns:
        logger.warning("Cannot create time features: missing time_days column")
        return df_features
    
    # Time since start
    df_features["time_weeks"] = df_features["time_days"] / 7.0
    df_features["time_months"] = df_features["time_days"] / 30.44
    
    # Time periods
    df_features["is_baseline"] = (df_features["time_days"] <= 14).astype(int)
    df_features["is_early_intervention"] = (
        (df_features["time_days"] > 14) & (df_features["time_days"] <= 30)
    ).astype(int)
    df_features["is_late_intervention"] = (df_features["time_days"] > 30).astype(int)
    
    # Cyclical time features (if applicable)
    # Weekly cycle (7 days)
    df_features["day_of_week_sin"] = np.sin(2 * np.pi * df_features["time_days"] / 7)
    df_features["day_of_week_cos"] = np.cos(2 * np.pi * df_features["time_days"] / 7)
    
    # Monthly cycle (30 days)
    df_features["day_of_month_sin"] = np.sin(2 * np.pi * df_features["time_days"] / 30)
    df_features["day_of_month_cos"] = np.cos(2 * np.pi * df_features["time_days"] / 30)
    
    logger.info("Created additional time-based features")
    return df_features


def align_and_normalize(
    df: pd.DataFrame,
    resample_freq: str = "1D",
    alignment_method: str = "baseline",
    normalize_columns: Optional[List[str]] = None,
    standardize_columns: Optional[List[str]] = None,
    baseline_window: Tuple[float, float] = (0, 14),
) -> Tuple[pd.DataFrame, Dict]:
    """Complete alignment and normalization pipeline.
    
    Args:
        df: Input DataFrame
        resample_freq: Target resampling frequency
        alignment_method: Timeline alignment method
        normalize_columns: Columns to normalize by baseline
        standardize_columns: Columns to standardize
        baseline_window: Baseline period definition
        
    Returns:
        Tuple of (processed DataFrame, processing metadata)
    """
    logger.info("Starting alignment and normalization pipeline")
    
    df_processed = df.copy()
    metadata = {}
    
    # Step 1: Align study timelines
    df_processed = align_study_timelines(
        df_processed,
        alignment_method=alignment_method,
        baseline_window=baseline_window
    )
    
    # Step 2: Resample to consistent frequency
    df_processed = resample_timeseries(df_processed, target_frequency=resample_freq)
    
    # Step 3: Create time features
    df_processed = create_time_features(df_processed)
    
    # Step 4: Baseline normalization
    if normalize_columns:
        df_processed = normalize_by_baseline(
            df_processed,
            columns=normalize_columns,
            baseline_window=baseline_window,
            method="percent_change"
        )
    
    # Step 5: Standardization
    if standardize_columns:
        df_processed, scalers = standardize_features(
            df_processed,
            columns=standardize_columns,
            by_study=True
        )
        metadata["scalers"] = scalers
    
    metadata.update({
        "resample_freq": resample_freq,
        "alignment_method": alignment_method,
        "baseline_window": baseline_window,
        "normalize_columns": normalize_columns,
        "standardize_columns": standardize_columns,
    })
    
    logger.info(f"Alignment and normalization complete: {len(df)} -> {len(df_processed)} records")
    
    return df_processed, metadata