"""Data cleaning utilities for metabolic dysfunction modeling."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy import stats


def remove_outliers(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    method: str = "iqr",
    threshold: float = 3.0,
    by_group: Optional[str] = None,
) -> pd.DataFrame:
    """Remove outliers from specified columns.
    
    Args:
        df: Input DataFrame
        columns: Columns to check for outliers (default: all numeric)
        method: Outlier detection method ('iqr', 'zscore', 'modified_zscore')
        threshold: Threshold for outlier detection
        by_group: Optional column to group by before outlier detection
        
    Returns:
        DataFrame with outliers removed
    """
    df_clean = df.copy()
    
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    outlier_mask = pd.Series(False, index=df.index)
    
    if by_group:
        groups = df.groupby(by_group)
    else:
        groups = [(None, df)]
    
    for group_name, group_df in groups:
        group_outliers = pd.Series(False, index=group_df.index)
        
        for col in columns:
            if col not in group_df.columns:
                continue
                
            values = group_df[col].dropna()
            if len(values) == 0:
                continue
            
            if method == "iqr":
                Q1 = values.quantile(0.25)
                Q3 = values.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                col_outliers = (group_df[col] < lower_bound) | (group_df[col] > upper_bound)
                
            elif method == "zscore":
                z_scores = np.abs(stats.zscore(values))
                col_outliers = group_df[col].isin(values[z_scores > threshold])
                
            elif method == "modified_zscore":
                median = np.median(values)
                mad = np.median(np.abs(values - median))
                modified_z_scores = 0.6745 * (values - median) / mad
                col_outliers = group_df[col].isin(values[np.abs(modified_z_scores) > threshold])
                
            else:
                raise ValueError(f"Unknown outlier detection method: {method}")
            
            group_outliers |= col_outliers
        
        outlier_mask.loc[group_df.index] = group_outliers
    
    n_outliers = outlier_mask.sum()
    logger.info(f"Removed {n_outliers} outliers ({n_outliers/len(df)*100:.1f}%)")
    
    return df_clean[~outlier_mask].reset_index(drop=True)


def handle_missing_values(
    df: pd.DataFrame,
    strategy: str = "interpolate",
    by_subject: bool = True,
    required_columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Handle missing values in the dataset.
    
    Args:
        df: Input DataFrame
        strategy: Imputation strategy ('drop', 'interpolate', 'forward_fill', 'mean')
        by_subject: Whether to handle missing values per subject
        required_columns: Columns that cannot have missing values
        
    Returns:
        DataFrame with missing values handled
    """
    df_clean = df.copy()
    
    if required_columns is None:
        required_columns = ["subject_id", "time_days", "weight_kg"]
    
    # Drop rows with missing required columns
    initial_len = len(df_clean)
    df_clean = df_clean.dropna(subset=required_columns)
    dropped_required = initial_len - len(df_clean)
    if dropped_required > 0:
        logger.warning(f"Dropped {dropped_required} rows with missing required columns")
    
    # Handle other missing values
    if strategy == "drop":
        df_clean = df_clean.dropna()
        logger.info(f"Dropped rows with any missing values: {len(df)} -> {len(df_clean)}")
        
    elif strategy in ["interpolate", "forward_fill", "mean"]:
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns.tolist()
        
        if by_subject and "subject_id" in df_clean.columns:
            for subject_id, subject_df in df_clean.groupby("subject_id"):
                subject_idx = df_clean["subject_id"] == subject_id
                
                for col in numeric_cols:
                    if col in subject_df.columns and subject_df[col].isna().any():
                        if strategy == "interpolate":
                            # Time-based interpolation
                            if "time_days" in subject_df.columns:
                                interpolated = subject_df.set_index("time_days")[col].interpolate(
                                    method="linear"
                                )
                                df_clean.loc[subject_idx, col] = interpolated.values
                            else:
                                df_clean.loc[subject_idx, col] = subject_df[col].interpolate()
                                
                        elif strategy == "forward_fill":
                            df_clean.loc[subject_idx, col] = subject_df[col].fillna(method="ffill")
                            
                        elif strategy == "mean":
                            subject_mean = subject_df[col].mean()
                            df_clean.loc[subject_idx, col] = subject_df[col].fillna(subject_mean)
        else:
            # Global imputation
            for col in numeric_cols:
                if df_clean[col].isna().any():
                    if strategy == "interpolate":
                        df_clean[col] = df_clean[col].interpolate()
                    elif strategy == "forward_fill":
                        df_clean[col] = df_clean[col].fillna(method="ffill")
                    elif strategy == "mean":
                        global_mean = df_clean[col].mean()
                        df_clean[col] = df_clean[col].fillna(global_mean)
        
        # Final cleanup - any remaining NaN values
        remaining_na = df_clean.isna().sum().sum()
        if remaining_na > 0:
            logger.warning(f"Dropping {remaining_na} rows with remaining missing values")
            df_clean = df_clean.dropna()
    
    logger.info(f"Missing value handling complete: {len(df)} -> {len(df_clean)} records")
    return df_clean


def validate_temporal_consistency(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and fix temporal consistency issues.
    
    Args:
        df: Input DataFrame with time_days column
        
    Returns:
        DataFrame with temporal issues resolved
    """
    df_clean = df.copy()
    
    if "time_days" not in df.columns or "subject_id" not in df.columns:
        logger.warning("Cannot validate temporal consistency: missing time_days or subject_id")
        return df_clean
    
    issues_fixed = 0
    
    for subject_id, subject_df in df_clean.groupby("subject_id"):
        subject_idx = df_clean["subject_id"] == subject_id
        time_values = subject_df["time_days"].values
        
        # Check for negative time values
        if (time_values < 0).any():
            logger.warning(f"Subject {subject_id}: Found negative time values")
            df_clean.loc[subject_idx, "time_days"] = np.maximum(time_values, 0)
            issues_fixed += 1
        
        # Check for time monotonicity
        if not np.all(np.diff(np.sort(time_values)) >= 0):
            logger.warning(f"Subject {subject_id}: Non-monotonic time values")
            # Sort by time within subject
            sorted_idx = subject_df["time_days"].argsort()
            new_order = subject_df.iloc[sorted_idx].index
            df_clean.loc[subject_idx] = df_clean.loc[new_order].values
            issues_fixed += 1
        
        # Check for duplicate time points
        unique_times = np.unique(time_values)
        if len(unique_times) < len(time_values):
            logger.warning(f"Subject {subject_id}: Duplicate time points")
            # Keep first occurrence of each time point
            _, unique_idx = np.unique(time_values, return_index=True)
            keep_idx = subject_df.iloc[unique_idx].index
            drop_idx = subject_df.index.difference(keep_idx)
            df_clean = df_clean.drop(drop_idx)
            issues_fixed += 1
    
    if issues_fixed > 0:
        logger.info(f"Fixed {issues_fixed} temporal consistency issues")
    
    return df_clean.reset_index(drop=True)


def validate_physiological_constraints(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and flag physiologically implausible values.
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with physiological constraint violations flagged/fixed
    """
    df_clean = df.copy()
    violations = 0
    
    # Weight constraints by species
    species_weight_ranges = {
        "human": (30, 300),  # kg
        "mouse": (0.01, 0.05),  # kg
        "rat": (0.1, 1.0),  # kg
    }
    
    for species, (min_weight, max_weight) in species_weight_ranges.items():
        species_mask = df_clean["species"] == species
        if not species_mask.any():
            continue
            
        if "weight_kg" in df_clean.columns:
            weight_violations = (
                (df_clean.loc[species_mask, "weight_kg"] < min_weight) |
                (df_clean.loc[species_mask, "weight_kg"] > max_weight)
            )
            if weight_violations.any():
                n_violations = weight_violations.sum()
                logger.warning(
                    f"Species {species}: {n_violations} weight values outside "
                    f"physiological range ({min_weight}-{max_weight} kg)"
                )
                violations += n_violations
    
    # Body composition constraints
    if all(col in df_clean.columns for col in ["weight_kg", "fat_mass_kg", "lean_mass_kg"]):
        # Fat + lean should approximately equal total weight
        total_components = df_clean["fat_mass_kg"] + df_clean["lean_mass_kg"]
        weight_diff = np.abs(total_components - df_clean["weight_kg"])
        large_diff_mask = weight_diff > 0.1 * df_clean["weight_kg"]  # >10% difference
        
        if large_diff_mask.any():
            n_violations = large_diff_mask.sum()
            logger.warning(f"{n_violations} records with inconsistent body composition")
            violations += n_violations
        
        # Fat percentage constraints
        fat_pct = df_clean["fat_mass_kg"] / df_clean["weight_kg"]
        extreme_fat_mask = (fat_pct < 0.03) | (fat_pct > 0.6)  # 3% to 60%
        
        if extreme_fat_mask.any():
            n_violations = extreme_fat_mask.sum()
            logger.warning(f"{n_violations} records with extreme fat percentages")
            violations += n_violations
    
    # Energy balance constraints
    if all(col in df_clean.columns for col in ["kcal_in", "kcal_out"]):
        # Very low energy values
        low_energy_mask = (df_clean["kcal_in"] < 100) | (df_clean["kcal_out"] < 100)
        if low_energy_mask.any():
            n_violations = low_energy_mask.sum()
            logger.warning(f"{n_violations} records with very low energy values")
            violations += n_violations
        
        # Extreme energy imbalances (>5000 kcal/day)
        energy_balance = df_clean["kcal_in"] - df_clean["kcal_out"]
        extreme_balance_mask = np.abs(energy_balance) > 5000
        if extreme_balance_mask.any():
            n_violations = extreme_balance_mask.sum()
            logger.warning(f"{n_violations} records with extreme energy imbalances")
            violations += n_violations
    
    # Hormone level constraints
    if "leptin_ng_ml" in df_clean.columns:
        extreme_leptin_mask = (df_clean["leptin_ng_ml"] < 0.1) | (df_clean["leptin_ng_ml"] > 100)
        if extreme_leptin_mask.any():
            n_violations = extreme_leptin_mask.sum()
            logger.warning(f"{n_violations} records with extreme leptin levels")
            violations += n_violations
    
    if "ghrelin_pg_ml" in df_clean.columns:
        extreme_ghrelin_mask = (df_clean["ghrelin_pg_ml"] < 50) | (df_clean["ghrelin_pg_ml"] > 5000)
        if extreme_ghrelin_mask.any():
            n_violations = extreme_ghrelin_mask.sum()
            logger.warning(f"{n_violations} records with extreme ghrelin levels")
            violations += n_violations
    
    if violations > 0:
        logger.warning(f"Total physiological constraint violations: {violations}")
    else:
        logger.info("All physiological constraints satisfied")
    
    return df_clean


def clean_data(
    df: pd.DataFrame,
    remove_outliers_config: Optional[Dict] = None,
    missing_values_config: Optional[Dict] = None,
    validate_constraints: bool = True,
    validate_temporal: bool = True,
) -> pd.DataFrame:
    """Comprehensive data cleaning pipeline.
    
    Args:
        df: Input DataFrame
        remove_outliers_config: Configuration for outlier removal
        missing_values_config: Configuration for missing value handling
        validate_constraints: Whether to validate physiological constraints
        validate_temporal: Whether to validate temporal consistency
        
    Returns:
        Cleaned DataFrame
    """
    logger.info(f"Starting data cleaning pipeline with {len(df)} records")
    
    df_clean = df.copy()
    
    # Step 1: Temporal validation
    if validate_temporal:
        df_clean = validate_temporal_consistency(df_clean)
    
    # Step 2: Handle missing values
    if missing_values_config is None:
        missing_values_config = {"strategy": "interpolate", "by_subject": True}
    
    df_clean = handle_missing_values(df_clean, **missing_values_config)
    
    # Step 3: Remove outliers
    if remove_outliers_config is None:
        remove_outliers_config = {"method": "iqr", "threshold": 3.0, "by_group": "subject_id"}
    
    df_clean = remove_outliers(df_clean, **remove_outliers_config)
    
    # Step 4: Physiological validation
    if validate_constraints:
        df_clean = validate_physiological_constraints(df_clean)
    
    logger.info(f"Data cleaning complete: {len(df)} -> {len(df_clean)} records")
    
    return df_clean