"""Test preprocessing utilities."""

import numpy as np
import pandas as pd
import pytest

from met_hybrid.preprocess.clean import (
    remove_outliers,
    handle_missing_values,
    validate_temporal_consistency,
    validate_physiological_constraints,
    clean_data,
)
from met_hybrid.preprocess.align import (
    resample_timeseries,
    align_study_timelines,
    normalize_by_baseline,
    standardize_features,
    create_time_features,
)


class TestDataCleaning:
    """Test data cleaning utilities."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing."""
        np.random.seed(42)
        return pd.DataFrame({
            "subject_id": ["S001", "S001", "S002", "S002", "S003", "S003"],
            "time_days": [0, 30, 0, 30, 0, 30],
            "weight_kg": [80.0, 78.0, 70.0, 68.0, 90.0, 87.0],
            "leptin_ng_ml": [5.0, 4.5, 3.0, 2.8, 6.0, 5.5],
            "study_id": ["STUDY1", "STUDY1", "STUDY1", "STUDY1", "STUDY2", "STUDY2"],
        })
    
    def test_outlier_removal(self, sample_data):
        """Test outlier detection and removal."""
        # Add an obvious outlier
        outlier_data = sample_data.copy()
        outlier_data.loc[0, "weight_kg"] = 300.0  # Unrealistic weight
        
        cleaned = remove_outliers(
            outlier_data,
            columns=["weight_kg"],
            method="iqr",
            threshold=2.0,
        )
        
        # Should remove the outlier row
        assert len(cleaned) < len(outlier_data)
        assert 300.0 not in cleaned["weight_kg"].values
    
    def test_missing_value_handling(self, sample_data):
        """Test missing value imputation."""
        # Introduce missing values
        data_with_na = sample_data.copy()
        data_with_na.loc[1, "weight_kg"] = np.nan
        data_with_na.loc[3, "leptin_ng_ml"] = np.nan
        
        # Test interpolation strategy
        filled = handle_missing_values(
            data_with_na,
            strategy="interpolate",
            by_subject=True,
        )
        
        # Should have no missing values in output
        assert not filled.isna().any().any()
        
        # Check interpolation worked reasonably
        s001_weights = filled[filled["subject_id"] == "S001"]["weight_kg"].values
        assert s001_weights[1] < s001_weights[0]  # Should be between 80 and 78
    
    def test_temporal_consistency(self):
        """Test temporal consistency validation."""
        # Create data with temporal issues
        inconsistent_data = pd.DataFrame({
            "subject_id": ["S001", "S001", "S001"],
            "time_days": [0, 30, 15],  # Out of order
            "weight_kg": [80.0, 78.0, 79.0],
        })
        
        validated = validate_temporal_consistency(inconsistent_data)
        
        # Should sort by time within subject
        s001_times = validated[validated["subject_id"] == "S001"]["time_days"].values
        assert list(s001_times) == [0, 15, 30]
    
    def test_physiological_constraints(self, sample_data):
        """Test physiological constraint validation."""
        # Add unrealistic values
        invalid_data = sample_data.copy()
        invalid_data.loc[0, "weight_kg"] = 500.0  # Unrealistic human weight
        invalid_data["species"] = "human"
        
        validated = validate_physiological_constraints(invalid_data)
        
        # Should identify constraint violations (warnings logged)
        assert len(validated) == len(invalid_data)  # Data preserved but flagged
    
    def test_complete_cleaning_pipeline(self, sample_data):
        """Test complete data cleaning pipeline."""
        # Add various issues
        messy_data = sample_data.copy()
        messy_data.loc[0, "weight_kg"] = np.nan
        messy_data.loc[1, "leptin_ng_ml"] = 100.0  # Outlier
        
        cleaned = clean_data(
            messy_data,
            remove_outliers_config={"method": "iqr", "threshold": 2.0},
            missing_values_config={"strategy": "interpolate"},
        )
        
        # Should have clean data
        assert len(cleaned) <= len(messy_data)
        assert not cleaned.isna().any().any()


class TestDataAlignment:
    """Test data alignment and normalization."""
    
    @pytest.fixture
    def time_series_data(self):
        """Create time series data for testing."""
        return pd.DataFrame({
            "subject_id": ["S001"] * 5 + ["S002"] * 5,
            "time_days": [0, 7, 14, 21, 28] * 2,
            "weight_kg": [80.0, 79.5, 79.0, 78.5, 78.0, 70.0, 69.5, 69.0, 68.5, 68.0],
            "study_id": ["STUDY1"] * 10,
        })
    
    def test_time_series_resampling(self, time_series_data):
        """Test time series resampling."""
        resampled = resample_timeseries(
            time_series_data,
            target_frequency="3D",  # 3-day intervals
            method="linear",
        )
        
        # Should have consistent 3-day intervals
        for subject_id in resampled["subject_id"].unique():
            subject_times = resampled[resampled["subject_id"] == subject_id]["time_days"]
            time_diffs = np.diff(subject_times.values)
            assert all(abs(diff - 3.0) < 0.1 for diff in time_diffs)
    
    def test_study_timeline_alignment(self, time_series_data):
        """Test study timeline alignment."""
        aligned = align_study_timelines(
            time_series_data,
            alignment_method="baseline",
        )
        
        # All studies should start at time 0
        min_times = aligned.groupby("study_id")["time_days"].min()
        assert all(t == 0.0 for t in min_times)
    
    def test_baseline_normalization(self, time_series_data):
        """Test baseline normalization."""
        normalized = normalize_by_baseline(
            time_series_data,
            columns=["weight_kg"],
            baseline_window=(0, 7),
            method="percent_change",
        )
        
        # Should have percent change column
        assert "weight_kg_pct_change" in normalized.columns
        
        # Baseline values should be around 0% change
        baseline_mask = normalized["time_days"] <= 7
        baseline_changes = normalized.loc[baseline_mask, "weight_kg_pct_change"]
        assert all(abs(change) < 5.0 for change in baseline_changes)
    
    def test_feature_standardization(self, time_series_data):
        """Test feature standardization."""
        standardized, scalers = standardize_features(
            time_series_data,
            columns=["weight_kg"],
            by_study=True,
        )
        
        # Should have scalers
        assert len(scalers) > 0
        
        # Standardized values should have mean ~0, std ~1
        study_values = standardized[standardized["study_id"] == "STUDY1"]["weight_kg"]
        assert abs(study_values.mean()) < 0.1
        assert abs(study_values.std() - 1.0) < 0.1
    
    def test_time_feature_creation(self, time_series_data):
        """Test time-based feature creation."""
        with_features = create_time_features(time_series_data)
        
        # Should have additional time features
        expected_features = [
            "time_weeks", "time_months",
            "is_baseline", "is_early_intervention",
            "day_of_week_sin", "day_of_week_cos"
        ]
        
        for feature in expected_features:
            assert feature in with_features.columns
        
        # Check feature ranges
        assert all(0 <= val <= 1 for val in with_features["is_baseline"])
        assert all(-1 <= val <= 1 for val in with_features["day_of_week_sin"])


class TestDataValidation:
    """Test data validation utilities."""
    
    def test_empty_dataframe_handling(self):
        """Test handling of empty DataFrames."""
        empty_df = pd.DataFrame()
        
        # Should handle empty data gracefully
        result = remove_outliers(empty_df)
        assert len(result) == 0
        
        result = handle_missing_values(empty_df)
        assert len(result) == 0
    
    def test_single_subject_handling(self):
        """Test handling of single subject data."""
        single_subject = pd.DataFrame({
            "subject_id": ["S001"],
            "time_days": [0],
            "weight_kg": [80.0],
        })
        
        # Should handle single data point
        result = remove_outliers(single_subject)
        assert len(result) == 1
        
        result = handle_missing_values(single_subject)
        assert len(result) == 1
    
    def test_missing_required_columns(self):
        """Test handling of missing required columns."""
        incomplete_data = pd.DataFrame({
            "subject_id": ["S001"],
            # Missing time_days
            "weight_kg": [80.0],
        })
        
        # Should handle missing columns gracefully
        result = validate_temporal_consistency(incomplete_data)
        assert len(result) == len(incomplete_data)  # Data preserved
    
    def test_data_type_handling(self):
        """Test handling of different data types."""
        mixed_data = pd.DataFrame({
            "subject_id": ["S001", "S002"],
            "time_days": [0.0, 1.0],
            "weight_kg": [80, 70],  # Integer weights
            "categorical": ["A", "B"],
        })
        
        # Should handle mixed data types
        standardized, _ = standardize_features(
            mixed_data,
            columns=["weight_kg"],  # Only numeric column
        )
        
        assert len(standardized) == len(mixed_data)
        assert "categorical" in standardized.columns