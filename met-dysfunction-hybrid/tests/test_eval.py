"""Test evaluation metrics and utilities."""

import numpy as np
import pandas as pd
import pytest

from met_hybrid.eval.metrics import (
    calculate_regression_metrics,
    evaluate_predictions,
    evaluate_time_series_predictions,
    calculate_concordance_correlation,
    create_evaluation_report,
)


class TestRegressionMetrics:
    """Test regression evaluation metrics."""
    
    def test_basic_regression_metrics(self):
        """Test basic regression metric calculations."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.1, 2.1, 2.9, 4.1, 4.9])
        
        metrics = calculate_regression_metrics(y_true, y_pred)
        
        # Check all expected metrics are present
        expected_metrics = [
            "rmse", "mae", "mape", "r2", "pearson_r", 
            "spearman_r", "bias", "relative_bias", "concordance_cc"
        ]
        for metric in expected_metrics:
            assert metric in metrics
            assert np.isfinite(metrics[metric])
        
        # Check metric ranges
        assert metrics["rmse"] > 0
        assert metrics["mae"] > 0
        assert 0 <= metrics["r2"] <= 1
        assert -1 <= metrics["pearson_r"] <= 1
        assert -1 <= metrics["spearman_r"] <= 1
    
    def test_perfect_predictions(self):
        """Test metrics with perfect predictions."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = y_true.copy()
        
        metrics = calculate_regression_metrics(y_true, y_pred)
        
        assert metrics["rmse"] == 0.0
        assert metrics["mae"] == 0.0
        assert metrics["r2"] == 1.0
        assert metrics["pearson_r"] == 1.0
        assert metrics["bias"] == 0.0
    
    def test_metrics_with_nan_values(self):
        """Test metrics handle NaN values."""
        y_true = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
        y_pred = np.array([1.1, np.nan, 3.0, 4.1, 4.9])
        
        metrics = calculate_regression_metrics(y_true, y_pred)
        
        # Should exclude NaN values and compute on remaining
        assert np.isfinite(metrics["rmse"])
        assert metrics["n_points"] == 3  # Only 3 valid pairs
    
    def test_concordance_correlation(self):
        """Test concordance correlation coefficient."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        y_pred = np.array([1.0, 2.0, 3.0, 4.0, 5.0])  # Perfect agreement
        
        ccc = calculate_concordance_correlation(y_true, y_pred)
        assert abs(ccc - 1.0) < 1e-10
        
        # Test with bias
        y_pred_biased = y_true + 1.0  # Constant bias
        ccc_biased = calculate_concordance_correlation(y_true, y_pred_biased)
        assert ccc_biased < 1.0  # Should be less than perfect
    
    def test_edge_cases(self):
        """Test edge cases in metric calculation."""
        # Single value
        metrics = calculate_regression_metrics(np.array([1.0]), np.array([1.1]))
        assert np.isfinite(metrics["rmse"])
        assert np.isnan(metrics["pearson_r"])  # Can't compute correlation with 1 point
        
        # Empty arrays
        metrics = calculate_regression_metrics(np.array([]), np.array([]))
        assert np.isnan(metrics["rmse"])
        
        # Constant values
        y_constant = np.array([2.0, 2.0, 2.0, 2.0])
        y_pred_constant = np.array([2.0, 2.0, 2.0, 2.0])
        metrics = calculate_regression_metrics(y_constant, y_pred_constant)
        assert metrics["rmse"] == 0.0


class TestPredictionEvaluation:
    """Test prediction evaluation utilities."""
    
    @pytest.fixture
    def sample_predictions(self):
        """Create sample predictions DataFrame."""
        return pd.DataFrame({
            "subject_id": ["S001", "S001", "S002", "S002"],
            "time_days": [0, 30, 0, 30],
            "weight_kg": [80.0, 78.0, 70.0, 68.0],
            "weight_kg_pred": [80.5, 77.5, 70.2, 67.8],
            "leptin_ng_ml": [5.0, 4.5, 3.0, 2.8],
            "leptin_ng_ml_pred": [5.1, 4.4, 3.1, 2.7],
            "study_id": ["STUDY1", "STUDY1", "STUDY2", "STUDY2"],
            "species": ["human", "human", "human", "human"],
        })
    
    def test_overall_evaluation(self, sample_predictions):
        """Test overall prediction evaluation."""
        results = evaluate_predictions(
            sample_predictions,
            target_columns=["weight_kg", "leptin_ng_ml"],
        )
        
        assert "overall" in results
        
        overall = results["overall"]
        assert "weight_kg" in overall
        assert "leptin_ng_ml" in overall
        
        # Check metrics for weight
        weight_metrics = overall["weight_kg"]
        assert "rmse" in weight_metrics
        assert "r2" in weight_metrics
        assert weight_metrics["n_points"] == 4
    
    def test_grouped_evaluation(self, sample_predictions):
        """Test evaluation by groups."""
        results = evaluate_predictions(
            sample_predictions,
            target_columns=["weight_kg"],
            groupby_columns=["study_id", "species"],
        )
        
        assert "by_study_id" in results
        assert "by_species" in results
        
        # Check study-specific results
        study_results = results["by_study_id"]
        assert "STUDY1" in study_results
        assert "STUDY2" in study_results
        
        study1_metrics = study_results["STUDY1"]["weight_kg"]
        assert "rmse" in study1_metrics
        assert study1_metrics["n_points"] == 2
    
    def test_time_series_evaluation(self, sample_predictions):
        """Test time series specific evaluation."""
        results = evaluate_time_series_predictions(
            sample_predictions,
            target_columns=["weight_kg"],
            time_column="time_days",
            subject_column="subject_id",
        )
        
        assert "time_series" in results
        
        ts_results = results["time_series"]["weight_kg"]
        assert "rmse" in ts_results
        
        # Should have trajectory-specific metrics
        trajectory_metrics = [
            "trend_correlation_mean", "endpoint_error_mean", 
            "auc_error_mean", "plateau_detection_mean"
        ]
        for metric in trajectory_metrics:
            assert metric in ts_results
    
    def test_time_period_evaluation(self, sample_predictions):
        """Test evaluation by time periods."""
        # Add more time points to test periods
        extended_predictions = sample_predictions.copy()
        extended_predictions = pd.concat([
            extended_predictions,
            pd.DataFrame({
                "subject_id": ["S001", "S002"],
                "time_days": [90, 90],
                "weight_kg": [76.0, 66.0],
                "weight_kg_pred": [76.2, 65.8],
                "study_id": ["STUDY1", "STUDY2"],
            })
        ])
        
        results = evaluate_time_series_predictions(
            extended_predictions,
            target_columns=["weight_kg"],
        )
        
        if "by_time_period" in results:
            periods = results["by_time_period"]
            assert "baseline" in periods or "early_intervention" in periods


class TestEvaluationReporting:
    """Test evaluation reporting utilities."""
    
    @pytest.fixture
    def sample_evaluation_results(self):
        """Create sample evaluation results."""
        return {
            "overall": {
                "weight_kg": {
                    "rmse": 1.5,
                    "mae": 1.2,
                    "r2": 0.85,
                    "pearson_r": 0.92,
                    "bias": -0.1,
                    "n_points": 100,
                },
                "leptin_ng_ml": {
                    "rmse": 0.8,
                    "mae": 0.6,
                    "r2": 0.75,
                    "pearson_r": 0.87,
                    "bias": 0.05,
                    "n_points": 100,
                }
            },
            "by_species": {
                "human": {
                    "weight_kg": {
                        "rmse": 1.3,
                        "r2": 0.88,
                        "n_points": 80,
                    }
                },
                "mouse": {
                    "weight_kg": {
                        "rmse": 0.05,
                        "r2": 0.82,
                        "n_points": 20,
                    }
                }
            }
        }
    
    def test_evaluation_report_creation(self, sample_evaluation_results):
        """Test evaluation report creation."""
        report = create_evaluation_report(
            sample_evaluation_results,
            target_columns=["weight_kg", "leptin_ng_ml"],
            model_name="Test Model",
        )
        
        assert isinstance(report, str)
        assert "Test Model" in report
        assert "Overall Performance" in report
        assert "WEIGHT_KG" in report
        assert "LEPTIN_NG_ML" in report
        assert "1.5" in report  # RMSE value
        assert "0.85" in report  # R² value
    
    def test_report_with_groups(self, sample_evaluation_results):
        """Test report includes grouped results."""
        report = create_evaluation_report(
            sample_evaluation_results,
            target_columns=["weight_kg"],
            model_name="Test Model",
        )
        
        assert "Performance by Species" in report
        assert "human:" in report
        assert "mouse:" in report
    
    def test_report_handles_missing_data(self):
        """Test report handles missing metrics gracefully."""
        incomplete_results = {
            "overall": {
                "weight_kg": {
                    "rmse": 1.5,
                    # Missing other metrics
                }
            }
        }
        
        report = create_evaluation_report(
            incomplete_results,
            target_columns=["weight_kg"],
        )
        
        assert "1.5" in report
        assert "nan" in report.lower() or "n/a" in report.lower()


class TestMetricUtilities:
    """Test metric utility functions."""
    
    def test_sample_weights(self):
        """Test metrics with sample weights."""
        y_true = np.array([1.0, 2.0, 3.0, 4.0])
        y_pred = np.array([1.1, 2.1, 2.9, 4.1])
        weights = np.array([1.0, 1.0, 2.0, 2.0])  # Weight later samples more
        
        metrics_unweighted = calculate_regression_metrics(y_true, y_pred)
        metrics_weighted = calculate_regression_metrics(y_true, y_pred, weights)
        
        # Weighted metrics should be different
        assert metrics_weighted["rmse"] != metrics_unweighted["rmse"]
    
    def test_evaluation_with_missing_predictions(self):
        """Test evaluation when some predictions are missing."""
        predictions_with_na = pd.DataFrame({
            "weight_kg": [80.0, 78.0, np.nan, 68.0],
            "weight_kg_pred": [80.5, np.nan, 70.0, 67.8],
        })
        
        results = evaluate_predictions(
            predictions_with_na,
            target_columns=["weight_kg"],
        )
        
        # Should only evaluate valid pairs
        metrics = results["overall"]["weight_kg"]
        assert metrics["n_points"] == 2  # Only 2 valid pairs
    
    def test_evaluation_performance(self):
        """Test evaluation performance with larger datasets."""
        # Create larger dataset
        n_points = 1000
        large_predictions = pd.DataFrame({
            "weight_kg": np.random.normal(75, 10, n_points),
            "weight_kg_pred": np.random.normal(75, 10, n_points),
            "subject_id": [f"S{i//10:03d}" for i in range(n_points)],
        })
        
        # Should complete quickly
        results = evaluate_predictions(
            large_predictions,
            target_columns=["weight_kg"],
        )
        
        assert results["overall"]["weight_kg"]["n_points"] == n_points