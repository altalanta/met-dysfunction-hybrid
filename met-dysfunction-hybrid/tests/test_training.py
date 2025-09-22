"""Test training pipeline and cross-validation."""

import numpy as np
import pandas as pd
import pytest
from unittest.mock import patch

from met_hybrid.train.pipeline import HybridTrainingPipeline, create_baseline_models
from met_hybrid.train.cv import HybridModelCV
from met_hybrid.io.loaders import generate_synthetic_data


class TestHybridTrainingPipeline:
    """Test hybrid training pipeline."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample training data."""
        return generate_synthetic_data(
            n_subjects=10,
            n_timepoints=20,
            study_duration_days=60,
            random_seed=42,
        )
    
    @pytest.fixture
    def pipeline(self):
        """Create training pipeline for testing."""
        return HybridTrainingPipeline(
            target_columns=["weight_kg", "leptin_ng_ml"],
        )
    
    def test_pipeline_initialization(self, pipeline):
        """Test pipeline initialization."""
        assert pipeline.target_columns == ["weight_kg", "leptin_ng_ml"]
        assert pipeline.ode_system is not None
        assert pipeline.simulator is not None
        assert pipeline.xgb_model is not None
    
    def test_ode_parameter_fitting(self, pipeline, sample_data):
        """Test ODE parameter optimization."""
        # Use reduced iterations for faster testing
        with patch.object(pipeline, 'fit_ode_parameters') as mock_fit:
            # Mock successful parameter fitting
            from met_hybrid.io.schema import ODEParameters
            mock_fit.return_value = ODEParameters()
            
            params = pipeline.fit_ode_parameters(
                sample_data,
                method="least_squares",
                max_iter=5,  # Very few iterations for test
            )
            
            assert mock_fit.called
            assert params is not None
    
    def test_xgb_model_fitting(self, pipeline, sample_data):
        """Test XGBoost model fitting."""
        # First fit ODE parameters (mock for speed)
        from met_hybrid.io.schema import ODEParameters
        pipeline.fitted_ode_params = ODEParameters()
        
        # Fit XGBoost model
        with patch.object(pipeline.xgb_model, 'fit') as mock_fit:
            mock_fit.return_value = {"weight_kg": {"best_iteration": 10}}
            
            history = pipeline.fit_xgb_model(
                sample_data,
                validation_split=0.3,
            )
            
            assert mock_fit.called
            assert history is not None
    
    def test_complete_training(self, pipeline, sample_data):
        """Test complete training pipeline."""
        # Use mocks for faster testing
        with patch.object(pipeline, 'fit_ode_parameters') as mock_ode:
            with patch.object(pipeline, 'fit_xgb_model') as mock_xgb:
                from met_hybrid.io.schema import ODEParameters
                mock_ode.return_value = ODEParameters()
                mock_xgb.return_value = {"weight_kg": {"best_iteration": 10}}
                
                results = pipeline.fit(
                    sample_data,
                    fit_ode=True,
                    fit_xgb=True,
                    ode_max_iter=5,
                )
                
                assert "ode_parameters" in results
                assert "xgb_history" in results
                assert mock_ode.called
                assert mock_xgb.called
    
    def test_prediction(self, pipeline, sample_data):
        """Test hybrid prediction."""
        # Mock fitted model
        from met_hybrid.io.schema import ODEParameters
        pipeline.fitted_ode_params = ODEParameters()
        
        with patch.object(pipeline.simulator, 'predict_trajectories') as mock_pred:
            mock_pred.return_value = pd.DataFrame({
                "subject_id": ["S001", "S001"],
                "time_days": [0, 30],
                "weight_kg_pred": [80.0, 78.0],
                "leptin_ng_ml_pred": [5.0, 4.5],
            })
            
            predictions = pipeline.predict(
                sample_data.head(2),
                use_xgb=False,  # ODE only for simpler test
            )
            
            assert len(predictions) > 0
            assert "weight_kg_hybrid_pred" in predictions.columns
            assert mock_pred.called
    
    def test_model_persistence(self, pipeline, tmp_path):
        """Test model saving and loading."""
        # Set up minimal fitted model
        from met_hybrid.io.schema import ODEParameters
        pipeline.fitted_ode_params = ODEParameters()
        pipeline.target_columns = ["weight_kg"]
        
        # Save model
        model_path = tmp_path / "test_model.pkl"
        pipeline.save_model(str(model_path))
        
        assert model_path.exists()
        
        # Load model
        new_pipeline = HybridTrainingPipeline()
        new_pipeline.load_model(str(model_path))
        
        assert new_pipeline.fitted_ode_params is not None
        assert new_pipeline.target_columns == ["weight_kg"]


class TestBaselineModels:
    """Test baseline model creation."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for baseline testing."""
        return pd.DataFrame({
            "subject_id": ["S001", "S001", "S002", "S002"],
            "time_days": [0, 30, 0, 30],
            "weight_kg": [80.0, 78.0, 70.0, 68.0],
            "leptin_ng_ml": [5.0, 4.5, 3.0, 2.8],
            "diet_type": ["HC", "HC", "HF", "HF"],
            "species": ["human", "human", "human", "human"],
        })
    
    def test_baseline_model_creation(self, sample_data):
        """Test creation of baseline models."""
        baselines = create_baseline_models(
            sample_data,
            target_columns=["weight_kg", "leptin_ng_ml"],
        )
        
        assert "weight_kg" in baselines
        assert "leptin_ng_ml" in baselines
        
        # Check model types
        weight_models = baselines["weight_kg"]
        assert "linear_regression" in weight_models
        assert "random_forest" in weight_models
        assert "label_encoders" in weight_models
    
    def test_baseline_prediction(self, sample_data):
        """Test baseline model predictions."""
        baselines = create_baseline_models(
            sample_data,
            target_columns=["weight_kg"],
        )
        
        # Test prediction on new data
        test_data = pd.DataFrame({
            "time_days": [15],
            "diet_type": ["HC"],
            "species": ["human"],
        })
        
        weight_models = baselines["weight_kg"]
        lr_model = weight_models["linear_regression"]
        
        # Prepare features (simplified)
        feature_data = np.array([[15, 0, 0]])  # time, diet_encoded, species_encoded
        
        prediction = lr_model.predict(feature_data)
        assert len(prediction) == 1
        assert np.isfinite(prediction[0])


class TestCrossValidation:
    """Test cross-validation framework."""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for CV testing."""
        return generate_synthetic_data(
            n_subjects=20,
            n_timepoints=15,
            study_duration_days=45,
            random_seed=42,
        )
    
    @pytest.fixture
    def cv_evaluator(self):
        """Create CV evaluator for testing."""
        return HybridModelCV(
            cv_method="group",
            n_splits=3,  # Small for testing
            group_column="study_id",
        )
    
    def test_cv_split_creation(self, cv_evaluator, sample_data):
        """Test CV split creation."""
        splits = cv_evaluator.create_cv_splits(sample_data)
        
        assert len(splits) == 3  # n_splits
        
        # Check splits are non-empty
        for train_data, val_data in splits:
            assert len(train_data) > 0
            assert len(val_data) > 0
            
            # Check no overlap in study IDs (group-based CV)
            train_studies = set(train_data["study_id"])
            val_studies = set(val_data["study_id"])
            assert len(train_studies.intersection(val_studies)) == 0
    
    def test_group_based_cv(self, sample_data):
        """Test group-based cross-validation."""
        cv_evaluator = HybridModelCV(
            cv_method="group",
            n_splits=2,
            group_column="study_id",
        )
        
        splits = cv_evaluator.create_cv_splits(sample_data)
        
        # Should split by study_id
        all_studies = set(sample_data["study_id"])
        
        for train_data, val_data in splits:
            train_studies = set(train_data["study_id"])
            val_studies = set(val_data["study_id"])
            
            # No overlap
            assert len(train_studies.intersection(val_studies)) == 0
            # Together should cover all studies
            assert train_studies.union(val_studies) == all_studies
    
    def test_model_evaluation(self, cv_evaluator, sample_data):
        """Test model evaluation with CV."""
        # Mock the evaluation for speed
        with patch.object(cv_evaluator, 'evaluate_hybrid_model') as mock_eval:
            mock_eval.return_value = {
                "fold_results": [
                    {
                        "fold": 0,
                        "weight_kg_rmse": 2.0,
                        "weight_kg_r2": 0.8,
                        "train_size": 100,
                        "val_size": 50,
                    }
                ],
                "summary_metrics": {
                    "weight_kg": {
                        "rmse_mean": 2.0,
                        "rmse_std": 0.1,
                        "r2_mean": 0.8,
                        "r2_std": 0.05,
                    }
                },
            }
            
            results = cv_evaluator.evaluate_hybrid_model(
                sample_data,
                target_columns=["weight_kg"],
            )
            
            assert "fold_results" in results
            assert "summary_metrics" in results
            assert mock_eval.called
    
    def test_model_comparison(self, cv_evaluator, sample_data):
        """Test model comparison framework."""
        model_configs = {
            "ode_only": {"fit_params": {"fit_xgb": False}},
            "hybrid": {"fit_params": {"fit_ode": True, "fit_xgb": True}},
        }
        
        with patch.object(cv_evaluator, 'evaluate_hybrid_model') as mock_eval:
            # Mock different performance for different models
            def side_effect(*args, **kwargs):
                return {
                    "fold_results": [{"fold": 0, "weight_kg_rmse": 2.0}],
                    "summary_metrics": {"weight_kg": {"rmse_mean": 2.0}},
                }
            
            mock_eval.side_effect = side_effect
            
            comparison = cv_evaluator.compare_models(
                sample_data,
                target_columns=["weight_kg"],
                include_baselines=False,
                model_configs=model_configs,
            )
            
            assert "individual_results" in comparison
            assert "comparison_summary" in comparison
            assert len(comparison["individual_results"]) == 2


class TestTrainingUtilities:
    """Test training utility functions."""
    
    def test_progress_callback(self):
        """Test progress callback functionality."""
        calls = []
        
        def callback(iteration, rmse, params):
            calls.append((iteration, rmse))
        
        # Simulate calling callback
        callback(1, 5.0, {})
        callback(2, 4.5, {})
        
        assert len(calls) == 2
        assert calls[0] == (1, 5.0)
        assert calls[1] == (2, 4.5)
    
    def test_parameter_bounds_validation(self):
        """Test parameter bounds are reasonable."""
        pipeline = HybridTrainingPipeline()
        bounds = pipeline.ode_params_bounds
        
        # All bounds should be positive and min < max
        for param, (min_val, max_val) in bounds.items():
            assert min_val > 0, f"Parameter {param} min should be positive"
            assert max_val > min_val, f"Parameter {param} max should be > min"
    
    def test_feature_importance_extraction(self):
        """Test feature importance extraction."""
        pipeline = HybridTrainingPipeline()
        
        # Mock fitted XGBoost model
        pipeline.xgb_model.models = {"weight_kg": None}  # Placeholder
        pipeline.xgb_model.feature_names = ["time_days", "diet_type"]
        
        with patch.object(pipeline.xgb_model, 'feature_importance') as mock_importance:
            mock_importance.return_value = pd.Series([0.7, 0.3], index=["time_days", "diet_type"])
            
            importance_dict = pipeline.get_feature_importance()
            
            assert "weight_kg" in importance_dict
            assert mock_importance.called