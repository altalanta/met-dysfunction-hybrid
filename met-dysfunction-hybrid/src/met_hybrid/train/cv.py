"""Cross-validation utilities for hybrid model evaluation."""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from loguru import logger
from sklearn.model_selection import KFold, GroupKFold, StratifiedKFold

from .pipeline import HybridTrainingPipeline, create_baseline_models


class HybridModelCV:
    """Cross-validation for hybrid mechanistic+ML models."""
    
    def __init__(
        self,
        cv_method: str = "group",
        n_splits: int = 5,
        group_column: str = "study_id",
        stratify_column: Optional[str] = None,
        random_state: int = 42,
    ):
        """Initialize cross-validation setup.
        
        Args:
            cv_method: CV method ('kfold', 'group', 'stratified')
            n_splits: Number of CV folds
            group_column: Column for group-based CV
            stratify_column: Column for stratified CV
            random_state: Random seed
        """
        self.cv_method = cv_method
        self.n_splits = n_splits
        self.group_column = group_column
        self.stratify_column = stratify_column
        self.random_state = random_state
        
        # Initialize CV splitter
        if cv_method == "kfold":
            self.cv_splitter = KFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=random_state,
            )
        elif cv_method == "group":
            self.cv_splitter = GroupKFold(n_splits=n_splits)
        elif cv_method == "stratified":
            self.cv_splitter = StratifiedKFold(
                n_splits=n_splits,
                shuffle=True,
                random_state=random_state,
            )
        else:
            raise ValueError(f"Unknown CV method: {cv_method}")
    
    def create_cv_splits(self, data: pd.DataFrame) -> List[Tuple[pd.DataFrame, pd.DataFrame]]:
        """Create cross-validation splits.
        
        Args:
            data: Input data
            
        Returns:
            List of (train_data, val_data) tuples
        """
        splits = []
        
        if self.cv_method == "group":
            # Group by specified column (e.g., study_id)
            if self.group_column not in data.columns:
                raise ValueError(f"Group column {self.group_column} not found in data")
            
            # Get unique groups
            groups = data[self.group_column].values
            unique_groups = data[self.group_column].unique()
            
            # Create group indices for splitting
            group_indices = np.arange(len(unique_groups))
            
            for train_group_idx, val_group_idx in self.cv_splitter.split(group_indices):
                train_groups = unique_groups[train_group_idx]
                val_groups = unique_groups[val_group_idx]
                
                train_mask = data[self.group_column].isin(train_groups)
                val_mask = data[self.group_column].isin(val_groups)
                
                train_data = data[train_mask].copy()
                val_data = data[val_mask].copy()
                
                splits.append((train_data, val_data))
        
        elif self.cv_method == "stratified":
            # Stratified split by specified column
            if self.stratify_column not in data.columns:
                raise ValueError(f"Stratify column {self.stratify_column} not found in data")
            
            # Use subject-level stratification
            subject_data = data.groupby("subject_id").first()
            stratify_values = subject_data[self.stratify_column].values
            subject_indices = np.arange(len(subject_data))
            
            for train_subj_idx, val_subj_idx in self.cv_splitter.split(subject_indices, stratify_values):
                train_subjects = subject_data.iloc[train_subj_idx].index
                val_subjects = subject_data.iloc[val_subj_idx].index
                
                train_mask = data["subject_id"].isin(train_subjects)
                val_mask = data["subject_id"].isin(val_subjects)
                
                train_data = data[train_mask].copy()
                val_data = data[val_mask].copy()
                
                splits.append((train_data, val_data))
        
        else:  # kfold
            # Standard k-fold on subjects
            subjects = data["subject_id"].unique()
            subject_indices = np.arange(len(subjects))
            
            for train_idx, val_idx in self.cv_splitter.split(subject_indices):
                train_subjects = subjects[train_idx]
                val_subjects = subjects[val_idx]
                
                train_mask = data["subject_id"].isin(train_subjects)
                val_mask = data["subject_id"].isin(val_subjects)
                
                train_data = data[train_mask].copy()
                val_data = data[val_mask].copy()
                
                splits.append((train_data, val_data))
        
        logger.info(f"Created {len(splits)} CV splits using {self.cv_method} method")
        return splits
    
    def evaluate_hybrid_model(
        self,
        data: pd.DataFrame,
        target_columns: Optional[List[str]] = None,
        pipeline_params: Optional[Dict] = None,
        fit_params: Optional[Dict] = None,
    ) -> Dict:
        """Evaluate hybrid model using cross-validation.
        
        Args:
            data: Input data
            target_columns: Target columns to evaluate
            pipeline_params: Parameters for HybridTrainingPipeline
            fit_params: Parameters for model fitting
            
        Returns:
            Dictionary with CV results
        """
        if target_columns is None:
            target_columns = ["weight_kg", "leptin_ng_ml", "ghrelin_pg_ml"]
        
        if pipeline_params is None:
            pipeline_params = {}
        
        if fit_params is None:
            fit_params = {}
        
        # Create CV splits
        cv_splits = self.create_cv_splits(data)
        
        # Initialize results storage
        cv_results = {
            "fold_results": [],
            "summary_metrics": {},
            "predictions": [],
        }
        
        for fold_idx, (train_data, val_data) in enumerate(cv_splits):
            logger.info(f"Evaluating fold {fold_idx + 1}/{len(cv_splits)}")
            
            fold_result = {
                "fold": fold_idx,
                "train_size": len(train_data),
                "val_size": len(val_data),
                "train_subjects": train_data["subject_id"].nunique(),
                "val_subjects": val_data["subject_id"].nunique(),
            }
            
            try:
                # Create and fit hybrid model
                pipeline = HybridTrainingPipeline(
                    target_columns=target_columns,
                    **pipeline_params
                )
                
                # Fit model on training data
                training_results = pipeline.fit(data=train_data, **fit_params)
                
                # Make predictions on validation data
                predictions = pipeline.predict(
                    data=val_data,
                    use_xgb=True,
                    return_components=True,
                )
                
                # Merge with actual values for evaluation
                val_predictions = val_data.merge(
                    predictions,
                    on=["subject_id", "time_days"],
                    how="inner"
                )
                
                # Calculate metrics
                fold_metrics = self._calculate_metrics(val_predictions, target_columns)
                fold_result.update(fold_metrics)
                
                # Store predictions
                val_predictions["fold"] = fold_idx
                cv_results["predictions"].append(val_predictions)
                
                # Store training info
                fold_result["ode_iterations"] = len(training_results.get("ode_history", {}).get("iterations", []))
                fold_result["xgb_models"] = list(training_results.get("xgb_history", {}).keys())
                
            except Exception as e:
                logger.error(f"Fold {fold_idx} failed: {e}")
                fold_result["error"] = str(e)
                
                # Fill with NaN metrics
                for target_col in target_columns:
                    fold_result[f"{target_col}_rmse"] = np.nan
                    fold_result[f"{target_col}_mae"] = np.nan
                    fold_result[f"{target_col}_r2"] = np.nan
            
            cv_results["fold_results"].append(fold_result)
        
        # Calculate summary statistics
        cv_results["summary_metrics"] = self._summarize_cv_results(
            cv_results["fold_results"], target_columns
        )
        
        logger.info("Cross-validation complete")
        return cv_results
    
    def compare_models(
        self,
        data: pd.DataFrame,
        target_columns: Optional[List[str]] = None,
        include_baselines: bool = True,
        model_configs: Optional[Dict] = None,
    ) -> Dict:
        """Compare multiple model configurations using CV.
        
        Args:
            data: Input data
            target_columns: Target columns to evaluate
            include_baselines: Whether to include baseline models
            model_configs: Dictionary of model configurations to compare
            
        Returns:
            Dictionary with comparison results
        """
        if target_columns is None:
            target_columns = ["weight_kg", "leptin_ng_ml", "ghrelin_pg_ml"]
        
        if model_configs is None:
            model_configs = {
                "hybrid_full": {},
                "ode_only": {"fit_xgb": False},
            }
        
        comparison_results = {}
        
        # Evaluate each model configuration
        for model_name, config in model_configs.items():
            logger.info(f"Evaluating model: {model_name}")
            
            pipeline_params = config.get("pipeline_params", {})
            fit_params = config.get("fit_params", {})
            
            results = self.evaluate_hybrid_model(
                data=data,
                target_columns=target_columns,
                pipeline_params=pipeline_params,
                fit_params=fit_params,
            )
            
            comparison_results[model_name] = results
        
        # Evaluate baseline models if requested
        if include_baselines:
            baseline_results = self._evaluate_baselines(data, target_columns)
            comparison_results.update(baseline_results)
        
        # Create comparison summary
        comparison_summary = self._create_comparison_summary(
            comparison_results, target_columns
        )
        
        return {
            "individual_results": comparison_results,
            "comparison_summary": comparison_summary,
        }
    
    def _calculate_metrics(
        self, predictions_df: pd.DataFrame, target_columns: List[str]
    ) -> Dict[str, float]:
        """Calculate evaluation metrics."""
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
        
        metrics = {}
        
        for target_col in target_columns:
            actual_col = target_col
            pred_col = f"{target_col}_hybrid_pred"
            
            if actual_col not in predictions_df.columns or pred_col not in predictions_df.columns:
                continue
            
            # Get valid (non-NaN) predictions
            mask = ~(predictions_df[actual_col].isna() | predictions_df[pred_col].isna())
            
            if mask.sum() == 0:
                continue
            
            y_true = predictions_df.loc[mask, actual_col]
            y_pred = predictions_df.loc[mask, pred_col]
            
            # Calculate metrics
            rmse = np.sqrt(mean_squared_error(y_true, y_pred))
            mae = mean_absolute_error(y_true, y_pred)
            r2 = r2_score(y_true, y_pred)
            
            # Additional metrics
            mape = np.mean(np.abs((y_true - y_pred) / y_true)) * 100  # Mean Absolute Percentage Error
            bias = np.mean(y_pred - y_true)  # Mean bias
            
            metrics[f"{target_col}_rmse"] = rmse
            metrics[f"{target_col}_mae"] = mae
            metrics[f"{target_col}_r2"] = r2
            metrics[f"{target_col}_mape"] = mape
            metrics[f"{target_col}_bias"] = bias
            metrics[f"{target_col}_n_points"] = len(y_true)
        
        return metrics
    
    def _summarize_cv_results(
        self, fold_results: List[Dict], target_columns: List[str]
    ) -> Dict[str, Dict[str, float]]:
        """Summarize cross-validation results across folds."""
        summary = {}
        
        # Extract metrics across folds
        for target_col in target_columns:
            metrics = ["rmse", "mae", "r2", "mape", "bias"]
            
            target_summary = {}
            
            for metric in metrics:
                metric_key = f"{target_col}_{metric}"
                values = [fold.get(metric_key) for fold in fold_results]
                values = [v for v in values if not np.isnan(v)]
                
                if values:
                    target_summary[f"{metric}_mean"] = np.mean(values)
                    target_summary[f"{metric}_std"] = np.std(values)
                    target_summary[f"{metric}_min"] = np.min(values)
                    target_summary[f"{metric}_max"] = np.max(values)
                else:
                    target_summary[f"{metric}_mean"] = np.nan
                    target_summary[f"{metric}_std"] = np.nan
                    target_summary[f"{metric}_min"] = np.nan
                    target_summary[f"{metric}_max"] = np.nan
            
            summary[target_col] = target_summary
        
        # Overall summary
        successful_folds = [f for f in fold_results if "error" not in f]
        summary["overall"] = {
            "n_folds": len(fold_results),
            "successful_folds": len(successful_folds),
            "success_rate": len(successful_folds) / len(fold_results),
        }
        
        return summary
    
    def _evaluate_baselines(
        self, data: pd.DataFrame, target_columns: List[str]
    ) -> Dict:
        """Evaluate baseline models using CV."""
        baseline_results = {}
        
        # Create baseline models for each fold
        cv_splits = self.create_cv_splits(data)
        
        baseline_names = ["linear_regression", "random_forest"]
        
        for baseline_name in baseline_names:
            logger.info(f"Evaluating baseline: {baseline_name}")
            
            fold_results = []
            all_predictions = []
            
            for fold_idx, (train_data, val_data) in enumerate(cv_splits):
                try:
                    # Fit baseline models
                    baselines = create_baseline_models(train_data, target_columns)
                    
                    # Make predictions
                    predictions = []
                    
                    for _, row in val_data.iterrows():
                        pred_row = {
                            "subject_id": row["subject_id"],
                            "time_days": row["time_days"],
                            "fold": fold_idx,
                        }
                        
                        for target_col in target_columns:
                            if target_col in baselines:
                                model_info = baselines[target_col]
                                model = model_info[baseline_name]
                                
                                # Prepare features
                                feature_data = row[model_info["feature_columns"]].values.reshape(1, -1)
                                
                                # Handle categorical encoding
                                for i, col in enumerate(model_info["feature_columns"]):
                                    if col in model_info["label_encoders"]:
                                        le = model_info["label_encoders"][col]
                                        try:
                                            feature_data[0, i] = le.transform([str(row[col])])[0]
                                        except ValueError:
                                            feature_data[0, i] = 0  # Unknown category
                                
                                # Make prediction
                                pred_value = model.predict(feature_data)[0]
                                pred_row[f"{target_col}_hybrid_pred"] = pred_value
                                pred_row[target_col] = row[target_col]
                        
                        predictions.append(pred_row)
                    
                    pred_df = pd.DataFrame(predictions)
                    all_predictions.append(pred_df)
                    
                    # Calculate metrics for this fold
                    fold_metrics = self._calculate_metrics(pred_df, target_columns)
                    fold_metrics["fold"] = fold_idx
                    fold_metrics["train_size"] = len(train_data)
                    fold_metrics["val_size"] = len(val_data)
                    
                    fold_results.append(fold_metrics)
                    
                except Exception as e:
                    logger.error(f"Baseline {baseline_name} fold {fold_idx} failed: {e}")
                    fold_results.append({"fold": fold_idx, "error": str(e)})
            
            # Summarize results
            summary_metrics = self._summarize_cv_results(fold_results, target_columns)
            
            baseline_results[baseline_name] = {
                "fold_results": fold_results,
                "summary_metrics": summary_metrics,
                "predictions": all_predictions,
            }
        
        return baseline_results
    
    def _create_comparison_summary(
        self, comparison_results: Dict, target_columns: List[str]
    ) -> pd.DataFrame:
        """Create summary table comparing all models."""
        summary_rows = []
        
        for model_name, results in comparison_results.items():
            summary_metrics = results["summary_metrics"]
            
            row = {"model": model_name}
            
            for target_col in target_columns:
                if target_col in summary_metrics:
                    target_metrics = summary_metrics[target_col]
                    row[f"{target_col}_rmse"] = target_metrics.get("rmse_mean", np.nan)
                    row[f"{target_col}_rmse_std"] = target_metrics.get("rmse_std", np.nan)
                    row[f"{target_col}_r2"] = target_metrics.get("r2_mean", np.nan)
                    row[f"{target_col}_r2_std"] = target_metrics.get("r2_std", np.nan)
            
            # Overall metrics
            if "overall" in summary_metrics:
                row["success_rate"] = summary_metrics["overall"]["success_rate"]
            
            summary_rows.append(row)
        
        return pd.DataFrame(summary_rows)