"""XGBoost residual modeling for hybrid approach."""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
import xgboost as xgb
from loguru import logger
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder


class ResidualXGBModel:
    """XGBoost model for residual prediction in hybrid approach."""
    
    def __init__(
        self,
        target_columns: Optional[List[str]] = None,
        xgb_params: Optional[Dict] = None,
    ):
        """Initialize XGBoost residual model.
        
        Args:
            target_columns: Target columns to model residuals for
            xgb_params: XGBoost hyperparameters
        """
        if target_columns is None:
            target_columns = ["weight_kg", "leptin_ng_ml", "ghrelin_pg_ml"]
        
        self.target_columns = target_columns
        self.models = {}  # Separate model for each target
        self.label_encoders = {}  # For categorical features
        self.feature_names = None
        
        # Default XGBoost parameters optimized for residual modeling
        default_params = {
            "objective": "reg:squarederror",
            "max_depth": 3,  # Shallow trees to avoid overfitting
            "learning_rate": 0.1,
            "n_estimators": 100,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_alpha": 0.1,  # L1 regularization
            "reg_lambda": 1.0,  # L2 regularization
            "random_state": 42,
            "n_jobs": -1,
        }
        
        if xgb_params:
            default_params.update(xgb_params)
        
        self.xgb_params = default_params
    
    def create_features(
        self,
        residual_data: pd.DataFrame,
        original_data: Optional[pd.DataFrame] = None,
        lag_steps: int = 3,
    ) -> pd.DataFrame:
        """Create features for XGBoost model.
        
        Args:
            residual_data: DataFrame with residuals from ODE model
            original_data: Original data for additional features
            lag_steps: Number of lag steps for temporal features
            
        Returns:
            DataFrame with engineered features
        """
        features_df = residual_data.copy()
        
        # Sort by subject and time
        features_df = features_df.sort_values(["subject_id", "time_days"])
        
        # Time-based features
        features_df["time_weeks"] = features_df["time_days"] / 7.0
        features_df["time_months"] = features_df["time_days"] / 30.44
        
        # Time period indicators
        features_df["is_baseline"] = (features_df["time_days"] <= 14).astype(int)
        features_df["is_early_intervention"] = (
            (features_df["time_days"] > 14) & (features_df["time_days"] <= 60)
        ).astype(int)
        features_df["is_late_intervention"] = (features_df["time_days"] > 60).astype(int)
        
        # Add original data features if provided
        if original_data is not None:
            # Merge with original data
            merge_cols = ["subject_id", "time_days"]
            features_df = features_df.merge(
                original_data[merge_cols + ["species", "study_id", "diet_type"]],
                on=merge_cols,
                how="left"
            )
        
        # Diet type features (if available)
        if "diet_type" in features_df.columns:
            features_df["is_high_carb"] = (features_df["diet_type"] == "HC").astype(int)
            features_df["is_high_fat"] = (features_df["diet_type"] == "HF").astype(int)
        
        # Create lag features for residuals
        for target_col in self.target_columns:
            residual_col = f"{target_col}_residual"
            if residual_col in features_df.columns:
                for lag in range(1, lag_steps + 1):
                    lag_col = f"{residual_col}_lag_{lag}"
                    features_df[lag_col] = features_df.groupby("subject_id")[residual_col].shift(lag)
        
        # Create rolling statistics for residuals
        window_sizes = [3, 7]  # 3-day and 7-day windows
        for target_col in self.target_columns:
            residual_col = f"{target_col}_residual"
            if residual_col in features_df.columns:
                for window in window_sizes:
                    # Rolling mean
                    features_df[f"{residual_col}_rolling_mean_{window}"] = (
                        features_df.groupby("subject_id")[residual_col]
                        .rolling(window=window, min_periods=1)
                        .mean()
                        .reset_index(level=0, drop=True)
                    )
                    
                    # Rolling std
                    features_df[f"{residual_col}_rolling_std_{window}"] = (
                        features_df.groupby("subject_id")[residual_col]
                        .rolling(window=window, min_periods=1)
                        .std()
                        .reset_index(level=0, drop=True)
                    )
        
        # Subject-level features (computed once per subject)
        subject_features = []
        for subject_id, subject_df in features_df.groupby("subject_id"):
            subject_data = {"subject_id": subject_id}
            
            # Baseline values
            baseline_mask = subject_df["time_days"] <= 14
            if baseline_mask.any():
                baseline_data = subject_df[baseline_mask]
                for target_col in self.target_columns:
                    target_baseline_col = f"{target_col}_target"
                    if target_baseline_col in baseline_data.columns:
                        baseline_mean = baseline_data[target_baseline_col].mean()
                        subject_data[f"{target_col}_baseline"] = baseline_mean
            
            # Study characteristics
            if "study_id" in subject_df.columns:
                subject_data["study_id"] = subject_df["study_id"].iloc[0]
            if "species" in subject_df.columns:
                subject_data["species"] = subject_df["species"].iloc[0]
            
            # Trajectory characteristics
            if len(subject_df) > 1:
                # Weight change rate
                if "weight_kg_target" in subject_df.columns:
                    weight_change = (
                        subject_df["weight_kg_target"].iloc[-1] - 
                        subject_df["weight_kg_target"].iloc[0]
                    )
                    time_span = subject_df["time_days"].iloc[-1] - subject_df["time_days"].iloc[0]
                    subject_data["weight_change_rate"] = weight_change / time_span if time_span > 0 else 0
            
            subject_features.append(subject_data)
        
        # Merge subject features
        subject_features_df = pd.DataFrame(subject_features)
        features_df = features_df.merge(subject_features_df, on="subject_id", how="left")
        
        logger.info(f"Created features: {features_df.shape[1]} columns, {features_df.shape[0]} rows")
        return features_df
    
    def prepare_training_data(
        self,
        features_df: pd.DataFrame,
        exclude_features: Optional[List[str]] = None,
    ) -> Tuple[pd.DataFrame, Dict[str, pd.Series]]:
        """Prepare features and targets for training.
        
        Args:
            features_df: DataFrame with features and targets
            exclude_features: Features to exclude from model
            
        Returns:
            Tuple of (feature DataFrame, target dictionary)
        """
        if exclude_features is None:
            exclude_features = [
                "subject_id", "time_days", "study_id",
                # Exclude target and predicted columns
            ] + [f"{col}_target" for col in self.target_columns] + [
                f"{col}_predicted" for col in self.target_columns
            ]
        
        # Identify feature columns
        feature_cols = [
            col for col in features_df.columns
            if col not in exclude_features and not col.endswith("_residual")
        ]
        
        # Prepare features
        X = features_df[feature_cols].copy()
        
        # Handle categorical variables
        categorical_cols = X.select_dtypes(include=["object"]).columns.tolist()
        for col in categorical_cols:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                X[col] = self.label_encoders[col].fit_transform(X[col].astype(str))
            else:
                X[col] = self.label_encoders[col].transform(X[col].astype(str))
        
        # Prepare targets
        y_dict = {}
        for target_col in self.target_columns:
            residual_col = f"{target_col}_residual"
            if residual_col in features_df.columns:
                y_dict[target_col] = features_df[residual_col].copy()
        
        # Store feature names for later use
        self.feature_names = X.columns.tolist()
        
        # Fill NaN values
        X = X.fillna(0)  # Simple strategy for missing values
        
        logger.info(f"Prepared training data: {X.shape[1]} features, {len(y_dict)} targets")
        return X, y_dict
    
    def fit(
        self,
        features_df: pd.DataFrame,
        validation_split: float = 0.2,
        early_stopping_rounds: int = 10,
        verbose: bool = True,
    ) -> Dict[str, Dict]:
        """Fit XGBoost models for each target.
        
        Args:
            features_df: DataFrame with features and residuals
            validation_split: Fraction for validation set
            early_stopping_rounds: Early stopping patience
            verbose: Whether to print training progress
            
        Returns:
            Dictionary with training history for each target
        """
        X, y_dict = self.prepare_training_data(features_df)
        
        training_history = {}
        
        for target_col in self.target_columns:
            if target_col not in y_dict:
                logger.warning(f"Target {target_col} not found in data, skipping")
                continue
            
            logger.info(f"Training XGBoost model for {target_col}")
            
            y = y_dict[target_col]
            
            # Remove NaN targets
            valid_mask = ~y.isna()
            X_valid = X[valid_mask]
            y_valid = y[valid_mask]
            
            if len(y_valid) == 0:
                logger.warning(f"No valid targets for {target_col}, skipping")
                continue
            
            # Train/validation split
            X_train, X_val, y_train, y_val = train_test_split(
                X_valid, y_valid,
                test_size=validation_split,
                random_state=42,
                stratify=None,  # Regression task
            )
            
            # Create XGBoost model
            model = xgb.XGBRegressor(**self.xgb_params)
            
            # Fit with early stopping
            model.fit(
                X_train, y_train,
                eval_set=[(X_train, y_train), (X_val, y_val)],
                eval_metric="rmse",
                early_stopping_rounds=early_stopping_rounds,
                verbose=verbose,
            )
            
            # Store model and history
            self.models[target_col] = model
            
            # Get training history
            evals_result = model.evals_result()
            training_history[target_col] = {
                "train_rmse": evals_result["validation_0"]["rmse"],
                "val_rmse": evals_result["validation_1"]["rmse"],
                "best_iteration": model.best_iteration,
                "feature_importance": dict(zip(
                    self.feature_names,
                    model.feature_importances_
                )),
            }
            
            logger.info(
                f"Model {target_col}: Best iteration {model.best_iteration}, "
                f"Val RMSE: {evals_result['validation_1']['rmse'][model.best_iteration]:.4f}"
            )
        
        logger.info(f"Training complete for {len(self.models)} targets")
        return training_history
    
    def predict(
        self,
        features_df: pd.DataFrame,
        return_uncertainty: bool = False,
    ) -> pd.DataFrame:
        """Predict residuals using fitted models.
        
        Args:
            features_df: DataFrame with features
            return_uncertainty: Whether to return prediction uncertainty
            
        Returns:
            DataFrame with residual predictions
        """
        X, _ = self.prepare_training_data(features_df)
        
        predictions = features_df[["subject_id", "time_days"]].copy()
        
        for target_col in self.target_columns:
            if target_col not in self.models:
                logger.warning(f"No trained model for {target_col}")
                continue
            
            model = self.models[target_col]
            
            # Make predictions
            y_pred = model.predict(X)
            predictions[f"{target_col}_residual_pred"] = y_pred
            
            # Uncertainty estimation (optional)
            if return_uncertainty:
                # Use prediction variance from ensemble of trees
                # This is an approximation - for true uncertainty, use quantile regression
                leaf_indices = model.apply(X)
                
                # Compute variance across trees (simplified)
                tree_predictions = []
                for tree_idx in range(model.n_estimators):
                    # Get individual tree predictions (approximation)
                    tree_pred = model.predict(X, ntree_limit=tree_idx + 1)
                    tree_predictions.append(tree_pred)
                
                tree_predictions = np.array(tree_predictions)
                pred_std = np.std(tree_predictions, axis=0)
                predictions[f"{target_col}_residual_std"] = pred_std
        
        return predictions
    
    def feature_importance(self, target_col: str, importance_type: str = "gain") -> pd.Series:
        """Get feature importance for a specific target.
        
        Args:
            target_col: Target column name
            importance_type: Type of importance ('gain', 'weight', 'cover')
            
        Returns:
            Series with feature importances
        """
        if target_col not in self.models:
            raise ValueError(f"No trained model for {target_col}")
        
        model = self.models[target_col]
        
        if importance_type == "gain":
            importances = model.feature_importances_
        else:
            # Get importance from booster
            importance_dict = model.get_booster().get_score(importance_type=importance_type)
            importances = [importance_dict.get(f, 0) for f in self.feature_names]
        
        return pd.Series(importances, index=self.feature_names).sort_values(ascending=False)
    
    def hyperparameter_tuning(
        self,
        features_df: pd.DataFrame,
        param_grid: Optional[Dict[str, List]] = None,
        cv_folds: int = 5,
        scoring: str = "neg_mean_squared_error",
    ) -> Dict[str, Dict]:
        """Perform hyperparameter tuning for each target.
        
        Args:
            features_df: Training data
            param_grid: Parameter grid for tuning
            cv_folds: Number of CV folds
            scoring: Scoring metric
            
        Returns:
            Dictionary with best parameters for each target
        """
        from sklearn.model_selection import GridSearchCV
        
        if param_grid is None:
            param_grid = {
                "max_depth": [2, 3, 4],
                "learning_rate": [0.05, 0.1, 0.2],
                "n_estimators": [50, 100, 200],
                "reg_alpha": [0.0, 0.1, 1.0],
                "reg_lambda": [0.1, 1.0, 10.0],
            }
        
        X, y_dict = self.prepare_training_data(features_df)
        
        best_params = {}
        
        for target_col in self.target_columns:
            if target_col not in y_dict:
                continue
            
            logger.info(f"Tuning hyperparameters for {target_col}")
            
            y = y_dict[target_col]
            valid_mask = ~y.isna()
            X_valid = X[valid_mask]
            y_valid = y[valid_mask]
            
            # Create base model
            base_model = xgb.XGBRegressor(
                random_state=42,
                n_jobs=1,  # GridSearchCV handles parallelization
            )
            
            # Grid search
            grid_search = GridSearchCV(
                base_model,
                param_grid,
                cv=cv_folds,
                scoring=scoring,
                n_jobs=-1,
                verbose=1,
            )
            
            grid_search.fit(X_valid, y_valid)
            
            best_params[target_col] = {
                "best_params": grid_search.best_params_,
                "best_score": grid_search.best_score_,
                "cv_results": grid_search.cv_results_,
            }
            
            logger.info(f"Best params for {target_col}: {grid_search.best_params_}")
            logger.info(f"Best score: {grid_search.best_score_:.4f}")
        
        return best_params