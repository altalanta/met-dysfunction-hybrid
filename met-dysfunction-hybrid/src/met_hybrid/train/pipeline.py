"""Training pipeline for hybrid ODE + XGBoost approach."""

from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from loguru import logger
from scipy.optimize import minimize, least_squares

from ..io.schema import ODEParameters
from ..model.ode_system import MetabolicODESystem
from ..model.simulator import BatchODESimulator
from ..model.residual_xgb import ResidualXGBModel


class HybridTrainingPipeline:
    """Complete training pipeline for hybrid mechanistic+ML model."""
    
    def __init__(
        self,
        target_columns: Optional[List[str]] = None,
        ode_params_bounds: Optional[Dict[str, Tuple[float, float]]] = None,
        xgb_params: Optional[Dict] = None,
    ):
        """Initialize training pipeline.
        
        Args:
            target_columns: Target columns to model
            ode_params_bounds: Parameter bounds for ODE optimization
            xgb_params: XGBoost hyperparameters
        """
        if target_columns is None:
            target_columns = ["weight_kg", "leptin_ng_ml", "ghrelin_pg_ml"]
        
        self.target_columns = target_columns
        self.ode_system = MetabolicODESystem()
        self.simulator = BatchODESimulator(self.ode_system)
        self.xgb_model = ResidualXGBModel(target_columns, xgb_params)
        
        # Parameter bounds for ODE optimization
        if ode_params_bounds is None:
            ode_params_bounds = self.ode_system.get_parameter_bounds()
        self.ode_params_bounds = ode_params_bounds
        
        # Fitted components
        self.fitted_ode_params = None
        self.ode_training_history = None
        self.xgb_training_history = None
    
    def fit_ode_parameters(
        self,
        data: pd.DataFrame,
        method: str = "least_squares",
        max_iter: int = 100,
        progress_callback: Optional[callable] = None,
    ) -> ODEParameters:
        """Fit ODE parameters to minimize residuals.
        
        Args:
            data: Training data
            method: Optimization method ('least_squares', 'minimize')
            max_iter: Maximum iterations
            progress_callback: Optional progress callback
            
        Returns:
            Fitted ODE parameters
        """
        logger.info("Starting ODE parameter optimization")
        
        # Create parameter vector and bounds
        param_names = list(self.ode_params_bounds.keys())
        initial_params = ODEParameters()
        
        # Initial parameter vector
        x0 = np.array([getattr(initial_params, name) for name in param_names])
        
        # Parameter bounds
        bounds = [self.ode_params_bounds[name] for name in param_names]
        
        # Optimization state tracking
        self.ode_training_history = {
            "iterations": [],
            "objective_values": [],
            "parameter_history": [],
        }
        
        def objective_function(params_vector: np.ndarray) -> Union[float, np.ndarray]:
            """Objective function for parameter optimization."""
            # Create parameters object
            param_dict = dict(zip(param_names, params_vector))
            
            # Update default parameters
            parameters = ODEParameters()
            for name, value in param_dict.items():
                setattr(parameters, name, value)
            
            try:
                # Run batch simulation
                simulation_results = self.simulator.simulate_batch(
                    data=data,
                    parameters=parameters,
                    target_columns=self.target_columns,
                )
                
                # Compute residuals
                residual_df = self.simulator.compute_residuals(
                    simulation_results,
                    target_columns=self.target_columns,
                )
                
                # Calculate objective (RMSE across all targets)
                total_sse = 0
                n_observations = 0
                
                for target_col in self.target_columns:
                    residual_col = f"{target_col}_residual"
                    if residual_col in residual_df.columns:
                        residuals = residual_df[residual_col].dropna()
                        total_sse += np.sum(residuals ** 2)
                        n_observations += len(residuals)
                
                if n_observations == 0:
                    return 1e6  # Large penalty for invalid simulations
                
                rmse = np.sqrt(total_sse / n_observations)
                
                # Store history
                iteration = len(self.ode_training_history["iterations"])
                self.ode_training_history["iterations"].append(iteration)
                self.ode_training_history["objective_values"].append(rmse)
                self.ode_training_history["parameter_history"].append(params_vector.copy())
                
                if progress_callback:
                    progress_callback(iteration, rmse, param_dict)
                
                logger.debug(f"Iteration {iteration}: RMSE = {rmse:.4f}")
                
                if method == "least_squares":
                    # Return residuals vector for least squares
                    all_residuals = []
                    for target_col in self.target_columns:
                        residual_col = f"{target_col}_residual"
                        if residual_col in residual_df.columns:
                            residuals = residual_df[residual_col].dropna().values
                            all_residuals.extend(residuals)
                    
                    return np.array(all_residuals)
                else:
                    # Return scalar objective for minimize
                    return rmse
                    
            except Exception as e:
                logger.warning(f"Simulation failed during optimization: {e}")
                if method == "least_squares":
                    return np.full(1000, 1e6)  # Large residuals vector
                else:
                    return 1e6  # Large penalty
        
        # Run optimization
        if method == "least_squares":
            result = least_squares(
                objective_function,
                x0,
                bounds=([b[0] for b in bounds], [b[1] for b in bounds]),
                max_nfev=max_iter * len(x0),
                verbose=1,
            )
            optimal_params = result.x
            success = result.success
            
        elif method == "minimize":
            result = minimize(
                objective_function,
                x0,
                method="L-BFGS-B",
                bounds=bounds,
                options={"maxiter": max_iter},
            )
            optimal_params = result.x
            success = result.success
            
        else:
            raise ValueError(f"Unknown optimization method: {method}")
        
        if not success:
            logger.warning("ODE parameter optimization did not converge")
        
        # Create fitted parameters object
        fitted_params = ODEParameters()
        for name, value in zip(param_names, optimal_params):
            setattr(fitted_params, name, value)
        
        self.fitted_ode_params = fitted_params
        
        logger.info(f"ODE parameter optimization complete. Final RMSE: {self.ode_training_history['objective_values'][-1]:.4f}")
        return fitted_params
    
    def fit_xgb_model(
        self,
        data: pd.DataFrame,
        ode_parameters: Optional[ODEParameters] = None,
        validation_split: float = 0.2,
        early_stopping_rounds: int = 10,
    ) -> Dict[str, Dict]:
        """Fit XGBoost model on ODE residuals.
        
        Args:
            data: Training data
            ode_parameters: Fitted ODE parameters (uses fitted params if None)
            validation_split: Validation set fraction
            early_stopping_rounds: Early stopping patience
            
        Returns:
            XGBoost training history
        """
        if ode_parameters is None:
            if self.fitted_ode_params is None:
                raise ValueError("Must fit ODE parameters first or provide them")
            ode_parameters = self.fitted_ode_params
        
        logger.info("Training XGBoost residual model")
        
        # Generate ODE predictions
        simulation_results = self.simulator.simulate_batch(
            data=data,
            parameters=ode_parameters,
            target_columns=self.target_columns,
        )
        
        # Compute residuals
        residual_df = self.simulator.compute_residuals(
            simulation_results,
            target_columns=self.target_columns,
        )
        
        # Create features for XGBoost
        features_df = self.xgb_model.create_features(
            residual_data=residual_df,
            original_data=data,
        )
        
        # Fit XGBoost models
        self.xgb_training_history = self.xgb_model.fit(
            features_df=features_df,
            validation_split=validation_split,
            early_stopping_rounds=early_stopping_rounds,
        )
        
        logger.info("XGBoost training complete")
        return self.xgb_training_history
    
    def fit(
        self,
        data: pd.DataFrame,
        fit_ode: bool = True,
        fit_xgb: bool = True,
        ode_method: str = "least_squares",
        ode_max_iter: int = 100,
        xgb_validation_split: float = 0.2,
        progress_callback: Optional[callable] = None,
    ) -> Dict:
        """Fit complete hybrid model.
        
        Args:
            data: Training data
            fit_ode: Whether to fit ODE parameters
            fit_xgb: Whether to fit XGBoost model
            ode_method: ODE optimization method
            ode_max_iter: Maximum ODE iterations
            xgb_validation_split: XGBoost validation split
            progress_callback: Optional progress callback
            
        Returns:
            Dictionary with training results
        """
        training_results = {}
        
        # Step 1: Fit ODE parameters
        if fit_ode:
            ode_params = self.fit_ode_parameters(
                data=data,
                method=ode_method,
                max_iter=ode_max_iter,
                progress_callback=progress_callback,
            )
            training_results["ode_parameters"] = ode_params
            training_results["ode_history"] = self.ode_training_history
        
        # Step 2: Fit XGBoost model
        if fit_xgb:
            xgb_history = self.fit_xgb_model(
                data=data,
                validation_split=xgb_validation_split,
            )
            training_results["xgb_history"] = xgb_history
        
        return training_results
    
    def predict(
        self,
        data: pd.DataFrame,
        use_xgb: bool = True,
        return_components: bool = False,
    ) -> pd.DataFrame:
        """Make predictions using hybrid model.
        
        Args:
            data: Input data
            use_xgb: Whether to include XGBoost residual corrections
            return_components: Whether to return ODE and XGB components separately
            
        Returns:
            DataFrame with predictions
        """
        if self.fitted_ode_params is None:
            raise ValueError("Model must be fitted first")
        
        # Generate ODE predictions
        ode_predictions = self.simulator.predict_trajectories(
            data=data,
            parameters=self.fitted_ode_params,
            target_columns=self.target_columns,
        )
        
        if not use_xgb or len(self.xgb_model.models) == 0:
            # Return ODE predictions only
            result_df = ode_predictions.copy()
            for target_col in self.target_columns:
                pred_col = f"{target_col}_pred"
                if pred_col in result_df.columns:
                    result_df[f"{target_col}_hybrid_pred"] = result_df[pred_col]
            return result_df
        
        # Get XGBoost residual corrections
        simulation_results = self.simulator.simulate_batch(
            data=data,
            parameters=self.fitted_ode_params,
            target_columns=self.target_columns,
        )
        
        residual_df = self.simulator.compute_residuals(
            simulation_results,
            target_columns=self.target_columns,
        )
        
        features_df = self.xgb_model.create_features(
            residual_data=residual_df,
            original_data=data,
        )
        
        xgb_predictions = self.xgb_model.predict(features_df)
        
        # Combine ODE and XGBoost predictions
        result_df = ode_predictions.merge(
            xgb_predictions[["subject_id", "time_days"] + 
                           [f"{col}_residual_pred" for col in self.target_columns]],
            on=["subject_id", "time_days"],
            how="left"
        )
        
        # Create hybrid predictions
        for target_col in self.target_columns:
            ode_col = f"{target_col}_pred"
            xgb_col = f"{target_col}_residual_pred"
            hybrid_col = f"{target_col}_hybrid_pred"
            
            if ode_col in result_df.columns and xgb_col in result_df.columns:
                # Hybrid = ODE + XGBoost residual correction
                result_df[hybrid_col] = result_df[ode_col] + result_df[xgb_col].fillna(0)
            elif ode_col in result_df.columns:
                # Fall back to ODE only
                result_df[hybrid_col] = result_df[ode_col]
        
        if not return_components:
            # Remove intermediate columns
            drop_cols = [col for col in result_df.columns 
                        if col.endswith("_pred") and not col.endswith("_hybrid_pred")]
            result_df = result_df.drop(columns=drop_cols)
        
        return result_df
    
    def get_feature_importance(self) -> Dict[str, pd.Series]:
        """Get feature importance from XGBoost models.
        
        Returns:
            Dictionary mapping target columns to feature importance series
        """
        importance_dict = {}
        
        for target_col in self.target_columns:
            try:
                importance = self.xgb_model.feature_importance(target_col)
                importance_dict[target_col] = importance
            except ValueError:
                logger.warning(f"No feature importance available for {target_col}")
        
        return importance_dict
    
    def save_model(self, filepath: str) -> None:
        """Save fitted model components.
        
        Args:
            filepath: Path to save model (will create multiple files)
        """
        import pickle
        from pathlib import Path
        
        filepath = Path(filepath)
        filepath.parent.mkdir(parents=True, exist_ok=True)
        
        # Save model components
        model_data = {
            "ode_parameters": self.fitted_ode_params,
            "xgb_models": self.xgb_model.models,
            "xgb_label_encoders": self.xgb_model.label_encoders,
            "xgb_feature_names": self.xgb_model.feature_names,
            "target_columns": self.target_columns,
            "ode_training_history": self.ode_training_history,
            "xgb_training_history": self.xgb_training_history,
        }
        
        with open(filepath, "wb") as f:
            pickle.dump(model_data, f)
        
        logger.info(f"Model saved to {filepath}")
    
    def load_model(self, filepath: str) -> None:
        """Load fitted model components.
        
        Args:
            filepath: Path to model file
        """
        import pickle
        
        with open(filepath, "rb") as f:
            model_data = pickle.load(f)
        
        # Restore model components
        self.fitted_ode_params = model_data["ode_parameters"]
        self.xgb_model.models = model_data["xgb_models"]
        self.xgb_model.label_encoders = model_data["xgb_label_encoders"]
        self.xgb_model.feature_names = model_data["xgb_feature_names"]
        self.target_columns = model_data["target_columns"]
        self.ode_training_history = model_data.get("ode_training_history")
        self.xgb_training_history = model_data.get("xgb_training_history")
        
        logger.info(f"Model loaded from {filepath}")


def create_baseline_models(data: pd.DataFrame, target_columns: List[str]) -> Dict:
    """Create baseline models for comparison.
    
    Args:
        data: Training data
        target_columns: Target columns to model
        
    Returns:
        Dictionary with fitted baseline models
    """
    from sklearn.linear_model import LinearRegression
    from sklearn.ensemble import RandomForestRegressor
    from sklearn.preprocessing import LabelEncoder
    
    baselines = {}
    
    # Prepare features
    feature_cols = ["time_days"]
    if "diet_type" in data.columns:
        feature_cols.append("diet_type")
    if "species" in data.columns:
        feature_cols.append("species")
    
    X = data[feature_cols].copy()
    
    # Encode categorical variables
    label_encoders = {}
    for col in X.select_dtypes(include=["object"]).columns:
        le = LabelEncoder()
        X[col] = le.fit_transform(X[col].astype(str))
        label_encoders[col] = le
    
    # Fit models for each target
    for target_col in target_columns:
        if target_col not in data.columns:
            continue
        
        y = data[target_col].dropna()
        X_target = X.loc[y.index]
        
        # Linear regression baseline
        lr_model = LinearRegression()
        lr_model.fit(X_target, y)
        
        # Random forest baseline
        rf_model = RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1,
        )
        rf_model.fit(X_target, y)
        
        baselines[target_col] = {
            "linear_regression": lr_model,
            "random_forest": rf_model,
            "label_encoders": label_encoders,
            "feature_columns": feature_cols,
        }
    
    logger.info(f"Created baseline models for {len(baselines)} targets")
    return baselines