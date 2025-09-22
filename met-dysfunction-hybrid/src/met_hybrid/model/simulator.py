"""Batch ODE simulation utilities for metabolic dysfunction modeling."""

from typing import Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from loguru import logger
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp

from ..io.schema import ODEParameters, ODEState
from .ode_system import MetabolicODESystem


class BatchODESimulator:
    """Batch simulator for multiple subjects and parameter sets."""
    
    def __init__(
        self,
        ode_system: Optional[MetabolicODESystem] = None,
        n_jobs: int = -1,
    ):
        """Initialize batch simulator.
        
        Args:
            ode_system: ODE system instance
            n_jobs: Number of parallel jobs (-1 for all CPUs)
        """
        self.ode_system = ode_system if ode_system is not None else MetabolicODESystem()
        self.n_jobs = mp.cpu_count() if n_jobs == -1 else n_jobs
    
    def simulate_subject(
        self,
        subject_data: pd.DataFrame,
        parameters: Optional[ODEParameters] = None,
        target_columns: Optional[List[str]] = None,
    ) -> Dict[str, np.ndarray]:
        """Simulate a single subject's trajectory.
        
        Args:
            subject_data: DataFrame with subject's time series data
            parameters: ODE parameters (uses system default if None)
            target_columns: Columns to extract as targets
            
        Returns:
            Dictionary with simulation results and targets
        """
        if parameters is not None:
            # Create temporary ODE system with custom parameters
            ode_system = MetabolicODESystem(parameters)
        else:
            ode_system = self.ode_system
        
        # Extract time points and sort
        subject_data = subject_data.sort_values("time_days")
        time_points = subject_data["time_days"].values
        
        # Determine initial state from data
        initial_data = subject_data.iloc[0]
        
        # Use data values if available, otherwise estimate
        fat_mass = initial_data.get("fat_mass_kg", initial_data["weight_kg"] * 0.25)
        lean_mass = initial_data.get("lean_mass_kg", initial_data["weight_kg"] * 0.75)
        leptin = initial_data.get("leptin_ng_ml", 5.0)
        ghrelin = initial_data.get("ghrelin_pg_ml", 800.0)
        
        initial_state = ODEState(
            fat_mass=fat_mass,
            lean_mass=lean_mass,
            leptin=leptin,
            ghrelin=ghrelin,
            satiety=0.5,
        )
        
        # Create energy intake schedule
        energy_intake_schedule = []
        for _, row in subject_data.iterrows():
            energy_intake = row.get("kcal_in", 2000.0)  # Default if missing
            energy_intake_schedule.append((row["time_days"], energy_intake))
        
        # Create diet schedule
        diet_schedule = []
        for _, row in subject_data.iterrows():
            diet_type = row.get("diet_type", "HC")  # Default to high-carb
            diet_schedule.append((row["time_days"], diet_type))
        
        # Run simulation
        t_span = (time_points[0], time_points[-1])
        results = ode_system.simulate(
            initial_state=initial_state,
            energy_intake_schedule=energy_intake_schedule,
            diet_schedule=diet_schedule,
            t_span=t_span,
            t_eval=time_points,
        )
        
        # Extract targets from data if specified
        if target_columns is None:
            target_columns = ["weight_kg", "leptin_ng_ml", "ghrelin_pg_ml"]
        
        targets = {}
        for col in target_columns:
            if col in subject_data.columns:
                if col == "weight_kg":
                    # Use total weight from simulation for consistency
                    targets[col] = subject_data[col].values
                else:
                    targets[col] = subject_data[col].values
        
        # Add subject identifier
        results["subject_id"] = subject_data["subject_id"].iloc[0]
        results["targets"] = targets
        
        return results
    
    def simulate_batch(
        self,
        data: pd.DataFrame,
        parameters: Optional[ODEParameters] = None,
        target_columns: Optional[List[str]] = None,
        progress_callback: Optional[callable] = None,
    ) -> List[Dict[str, np.ndarray]]:
        """Simulate multiple subjects in parallel.
        
        Args:
            data: DataFrame with multiple subjects
            parameters: ODE parameters (shared across subjects)
            target_columns: Target columns to extract
            progress_callback: Optional callback for progress updates
            
        Returns:
            List of simulation results for each subject
        """
        subjects = data.groupby("subject_id")
        n_subjects = len(subjects)
        
        logger.info(f"Starting batch simulation for {n_subjects} subjects")
        
        # Prepare simulation tasks
        simulation_tasks = []
        for subject_id, subject_data in subjects:
            simulation_tasks.append((subject_data, parameters, target_columns))
        
        # Run simulations in parallel
        results = []
        if self.n_jobs == 1:
            # Sequential processing
            for i, (subject_data, params, targets) in enumerate(simulation_tasks):
                try:
                    result = self.simulate_subject(subject_data, params, targets)
                    results.append(result)
                    
                    if progress_callback:
                        progress_callback(i + 1, n_subjects)
                        
                except Exception as e:
                    logger.error(f"Simulation failed for subject {subject_data['subject_id'].iloc[0]}: {e}")
                    continue
        else:
            # Parallel processing
            with ProcessPoolExecutor(max_workers=self.n_jobs) as executor:
                # Submit all tasks
                future_to_task = {}
                for task in simulation_tasks:
                    future = executor.submit(self._simulate_subject_wrapper, task)
                    future_to_task[future] = task
                
                # Collect results as they complete
                completed = 0
                for future in as_completed(future_to_task):
                    try:
                        result = future.result()
                        results.append(result)
                    except Exception as e:
                        task = future_to_task[future]
                        subject_data = task[0]
                        subject_id = subject_data["subject_id"].iloc[0]
                        logger.error(f"Simulation failed for subject {subject_id}: {e}")
                    
                    completed += 1
                    if progress_callback:
                        progress_callback(completed, n_subjects)
        
        logger.info(f"Batch simulation complete: {len(results)}/{n_subjects} subjects successful")
        return results
    
    def _simulate_subject_wrapper(self, task: Tuple) -> Dict[str, np.ndarray]:
        """Wrapper for parallel simulation (needed for multiprocessing)."""
        subject_data, parameters, target_columns = task
        
        # Create new ODE system instance (can't pickle class methods)
        ode_system = MetabolicODESystem(parameters)
        simulator = BatchODESimulator(ode_system, n_jobs=1)
        
        return simulator.simulate_subject(subject_data, parameters, target_columns)
    
    def parameter_sweep(
        self,
        data: pd.DataFrame,
        parameter_grid: Dict[str, List[float]],
        target_columns: Optional[List[str]] = None,
        scoring_func: Optional[callable] = None,
    ) -> pd.DataFrame:
        """Perform parameter sweep across multiple parameter combinations.
        
        Args:
            data: DataFrame with subject data
            parameter_grid: Dictionary mapping parameter names to value lists
            target_columns: Target columns for evaluation
            scoring_func: Function to score simulation vs. targets
            
        Returns:
            DataFrame with parameter combinations and scores
        """
        from itertools import product
        
        # Generate all parameter combinations
        param_names = list(parameter_grid.keys())
        param_values = list(parameter_grid.values())
        param_combinations = list(product(*param_values))
        
        logger.info(f"Starting parameter sweep with {len(param_combinations)} combinations")
        
        results = []
        
        for i, param_combo in enumerate(param_combinations):
            # Create parameter object
            param_dict = dict(zip(param_names, param_combo))
            
            # Start with default parameters and update
            parameters = ODEParameters()
            for name, value in param_dict.items():
                setattr(parameters, name, value)
            
            # Run batch simulation
            try:
                sim_results = self.simulate_batch(
                    data=data,
                    parameters=parameters,
                    target_columns=target_columns,
                )
                
                # Calculate score if scoring function provided
                score = None
                if scoring_func is not None:
                    score = scoring_func(sim_results)
                
                # Store results
                result_row = param_dict.copy()
                result_row["score"] = score
                result_row["n_subjects"] = len(sim_results)
                results.append(result_row)
                
                logger.info(f"Parameter combination {i+1}/{len(param_combinations)} complete")
                
            except Exception as e:
                logger.error(f"Parameter combination {i+1} failed: {e}")
                continue
        
        return pd.DataFrame(results)
    
    def compute_residuals(
        self,
        simulation_results: List[Dict[str, np.ndarray]],
        target_columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Compute residuals between simulation and target data.
        
        Args:
            simulation_results: Results from simulate_batch
            target_columns: Columns to compute residuals for
            
        Returns:
            DataFrame with residuals for each subject and time point
        """
        if target_columns is None:
            target_columns = ["weight_kg", "leptin_ng_ml", "ghrelin_pg_ml"]
        
        residual_records = []
        
        for result in simulation_results:
            subject_id = result["subject_id"]
            time_points = result["time"]
            targets = result["targets"]
            
            for i, t in enumerate(time_points):
                record = {
                    "subject_id": subject_id,
                    "time_days": t,
                }
                
                for col in target_columns:
                    if col in targets:
                        # Map column names to simulation outputs
                        if col == "weight_kg":
                            sim_value = result["total_weight"][i]
                        elif col == "leptin_ng_ml":
                            sim_value = result["leptin"][i]
                        elif col == "ghrelin_pg_ml":
                            sim_value = result["ghrelin"][i]
                        else:
                            continue
                        
                        target_value = targets[col][i]
                        residual = target_value - sim_value
                        
                        record[f"{col}_target"] = target_value
                        record[f"{col}_predicted"] = sim_value
                        record[f"{col}_residual"] = residual
                        record[f"{col}_relative_error"] = residual / target_value if target_value != 0 else 0
                
                residual_records.append(record)
        
        return pd.DataFrame(residual_records)
    
    def predict_trajectories(
        self,
        data: pd.DataFrame,
        parameters: ODEParameters,
        target_columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Generate predictions for all subjects.
        
        Args:
            data: Input data
            parameters: Fitted ODE parameters
            target_columns: Columns to include in output
            
        Returns:
            DataFrame with predictions for all subjects
        """
        simulation_results = self.simulate_batch(
            data=data,
            parameters=parameters,
            target_columns=target_columns,
        )
        
        # Convert to DataFrame format
        prediction_records = []
        
        for result in simulation_results:
            subject_id = result["subject_id"]
            time_points = result["time"]
            
            for i, t in enumerate(time_points):
                record = {
                    "subject_id": subject_id,
                    "time_days": t,
                    "weight_kg_pred": result["total_weight"][i],
                    "fat_mass_kg_pred": result["fat_mass"][i],
                    "lean_mass_kg_pred": result["lean_mass"][i],
                    "leptin_ng_ml_pred": result["leptin"][i],
                    "ghrelin_pg_ml_pred": result["ghrelin"][i],
                    "satiety_pred": result["satiety"][i],
                    "energy_expenditure_pred": result["energy_expenditure"][i],
                    "energy_balance_pred": result["energy_balance"][i],
                }
                
                prediction_records.append(record)
        
        return pd.DataFrame(prediction_records)