"""Data loading utilities for metabolic dysfunction modeling."""

from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd
from loguru import logger

from .schema import validate_dataframe_schema
from .units import harmonize_units, infer_species_scaling


def load_csv(
    file_path: Union[str, Path],
    unit_map: Optional[Dict[str, Dict[str, str]]] = None,
    validate: bool = True,
    scale_species: bool = True,
) -> pd.DataFrame:
    """Load and preprocess CSV data.
    
    Args:
        file_path: Path to CSV file
        unit_map: Optional unit conversion mapping
        validate: Whether to validate against schema
        scale_species: Whether to apply cross-species scaling
        
    Returns:
        Preprocessed DataFrame
    """
    logger.info(f"Loading data from {file_path}")
    
    df = pd.read_csv(file_path)
    logger.info(f"Loaded {len(df)} records from {file_path}")
    
    # Apply unit harmonization if specified
    if unit_map:
        logger.info("Harmonizing units")
        df = harmonize_units(df, unit_map)
    
    # Apply species scaling if requested
    if scale_species and "species" in df.columns:
        logger.info("Applying cross-species scaling")
        df = infer_species_scaling(df)
    
    # Validate schema if requested
    if validate:
        logger.info("Validating data schema")
        df = validate_dataframe_schema(df)
    
    logger.info(f"Preprocessing complete: {len(df)} valid records")
    return df


def load_multiple_csv(
    file_paths: List[Union[str, Path]],
    unit_map: Optional[Dict[str, Dict[str, str]]] = None,
    validate: bool = True,
    scale_species: bool = True,
) -> pd.DataFrame:
    """Load and combine multiple CSV files.
    
    Args:
        file_paths: List of CSV file paths
        unit_map: Optional unit conversion mapping
        validate: Whether to validate against schema
        scale_species: Whether to apply cross-species scaling
        
    Returns:
        Combined preprocessed DataFrame
    """
    dfs = []
    
    for file_path in file_paths:
        df = load_csv(
            file_path=file_path,
            unit_map=unit_map,
            validate=validate,
            scale_species=scale_species,
        )
        dfs.append(df)
    
    combined_df = pd.concat(dfs, ignore_index=True)
    logger.info(f"Combined {len(file_paths)} files: {len(combined_df)} total records")
    
    return combined_df


def generate_synthetic_data(
    n_subjects: int = 100,
    n_timepoints: int = 50,
    study_duration_days: int = 180,
    species: str = "human",
    diet_types: Optional[List[str]] = None,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic metabolic data for testing and demos.
    
    Args:
        n_subjects: Number of subjects
        n_timepoints: Number of timepoints per subject
        study_duration_days: Study duration in days
        species: Subject species
        diet_types: List of diet types to include
        random_seed: Random seed for reproducibility
        
    Returns:
        Synthetic DataFrame matching expected schema
    """
    np.random.seed(random_seed)
    
    if diet_types is None:
        diet_types = ["HC", "HF"]
    
    records = []
    
    for subject_idx in range(n_subjects):
        subject_id = f"SUBJ_{subject_idx:03d}"
        study_id = f"STUDY_{subject_idx // 20}"  # 20 subjects per study
        diet_type = np.random.choice(diet_types)
        
        # Generate baseline characteristics
        if species == "human":
            baseline_weight = np.random.normal(80, 15)  # kg
            baseline_fat_pct = np.random.normal(0.25, 0.05)
        elif species == "mouse":
            baseline_weight = np.random.normal(0.025, 0.005)  # kg
            baseline_fat_pct = np.random.normal(0.15, 0.03)
        else:  # rat
            baseline_weight = np.random.normal(0.3, 0.05)  # kg
            baseline_fat_pct = np.random.normal(0.18, 0.04)
        
        baseline_fat_pct = np.clip(baseline_fat_pct, 0.05, 0.45)
        baseline_fat = baseline_weight * baseline_fat_pct
        baseline_lean = baseline_weight * (1 - baseline_fat_pct)
        
        # Generate time series
        time_points = np.linspace(0, study_duration_days, n_timepoints)
        
        for time_idx, time_days in enumerate(time_points):
            # Simulate weight loss trajectory with plateau
            weight_loss_rate = 0.1 * np.exp(-time_days / 60)  # Decreasing rate
            plateau_factor = 1 / (1 + np.exp((time_days - 90) / 10))  # Sigmoid plateau
            
            current_weight = baseline_weight - weight_loss_rate * time_days * plateau_factor
            current_weight += np.random.normal(0, 0.5)  # Measurement noise
            current_weight = max(current_weight, baseline_weight * 0.7)  # Minimum weight
            
            # Estimate body composition
            fat_loss_rate = 0.7  # 70% of weight loss from fat
            current_fat = baseline_fat - fat_loss_rate * (baseline_weight - current_weight)
            current_fat = max(current_fat, baseline_weight * 0.05)  # Minimum fat mass
            current_lean = current_weight - current_fat
            
            # Simulate energy balance
            bmr = 1500 if species == "human" else (50 if species == "mouse" else 200)
            kcal_out = bmr * (current_weight / baseline_weight) ** 0.75
            kcal_out += np.random.normal(0, bmr * 0.1)
            
            # Energy intake varies with diet and intervention
            if time_days < 30:  # Baseline period
                kcal_in = kcal_out + np.random.normal(0, 100)
            else:  # Intervention period
                deficit = 500 if species == "human" else (20 if species == "mouse" else 80)
                kcal_in = kcal_out - deficit + np.random.normal(0, 50)
            
            kcal_in = max(kcal_in, bmr * 0.5)  # Minimum intake
            
            # Simulate hormones
            leptin_baseline = 5.0 if species == "human" else (1.5 if species == "mouse" else 2.5)
            leptin = leptin_baseline * (current_fat / baseline_fat) ** 0.5
            leptin += np.random.normal(0, leptin * 0.2)
            leptin = max(leptin, 0.1)
            
            ghrelin_baseline = 800 if species == "human" else (1200 if species == "mouse" else 1000)
            # Ghrelin inversely related to leptin and energy balance
            energy_balance = kcal_in - kcal_out
            ghrelin = ghrelin_baseline * (1 - energy_balance / 1000) / (leptin / leptin_baseline)
            ghrelin += np.random.normal(0, ghrelin * 0.3)
            ghrelin = max(ghrelin, 100)
            
            record = {
                "subject_id": subject_id,
                "species": species,
                "study_id": study_id,
                "time_days": time_days,
                "weight_kg": current_weight,
                "fat_mass_kg": current_fat,
                "lean_mass_kg": current_lean,
                "kcal_in": kcal_in,
                "kcal_out": kcal_out,
                "diet_type": diet_type,
                "leptin_ng_ml": leptin,
                "ghrelin_pg_ml": ghrelin,
            }
            
            records.append(record)
    
    df = pd.DataFrame(records)
    logger.info(f"Generated {len(df)} synthetic records for {n_subjects} subjects")
    
    return df


def save_processed_data(df: pd.DataFrame, output_path: Union[str, Path]) -> None:
    """Save processed data to CSV.
    
    Args:
        df: DataFrame to save
        output_path: Output file path
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_path, index=False)
    logger.info(f"Saved {len(df)} records to {output_path}")


def load_config_data(config_path: Union[str, Path]) -> Dict:
    """Load data configuration from YAML file.
    
    Args:
        config_path: Path to YAML config file
        
    Returns:
        Configuration dictionary
    """
    import yaml
    
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    
    return config.get("data", {})