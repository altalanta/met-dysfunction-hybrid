"""Unit conversion and harmonization utilities."""

from typing import Dict, Union

import numpy as np
import pandas as pd


# Conversion factors to standard units
MASS_CONVERSIONS = {
    "kg": 1.0,
    "g": 0.001,
    "lb": 0.453592,
    "oz": 0.0283495,
}

ENERGY_CONVERSIONS = {
    "kcal": 1.0,
    "cal": 0.001,
    "kj": 0.239006,
    "j": 0.000239006,
}

CONCENTRATION_CONVERSIONS = {
    "ng_ml": 1.0,
    "ng_l": 0.001,
    "pg_ml": 0.001,
    "pg_l": 0.000001,
    "ug_ml": 1000.0,
    "mg_ml": 1000000.0,
}

TIME_CONVERSIONS = {
    "days": 1.0,
    "hours": 1.0 / 24.0,
    "weeks": 7.0,
    "months": 30.44,  # Average month
    "years": 365.25,
}


def convert_mass(value: Union[float, np.ndarray, pd.Series], 
                from_unit: str, to_unit: str = "kg") -> Union[float, np.ndarray, pd.Series]:
    """Convert mass values between units.
    
    Args:
        value: Mass value(s) to convert
        from_unit: Source unit (kg, g, lb, oz)
        to_unit: Target unit (default: kg)
        
    Returns:
        Converted value(s)
    """
    if from_unit not in MASS_CONVERSIONS:
        raise ValueError(f"Unknown mass unit: {from_unit}")
    if to_unit not in MASS_CONVERSIONS:
        raise ValueError(f"Unknown mass unit: {to_unit}")
    
    # Convert to kg first, then to target unit
    kg_value = value * MASS_CONVERSIONS[from_unit]
    return kg_value / MASS_CONVERSIONS[to_unit]


def convert_energy(value: Union[float, np.ndarray, pd.Series], 
                  from_unit: str, to_unit: str = "kcal") -> Union[float, np.ndarray, pd.Series]:
    """Convert energy values between units.
    
    Args:
        value: Energy value(s) to convert
        from_unit: Source unit (kcal, cal, kj, j)
        to_unit: Target unit (default: kcal)
        
    Returns:
        Converted value(s)
    """
    if from_unit not in ENERGY_CONVERSIONS:
        raise ValueError(f"Unknown energy unit: {from_unit}")
    if to_unit not in ENERGY_CONVERSIONS:
        raise ValueError(f"Unknown energy unit: {to_unit}")
    
    # Convert to kcal first, then to target unit
    kcal_value = value * ENERGY_CONVERSIONS[from_unit]
    return kcal_value / ENERGY_CONVERSIONS[to_unit]


def convert_concentration(value: Union[float, np.ndarray, pd.Series], 
                         from_unit: str, to_unit: str = "ng_ml") -> Union[float, np.ndarray, pd.Series]:
    """Convert concentration values between units.
    
    Args:
        value: Concentration value(s) to convert
        from_unit: Source unit (ng_ml, ng_l, pg_ml, etc.)
        to_unit: Target unit (default: ng_ml)
        
    Returns:
        Converted value(s)
    """
    if from_unit not in CONCENTRATION_CONVERSIONS:
        raise ValueError(f"Unknown concentration unit: {from_unit}")
    if to_unit not in CONCENTRATION_CONVERSIONS:
        raise ValueError(f"Unknown concentration unit: {to_unit}")
    
    # Convert to ng_ml first, then to target unit
    ng_ml_value = value * CONCENTRATION_CONVERSIONS[from_unit]
    return ng_ml_value / CONCENTRATION_CONVERSIONS[to_unit]


def convert_time(value: Union[float, np.ndarray, pd.Series], 
                from_unit: str, to_unit: str = "days") -> Union[float, np.ndarray, pd.Series]:
    """Convert time values between units.
    
    Args:
        value: Time value(s) to convert
        from_unit: Source unit (days, hours, weeks, months, years)
        to_unit: Target unit (default: days)
        
    Returns:
        Converted value(s)
    """
    if from_unit not in TIME_CONVERSIONS:
        raise ValueError(f"Unknown time unit: {from_unit}")
    if to_unit not in TIME_CONVERSIONS:
        raise ValueError(f"Unknown time unit: {to_unit}")
    
    # Convert to days first, then to target unit
    days_value = value * TIME_CONVERSIONS[from_unit]
    return days_value / TIME_CONVERSIONS[to_unit]


def harmonize_units(df: pd.DataFrame, unit_map: Dict[str, Dict[str, str]]) -> pd.DataFrame:
    """Harmonize units across a DataFrame based on a unit mapping.
    
    Args:
        df: Input DataFrame
        unit_map: Mapping of {column_name: {"from": "source_unit", "to": "target_unit"}}
        
    Returns:
        DataFrame with harmonized units
        
    Example:
        unit_map = {
            "weight_kg": {"from": "lb", "to": "kg"},
            "kcal_in": {"from": "kj", "to": "kcal"}
        }
    """
    df_harmonized = df.copy()
    
    for col, units in unit_map.items():
        if col not in df.columns:
            continue
            
        from_unit = units["from"]
        to_unit = units["to"]
        
        # Determine conversion function based on column naming pattern
        if any(mass_unit in col.lower() for mass_unit in ["kg", "weight", "mass"]):
            df_harmonized[col] = convert_mass(df[col], from_unit, to_unit)
        elif any(energy_unit in col.lower() for energy_unit in ["kcal", "cal", "energy"]):
            df_harmonized[col] = convert_energy(df[col], from_unit, to_unit)
        elif any(conc_unit in col.lower() for conc_unit in ["ng_ml", "pg_ml", "leptin", "ghrelin"]):
            df_harmonized[col] = convert_concentration(df[col], from_unit, to_unit)
        elif any(time_unit in col.lower() for time_unit in ["time", "day", "hour"]):
            df_harmonized[col] = convert_time(df[col], from_unit, to_unit)
        else:
            raise ValueError(f"Cannot determine unit type for column: {col}")
    
    return df_harmonized


def infer_species_scaling(df: pd.DataFrame) -> pd.DataFrame:
    """Apply allometric scaling for cross-species normalization.
    
    Scales energy and hormone values based on metabolic scaling laws:
    - Energy scales with weight^0.75
    - Hormone concentrations may need species-specific adjustments
    
    Args:
        df: Input DataFrame with species column
        
    Returns:
        DataFrame with scaled values
    """
    df_scaled = df.copy()
    
    # Species-specific scaling factors (relative to human)
    species_factors = {
        "human": 1.0,
        "mouse": 7.0,  # Mice have ~7x higher mass-specific metabolic rate
        "rat": 5.0,    # Rats have ~5x higher mass-specific metabolic rate
    }
    
    for species, factor in species_factors.items():
        mask = df["species"] == species
        if not mask.any():
            continue
            
        # Scale energy variables
        energy_cols = [col for col in df.columns if "kcal" in col.lower()]
        for col in energy_cols:
            if col in df.columns:
                df_scaled.loc[mask, col] = df.loc[mask, col] * factor
                
        # Scale hormone concentrations (species-specific baseline differences)
        if "leptin_ng_ml" in df.columns:
            leptin_factor = {"human": 1.0, "mouse": 0.3, "rat": 0.5}.get(species, 1.0)
            df_scaled.loc[mask, "leptin_ng_ml"] = df.loc[mask, "leptin_ng_ml"] * leptin_factor
            
        if "ghrelin_pg_ml" in df.columns:
            ghrelin_factor = {"human": 1.0, "mouse": 1.5, "rat": 1.2}.get(species, 1.0)
            df_scaled.loc[mask, "ghrelin_pg_ml"] = df.loc[mask, "ghrelin_pg_ml"] * ghrelin_factor
    
    return df_scaled