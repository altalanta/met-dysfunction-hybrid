"""Data schemas for metabolic dysfunction modeling."""

from typing import Literal, Optional

import pandas as pd
from pydantic import BaseModel, Field, validator


class MetabolicRecord(BaseModel):
    """Single metabolic measurement record."""

    subject_id: str = Field(..., description="Unique subject identifier")
    species: Literal["human", "mouse", "rat"] = Field(..., description="Subject species")
    study_id: str = Field(..., description="Study identifier")
    time_days: float = Field(..., ge=0, description="Time in days from baseline")
    weight_kg: float = Field(..., gt=0, description="Body weight in kg")
    fat_mass_kg: Optional[float] = Field(None, ge=0, description="Fat mass in kg")
    lean_mass_kg: Optional[float] = Field(None, ge=0, description="Lean mass in kg")
    kcal_in: Optional[float] = Field(None, ge=0, description="Energy intake in kcal/day")
    kcal_out: Optional[float] = Field(None, ge=0, description="Energy expenditure in kcal/day")
    diet_type: Optional[Literal["HC", "HF"]] = Field(None, description="Diet type: high-carb or high-fat")
    leptin_ng_ml: Optional[float] = Field(None, ge=0, description="Leptin concentration ng/mL")
    ghrelin_pg_ml: Optional[float] = Field(None, ge=0, description="Ghrelin concentration pg/mL")

    @validator("fat_mass_kg", "lean_mass_kg")
    def validate_body_composition(cls, v: Optional[float], values: dict) -> Optional[float]:
        """Validate that body composition is reasonable relative to total weight."""
        if v is not None and "weight_kg" in values:
            weight = values["weight_kg"]
            if v > weight:
                raise ValueError("Component mass cannot exceed total weight")
        return v

    class Config:
        """Pydantic config."""

        extra = "forbid"
        validate_assignment = True


class ODEState(BaseModel):
    """ODE system state variables."""

    fat_mass: float = Field(..., ge=0, description="Fat mass (kg)")
    lean_mass: float = Field(..., ge=0, description="Lean mass (kg)")
    leptin: float = Field(..., ge=0, description="Leptin concentration")
    ghrelin: float = Field(..., ge=0, description="Ghrelin concentration")
    satiety: float = Field(..., ge=0, le=1, description="Satiety signal (0-1)")

    @property
    def total_weight(self) -> float:
        """Total body weight."""
        return self.fat_mass + self.lean_mass


class ODEParameters(BaseModel):
    """ODE system parameters."""

    # Energy balance parameters
    alpha_fat: float = Field(9000.0, description="Energy density of fat (kcal/kg)")
    alpha_lean: float = Field(1800.0, description="Energy density of lean mass (kcal/kg)")
    beta_fat: float = Field(3.0, description="Fat metabolic rate coefficient")
    beta_lean: float = Field(22.0, description="Lean metabolic rate coefficient")

    # Hormone dynamics
    leptin_baseline: float = Field(2.0, description="Baseline leptin (ng/mL)")
    leptin_fat_coeff: float = Field(0.5, description="Leptin-fat mass coefficient")
    ghrelin_baseline: float = Field(800.0, description="Baseline ghrelin (pg/mL)")
    ghrelin_decay: float = Field(0.1, description="Ghrelin decay rate")
    ghrelin_meal_amp: float = Field(200.0, description="Ghrelin meal amplitude")

    # Satiety parameters
    satiety_leptin_coeff: float = Field(0.3, description="Leptin effect on satiety")
    satiety_ghrelin_coeff: float = Field(0.2, description="Ghrelin effect on satiety")
    satiety_hc_coeff: float = Field(0.1, description="High-carb diet satiety modifier")
    satiety_hf_coeff: float = Field(0.05, description="High-fat diet satiety modifier")

    class Config:
        """Pydantic config."""

        extra = "forbid"


def validate_dataframe_schema(df: pd.DataFrame) -> pd.DataFrame:
    """Validate DataFrame against MetabolicRecord schema."""
    required_cols = {"subject_id", "species", "study_id", "time_days", "weight_kg"}
    
    if not required_cols.issubset(df.columns):
        missing = required_cols - set(df.columns)
        raise ValueError(f"Missing required columns: {missing}")
    
    # Validate each row
    validated_records = []
    for idx, row in df.iterrows():
        try:
            record = MetabolicRecord(**row.to_dict())
            validated_records.append(record.dict())
        except Exception as e:
            raise ValueError(f"Row {idx} validation failed: {e}")
    
    return pd.DataFrame(validated_records)