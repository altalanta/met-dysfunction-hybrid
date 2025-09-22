"""Test unit conversion and harmonization utilities."""

import numpy as np
import pandas as pd
import pytest

from met_hybrid.io.units import (
    convert_mass,
    convert_energy,
    convert_concentration,
    convert_time,
    harmonize_units,
    infer_species_scaling,
)


class TestUnitConversions:
    """Test unit conversion functions."""
    
    def test_mass_conversion(self):
        """Test mass unit conversions."""
        # kg to g
        assert convert_mass(1.0, "kg", "g") == 1000.0
        
        # lb to kg
        result = convert_mass(2.2, "lb", "kg")
        assert abs(result - 1.0) < 0.01
        
        # Array conversion
        values = np.array([1.0, 2.0, 3.0])
        result = convert_mass(values, "kg", "g")
        expected = np.array([1000.0, 2000.0, 3000.0])
        np.testing.assert_array_equal(result, expected)
    
    def test_energy_conversion(self):
        """Test energy unit conversions."""
        # kcal to cal
        assert convert_energy(1.0, "kcal", "cal") == 1000.0
        
        # kj to kcal
        result = convert_energy(4.184, "kj", "kcal")
        assert abs(result - 1.0) < 0.01
    
    def test_concentration_conversion(self):
        """Test concentration unit conversions."""
        # ng_ml to pg_ml
        assert convert_concentration(1.0, "ng_ml", "pg_ml") == 1000.0
        
        # pg_ml to ng_ml
        assert convert_concentration(1000.0, "pg_ml", "ng_ml") == 1.0
    
    def test_time_conversion(self):
        """Test time unit conversions."""
        # weeks to days
        assert convert_time(1.0, "weeks", "days") == 7.0
        
        # hours to days
        assert convert_time(24.0, "hours", "days") == 1.0
    
    def test_invalid_units(self):
        """Test handling of invalid units."""
        with pytest.raises(ValueError):
            convert_mass(1.0, "invalid", "kg")
        
        with pytest.raises(ValueError):
            convert_energy(1.0, "kcal", "invalid")


class TestUnitHarmonization:
    """Test unit harmonization functions."""
    
    def test_harmonize_units(self):
        """Test unit harmonization across DataFrame."""
        df = pd.DataFrame({
            "weight_kg": [150.0, 160.0],  # Actually in pounds
            "kcal_in": [2000.0, 2200.0],  # Already in kcal
        })
        
        unit_map = {
            "weight_kg": {"from": "lb", "to": "kg"}
        }
        
        result = harmonize_units(df, unit_map)
        
        # Check conversion happened
        assert result["weight_kg"].iloc[0] < 100  # Should be ~68 kg
        assert result["kcal_in"].iloc[0] == 2000.0  # Unchanged
    
    def test_species_scaling(self):
        """Test cross-species metabolic scaling."""
        df = pd.DataFrame({
            "species": ["human", "mouse", "rat"],
            "kcal_in": [2000.0, 10.0, 50.0],
            "leptin_ng_ml": [5.0, 2.0, 3.0],
        })
        
        result = infer_species_scaling(df)
        
        # Mouse should have higher scaled energy
        mouse_energy = result[result["species"] == "mouse"]["kcal_in"].iloc[0]
        human_energy = result[result["species"] == "human"]["kcal_in"].iloc[0]
        assert mouse_energy > human_energy
        
        # Check leptin scaling
        mouse_leptin = result[result["species"] == "mouse"]["leptin_ng_ml"].iloc[0]
        human_leptin = result[result["species"] == "human"]["leptin_ng_ml"].iloc[0]
        assert mouse_leptin < human_leptin  # Mice have lower leptin baseline


class TestUnitValidation:
    """Test unit validation and error handling."""
    
    def test_pandas_series_conversion(self):
        """Test conversion with pandas Series."""
        series = pd.Series([1.0, 2.0, 3.0])
        result = convert_mass(series, "kg", "g")
        
        expected = pd.Series([1000.0, 2000.0, 3000.0])
        pd.testing.assert_series_equal(result, expected)
    
    def test_harmonization_missing_column(self):
        """Test harmonization with missing column."""
        df = pd.DataFrame({"weight_kg": [70.0, 80.0]})
        
        unit_map = {
            "missing_column": {"from": "lb", "to": "kg"}
        }
        
        # Should not raise error, just skip missing column
        result = harmonize_units(df, unit_map)
        pd.testing.assert_frame_equal(result, df)
    
    def test_zero_division_protection(self):
        """Test protection against zero division in conversions."""
        # This should not cause division by zero
        result = convert_mass(0.0, "kg", "g")
        assert result == 0.0