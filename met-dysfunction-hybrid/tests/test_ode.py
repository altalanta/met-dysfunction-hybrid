"""Test ODE system implementation."""

import numpy as np
import pytest

from met_hybrid.io.schema import ODEParameters, ODEState
from met_hybrid.model.ode_system import MetabolicODESystem


class TestODESystem:
    """Test mechanistic ODE system."""
    
    @pytest.fixture
    def ode_system(self):
        """Create ODE system for testing."""
        return MetabolicODESystem()
    
    @pytest.fixture
    def initial_state(self):
        """Create initial state for testing."""
        return ODEState(
            fat_mass=20.0,
            lean_mass=60.0,
            leptin=5.0,
            ghrelin=800.0,
            satiety=0.5,
        )
    
    def test_ode_system_initialization(self, ode_system):
        """Test ODE system initialization."""
        assert ode_system.params is not None
        assert len(ode_system.state_names) == 5
        assert "fat_mass" in ode_system.state_names
        assert "leptin" in ode_system.state_names
    
    def test_derivatives_calculation(self, ode_system, initial_state):
        """Test derivative calculation."""
        y = np.array([
            initial_state.fat_mass,
            initial_state.lean_mass,
            initial_state.leptin,
            initial_state.ghrelin,
            initial_state.satiety,
        ])
        
        derivatives = ode_system.derivatives(
            t=0.0,
            y=y,
            energy_intake=2000.0,
            diet_type="HC",
        )
        
        assert len(derivatives) == 5
        assert all(np.isfinite(derivatives))
    
    def test_energy_balance_dynamics(self, ode_system):
        """Test energy balance affects mass changes."""
        y = np.array([20.0, 60.0, 5.0, 800.0, 0.5])
        
        # High energy intake should increase fat mass
        derivs_high = ode_system.derivatives(0.0, y, energy_intake=3000.0)
        
        # Low energy intake should decrease fat mass
        derivs_low = ode_system.derivatives(0.0, y, energy_intake=1000.0)
        
        # Fat mass derivative should be higher with high intake
        assert derivs_high[0] > derivs_low[0]
    
    def test_hormone_dynamics(self, ode_system):
        """Test hormone dynamics."""
        # Higher fat mass should lead to higher leptin
        y_high_fat = np.array([30.0, 60.0, 5.0, 800.0, 0.5])
        y_low_fat = np.array([10.0, 60.0, 5.0, 800.0, 0.5])
        
        derivs_high = ode_system.derivatives(0.0, y_high_fat, 2000.0)
        derivs_low = ode_system.derivatives(0.0, y_low_fat, 2000.0)
        
        # Leptin target should be higher for higher fat mass
        # This affects the leptin derivative
        assert derivs_high[2] > derivs_low[2]
    
    def test_diet_type_effects(self, ode_system):
        """Test diet type affects satiety."""
        y = np.array([20.0, 60.0, 5.0, 800.0, 0.5])
        
        derivs_hc = ode_system.derivatives(0.0, y, 2000.0, diet_type="HC")
        derivs_hf = ode_system.derivatives(0.0, y, 2000.0, diet_type="HF")
        
        # Different diet types should affect satiety differently
        assert derivs_hc[4] != derivs_hf[4]
    
    def test_simulation(self, ode_system, initial_state):
        """Test ODE simulation."""
        energy_schedule = [(0.0, 2500.0), (30.0, 2000.0), (60.0, 1800.0)]
        diet_schedule = [(0.0, "HC"), (30.0, "HF")]
        
        results = ode_system.simulate(
            initial_state=initial_state,
            energy_intake_schedule=energy_schedule,
            diet_schedule=diet_schedule,
            t_span=(0.0, 90.0),
            t_eval=np.linspace(0, 90, 10),
        )
        
        assert "time" in results
        assert "fat_mass" in results
        assert "total_weight" in results
        assert len(results["time"]) == 10
        
        # Check that all values are finite
        for key, values in results.items():
            if key != "time":
                assert all(np.isfinite(values))
    
    def test_steady_state(self, ode_system):
        """Test steady state calculation."""
        steady_state = ode_system.steady_state_weight(
            energy_intake=2000.0,
            diet_type="HC",
        )
        
        assert isinstance(steady_state, ODEState)
        assert steady_state.fat_mass > 0
        assert steady_state.lean_mass > 0
        assert steady_state.leptin > 0
        assert steady_state.ghrelin > 0
        assert 0 <= steady_state.satiety <= 1
    
    def test_parameter_bounds(self, ode_system):
        """Test parameter bounds are reasonable."""
        bounds = ode_system.get_parameter_bounds()
        
        assert "alpha_fat" in bounds
        assert "beta_lean" in bounds
        assert "leptin_baseline" in bounds
        
        # Check bounds are tuples with min < max
        for param, (min_val, max_val) in bounds.items():
            assert min_val < max_val
            assert min_val > 0  # All parameters should be positive
    
    def test_parameter_sensitivity(self, ode_system, initial_state):
        """Test parameter sensitivity analysis."""
        energy_schedule = [(0.0, 2000.0), (90.0, 2000.0)]
        diet_schedule = [(0.0, "HC")]
        
        sensitivity = ode_system.parameter_sensitivity(
            parameter_name="leptin_fat_coeff",
            parameter_range=(0.1, 2.0),
            n_points=5,
            initial_state=initial_state,
            energy_intake_schedule=energy_schedule,
            diet_schedule=diet_schedule,
            t_span=(0.0, 90.0),
        )
        
        assert "parameter_values" in sensitivity
        assert len(sensitivity["parameter_values"]) == 5
        assert "final_leptin" in sensitivity


class TestODEParameters:
    """Test ODE parameters validation."""
    
    def test_default_parameters(self):
        """Test default parameter values."""
        params = ODEParameters()
        
        assert params.alpha_fat > 0
        assert params.beta_lean > 0
        assert params.leptin_baseline > 0
        assert params.ghrelin_baseline > 0
    
    def test_parameter_validation(self):
        """Test parameter validation."""
        # Valid parameters should work
        params = ODEParameters(
            alpha_fat=9000.0,
            leptin_baseline=2.0,
        )
        assert params.alpha_fat == 9000.0
        
        # Test pydantic validation would catch invalid types
        with pytest.raises(Exception):
            ODEParameters(alpha_fat="invalid")


class TestODEState:
    """Test ODE state representation."""
    
    def test_state_creation(self):
        """Test state creation and validation."""
        state = ODEState(
            fat_mass=20.0,
            lean_mass=60.0,
            leptin=5.0,
            ghrelin=800.0,
            satiety=0.5,
        )
        
        assert state.total_weight == 80.0
        assert 0 <= state.satiety <= 1
    
    def test_state_validation(self):
        """Test state validation constraints."""
        # Negative values should be invalid
        with pytest.raises(Exception):
            ODEState(
                fat_mass=-10.0,
                lean_mass=60.0,
                leptin=5.0,
                ghrelin=800.0,
                satiety=0.5,
            )
        
        # Satiety out of bounds should be invalid
        with pytest.raises(Exception):
            ODEState(
                fat_mass=20.0,
                lean_mass=60.0,
                leptin=5.0,
                ghrelin=800.0,
                satiety=1.5,
            )