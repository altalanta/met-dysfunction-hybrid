"""Mechanistic ODE system for metabolic dysfunction modeling."""

from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.integrate import solve_ivp

from ..io.schema import ODEParameters, ODEState


class MetabolicODESystem:
    """Mechanistic ODE system for metabolic dynamics.
    
    State variables:
    - Fat mass (kg)
    - Lean mass (kg) 
    - Leptin concentration (ng/mL)
    - Ghrelin concentration (pg/mL)
    - Satiety signal (0-1)
    """
    
    def __init__(self, parameters: Optional[ODEParameters] = None):
        """Initialize ODE system with parameters.
        
        Args:
            parameters: ODE parameters, uses defaults if None
        """
        self.params = parameters if parameters is not None else ODEParameters()
        self.state_names = ["fat_mass", "lean_mass", "leptin", "ghrelin", "satiety"]
    
    def derivatives(
        self,
        t: float,
        y: np.ndarray,
        energy_intake: float,
        diet_type: str = "HC",
    ) -> np.ndarray:
        """Compute derivatives for the ODE system.
        
        Args:
            t: Time (days)
            y: State vector [fat_mass, lean_mass, leptin, ghrelin, satiety]
            energy_intake: Energy intake (kcal/day)
            diet_type: Diet type ("HC" or "HF")
            
        Returns:
            Derivative vector dy/dt
        """
        fat_mass, lean_mass, leptin, ghrelin, satiety = y
        
        # Energy expenditure (basal metabolic rate)
        bmr = (
            self.params.beta_fat * fat_mass +
            self.params.beta_lean * lean_mass
        )
        
        # Energy balance
        energy_balance = energy_intake - bmr
        
        # Fat mass dynamics
        # Positive energy balance -> fat gain, negative -> fat loss
        fat_efficiency = 0.7  # 70% of excess energy stored as fat
        fat_mobilization = 0.8  # 80% of deficit from fat
        
        if energy_balance > 0:
            dfat_dt = (energy_balance * fat_efficiency) / self.params.alpha_fat
        else:
            dfat_dt = (energy_balance * fat_mobilization) / self.params.alpha_fat
        
        # Lean mass dynamics
        # Lean mass changes more slowly and depends on protein intake and exercise
        lean_efficiency = 0.2  # 20% of excess energy as lean mass
        lean_loss_rate = 0.3  # 30% of deficit from lean mass
        
        if energy_balance > 0:
            dlean_dt = (energy_balance * lean_efficiency) / self.params.alpha_lean
        else:
            dlean_dt = (energy_balance * lean_loss_rate) / self.params.alpha_lean
        
        # Leptin dynamics
        # Leptin proportional to fat mass with lag
        target_leptin = self.params.leptin_baseline + self.params.leptin_fat_coeff * fat_mass
        leptin_tau = 2.0  # Time constant for leptin response (days)
        dleptin_dt = (target_leptin - leptin) / leptin_tau
        
        # Ghrelin dynamics
        # Ghrelin has meal-related pulses and energy-dependent baseline
        ghrelin_baseline_adj = self.params.ghrelin_baseline * (1 - energy_balance / 2000)
        ghrelin_baseline_adj = max(ghrelin_baseline_adj, self.params.ghrelin_baseline * 0.5)
        
        # Meal pulse simulation (simplified as sinusoidal)
        meal_pulse = self.params.ghrelin_meal_amp * np.sin(2 * np.pi * t / 1.0)  # Daily cycle
        
        # Ghrelin decay back to baseline
        dghrelin_dt = (
            -self.params.ghrelin_decay * (ghrelin - ghrelin_baseline_adj) + 
            meal_pulse
        )
        
        # Satiety dynamics
        # Satiety influenced by leptin (positive), ghrelin (negative), and diet type
        leptin_effect = self.params.satiety_leptin_coeff * (leptin / self.params.leptin_baseline)
        ghrelin_effect = -self.params.satiety_ghrelin_coeff * (ghrelin / self.params.ghrelin_baseline)
        
        # Diet-specific satiety modifiers
        if diet_type == "HC":
            diet_effect = self.params.satiety_hc_coeff
        elif diet_type == "HF":
            diet_effect = self.params.satiety_hf_coeff
        else:
            diet_effect = 0.0
        
        # Target satiety
        target_satiety = 0.5 + leptin_effect + ghrelin_effect + diet_effect
        target_satiety = np.clip(target_satiety, 0.0, 1.0)
        
        # Satiety responds quickly to hormone changes
        satiety_tau = 0.1  # Fast response (hours -> days)
        dsatiety_dt = (target_satiety - satiety) / satiety_tau
        
        return np.array([dfat_dt, dlean_dt, dleptin_dt, dghrelin_dt, dsatiety_dt])
    
    def simulate(
        self,
        initial_state: ODEState,
        energy_intake_schedule: List[Tuple[float, float]],
        diet_schedule: List[Tuple[float, str]],
        t_span: Tuple[float, float],
        t_eval: Optional[np.ndarray] = None,
        rtol: float = 1e-6,
        atol: float = 1e-9,
    ) -> Dict[str, np.ndarray]:
        """Simulate the ODE system.
        
        Args:
            initial_state: Initial state
            energy_intake_schedule: List of (time, energy_intake) tuples
            diet_schedule: List of (time, diet_type) tuples
            t_span: Integration time span (start, end)
            t_eval: Evaluation time points
            rtol: Relative tolerance
            atol: Absolute tolerance
            
        Returns:
            Dictionary with time points and state trajectories
        """
        if t_eval is None:
            t_eval = np.linspace(t_span[0], t_span[1], 100)
        
        # Create interpolation functions for time-varying inputs
        energy_times, energy_values = zip(*energy_intake_schedule)
        diet_times, diet_values = zip(*diet_schedule)
        
        def get_energy_intake(t: float) -> float:
            return np.interp(t, energy_times, energy_values)
        
        def get_diet_type(t: float) -> str:
            idx = np.searchsorted(diet_times, t, side="right") - 1
            idx = np.clip(idx, 0, len(diet_values) - 1)
            return diet_values[idx]
        
        # Define ODE function
        def ode_func(t: float, y: np.ndarray) -> np.ndarray:
            energy_intake = get_energy_intake(t)
            diet_type = get_diet_type(t)
            return self.derivatives(t, y, energy_intake, diet_type)
        
        # Initial condition
        y0 = np.array([
            initial_state.fat_mass,
            initial_state.lean_mass,
            initial_state.leptin,
            initial_state.ghrelin,
            initial_state.satiety,
        ])
        
        # Solve ODE
        sol = solve_ivp(
            ode_func,
            t_span,
            y0,
            t_eval=t_eval,
            rtol=rtol,
            atol=atol,
            method="RK45",
        )
        
        if not sol.success:
            raise RuntimeError(f"ODE integration failed: {sol.message}")
        
        # Package results
        results = {"time": sol.t}
        for i, name in enumerate(self.state_names):
            results[name] = sol.y[i]
        
        # Add derived quantities
        results["total_weight"] = results["fat_mass"] + results["lean_mass"]
        results["fat_percentage"] = results["fat_mass"] / results["total_weight"] * 100
        
        # Energy expenditure trajectory
        results["energy_expenditure"] = (
            self.params.beta_fat * results["fat_mass"] +
            self.params.beta_lean * results["lean_mass"]
        )
        
        # Energy intake trajectory
        results["energy_intake"] = np.array([get_energy_intake(t) for t in sol.t])
        
        # Energy balance
        results["energy_balance"] = results["energy_intake"] - results["energy_expenditure"]
        
        return results
    
    def steady_state_weight(
        self,
        energy_intake: float,
        diet_type: str = "HC",
        initial_guess: Optional[ODEState] = None,
    ) -> ODEState:
        """Find steady-state weight for given energy intake.
        
        Args:
            energy_intake: Constant energy intake (kcal/day)
            diet_type: Diet type
            initial_guess: Initial guess for steady state
            
        Returns:
            Steady-state ODE state
        """
        from scipy.optimize import fsolve
        
        if initial_guess is None:
            # Reasonable initial guess
            initial_guess = ODEState(
                fat_mass=20.0,
                lean_mass=60.0,
                leptin=5.0,
                ghrelin=800.0,
                satiety=0.5,
            )
        
        def steady_state_equations(y: np.ndarray) -> np.ndarray:
            """Equations for steady state (derivatives = 0)."""
            return self.derivatives(0.0, y, energy_intake, diet_type)
        
        # Initial guess as array
        y_guess = np.array([
            initial_guess.fat_mass,
            initial_guess.lean_mass,
            initial_guess.leptin,
            initial_guess.ghrelin,
            initial_guess.satiety,
        ])
        
        # Solve for steady state
        y_steady = fsolve(steady_state_equations, y_guess)
        
        # Ensure positive values
        y_steady = np.maximum(y_steady, [1.0, 10.0, 0.1, 100.0, 0.0])
        
        return ODEState(
            fat_mass=y_steady[0],
            lean_mass=y_steady[1],
            leptin=y_steady[2],
            ghrelin=y_steady[3],
            satiety=y_steady[4],
        )
    
    def parameter_sensitivity(
        self,
        parameter_name: str,
        parameter_range: Tuple[float, float],
        n_points: int = 10,
        **simulation_kwargs,
    ) -> Dict[str, np.ndarray]:
        """Analyze sensitivity to parameter changes.
        
        Args:
            parameter_name: Name of parameter to vary
            parameter_range: (min, max) range for parameter
            n_points: Number of points to sample
            **simulation_kwargs: Arguments for simulate method
            
        Returns:
            Dictionary with parameter values and corresponding results
        """
        if not hasattr(self.params, parameter_name):
            raise ValueError(f"Parameter {parameter_name} not found")
        
        original_value = getattr(self.params, parameter_name)
        param_values = np.linspace(parameter_range[0], parameter_range[1], n_points)
        
        results = {"parameter_values": param_values}
        
        for i, param_val in enumerate(param_values):
            # Set parameter value
            setattr(self.params, parameter_name, param_val)
            
            # Run simulation
            sim_results = self.simulate(**simulation_kwargs)
            
            # Store final values
            if i == 0:
                for key in sim_results:
                    if key != "time":
                        results[f"final_{key}"] = np.zeros(n_points)
            
            for key in sim_results:
                if key != "time":
                    results[f"final_{key}"][i] = sim_results[key][-1]
        
        # Restore original parameter value
        setattr(self.params, parameter_name, original_value)
        
        return results
    
    def get_parameter_bounds(self) -> Dict[str, Tuple[float, float]]:
        """Get reasonable bounds for parameter optimization.
        
        Returns:
            Dictionary mapping parameter names to (min, max) bounds
        """
        return {
            "alpha_fat": (5000.0, 12000.0),  # Energy density of fat
            "alpha_lean": (1000.0, 3000.0),  # Energy density of lean mass
            "beta_fat": (1.0, 10.0),  # Fat metabolic coefficient
            "beta_lean": (10.0, 40.0),  # Lean metabolic coefficient
            "leptin_baseline": (0.5, 10.0),  # Baseline leptin
            "leptin_fat_coeff": (0.1, 2.0),  # Leptin-fat coefficient
            "ghrelin_baseline": (200.0, 2000.0),  # Baseline ghrelin
            "ghrelin_decay": (0.01, 1.0),  # Ghrelin decay rate
            "ghrelin_meal_amp": (50.0, 500.0),  # Ghrelin meal amplitude
            "satiety_leptin_coeff": (0.05, 1.0),  # Leptin satiety coefficient
            "satiety_ghrelin_coeff": (0.05, 1.0),  # Ghrelin satiety coefficient
            "satiety_hc_coeff": (0.01, 0.5),  # High-carb satiety modifier
            "satiety_hf_coeff": (0.01, 0.5),  # High-fat satiety modifier
        }