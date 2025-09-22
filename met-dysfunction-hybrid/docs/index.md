# Met-Dysfunction-Hybrid: Concept & Implementation

## Overview

Met-dysfunction-hybrid implements a hybrid mechanistic+machine learning approach to model metabolic dysfunction in obesity and weight loss scenarios. The system combines:

1. **Mechanistic ODE System**: Biologically-grounded differential equations for energy balance and hormone dynamics
2. **Machine Learning Residuals**: XGBoost model to capture complex patterns not represented in the mechanistic model

## Scientific Motivation

### Why Hybrid Modeling?

Traditional approaches to metabolic modeling fall into two categories:

**Pure Mechanistic Models:**
- ✅ Biologically interpretable
- ✅ Generalizable across conditions  
- ❌ Often oversimplified
- ❌ Miss complex individual variation

**Pure ML Models:**
- ✅ Capture complex patterns
- ✅ High predictive accuracy
- ❌ Black box, hard to interpret
- ❌ Poor extrapolation beyond training data

**Hybrid Approach:**
- ✅ Combines biological knowledge with data-driven flexibility
- ✅ Mechanistic component provides structure and interpretability
- ✅ ML component captures residual complexity
- ✅ Better generalization than pure ML approaches

### Key Metabolic Phenomena Modeled

#### 1. Weight Loss Plateaus

Weight loss typically follows a non-linear trajectory:
- **Phase 1**: Rapid initial loss (weeks 1-4)
- **Phase 2**: Slower linear loss (weeks 4-12) 
- **Phase 3**: Plateau or very slow loss (weeks 12+)

**Mechanistic Basis:**
- Metabolic rate decreases with weight loss
- Adaptive thermogenesis reduces energy expenditure
- Hormone changes affect appetite regulation

#### 2. Hormone Dynamics

**Leptin (satiety hormone):**
- Proportional to fat mass
- Decreases during weight loss → increased hunger
- ~2-day lag in response to fat mass changes

**Ghrelin (hunger hormone):**
- Increases before meals, decreases after eating
- Meal-timed oscillations with ~4-6 hour cycles
- Baseline levels affected by energy balance

#### 3. Diet-Specific Satiety

**High-Carb (HC) Diets:**
- Rapid satiety response after meals
- Shorter duration of satiety (2-3 hours)
- More pronounced hunger/satiety oscillations

**High-Fat (HF) Diets:**
- Slower satiety response onset
- Longer duration of satiety (4-6 hours)  
- More stable appetite throughout day

## Model Architecture

### State Variables

The ODE system tracks 5 state variables over time:

1. **Fat Mass (kg)**: Adipose tissue mass
2. **Lean Mass (kg)**: Muscle, organs, bones
3. **Leptin (ng/mL)**: Circulating leptin concentration
4. **Ghrelin (pg/mL)**: Circulating ghrelin concentration  
5. **Satiety (0-1)**: Integrated satiety signal

### Differential Equations

#### Energy Balance
```
dF/dt = (energy_balance × fat_efficiency) / energy_density_fat
dL/dt = (energy_balance × lean_efficiency) / energy_density_lean
```

Where:
- `energy_balance = energy_intake - energy_expenditure`
- `energy_expenditure = β_fat × F + β_lean × L` (metabolic rate)
- Fat efficiency: 70% of excess energy → fat storage
- Lean efficiency: 20% of excess energy → lean mass growth

#### Hormone Dynamics
```
dLeptin/dt = (target_leptin - leptin) / τ_leptin
target_leptin = baseline + coefficient × fat_mass

dGhrelin/dt = -decay × (ghrelin - baseline_adjusted) + meal_pulses
baseline_adjusted = baseline × (1 - energy_balance/2000)
```

#### Satiety Integration
```
dSatiety/dt = (target_satiety - satiety) / τ_satiety
target_satiety = 0.5 + leptin_effect - ghrelin_effect + diet_effect
```

### XGBoost Residual Model

#### Feature Engineering

**Temporal Features:**
- Time since baseline (days, weeks, months)
- Period indicators (baseline, early intervention, late intervention)
- Cyclical time features (daily, weekly patterns)

**Lag Features:**
- Residuals from previous 1, 2, 3, 7 days
- Rolling statistics (3-day, 7-day windows)

**Cohort Features:**
- Study identifier
- Species (human, mouse, rat)
- Diet type (HC vs HF)
- Baseline characteristics

**Derived Features:**
- Energy balance trajectories
- Weight change rates
- Hormone trend patterns

#### Model Configuration

**Key Hyperparameters:**
- `max_depth: 3` - Shallow trees prevent overfitting
- `learning_rate: 0.1` - Conservative learning rate
- `reg_alpha: 0.1, reg_lambda: 1.0` - L1/L2 regularization
- `subsample: 0.8` - Row sampling for robustness

**Training Strategy:**
1. Fit ODE parameters first (least squares optimization)
2. Generate ODE predictions on training data
3. Compute residuals: `residual = actual - ode_prediction`
4. Train XGBoost to predict residuals
5. Final prediction: `hybrid = ode_prediction + xgb_residual`

## Implementation Details

### Cross-Species Scaling

Different species have vastly different metabolic rates and scales:

**Allometric Scaling:**
- Energy scales with `weight^0.75` (metabolic scaling law)
- Species-specific baseline adjustments for hormones
- Mouse: ~7x higher mass-specific metabolic rate vs humans
- Rat: ~5x higher mass-specific metabolic rate vs humans

### Unit Harmonization

**Standard Units:**
- Mass: kg
- Energy: kcal/day  
- Time: days
- Leptin: ng/mL
- Ghrelin: pg/mL

**Conversion Support:**
- Automatic unit detection and conversion
- Cross-species baseline normalization
- Time scale alignment across studies

### Data Quality & Validation

**Cleaning Pipeline:**
1. Outlier detection (IQR method, by subject)
2. Missing value imputation (temporal interpolation)
3. Physiological constraint validation
4. Temporal consistency checks

**Quality Metrics:**
- Physiological plausibility bounds
- Energy balance reasonableness
- Hormone level validation
- Trajectory smoothness

## Evaluation Framework

### Cross-Validation Strategy

**Group-Based CV:**
- Split by `study_id` to avoid data leakage
- Ensures model generalizes across study cohorts
- 5-fold CV standard for robust estimates

**Metrics:**
- **RMSE**: Root mean squared error (primary metric)
- **MAE**: Mean absolute error (robustness to outliers)
- **R²**: Coefficient of determination (explained variance)
- **Bias**: Systematic under/over-prediction
- **Calibration**: Agreement between predicted and observed

### Time Series Metrics

**Trajectory-Specific:**
- **Trend correlation**: Correlation of first differences
- **Endpoint accuracy**: Final value prediction error
- **AUC error**: Area under curve differences
- **Plateau detection**: Ability to identify weight plateaus

### Model Comparison

**Baselines:**
- Linear regression (time + diet features)
- Random forest (non-linear baseline)
- ODE-only (mechanistic without ML)
- XGBoost-only (pure ML without ODE)

**Target Performance:**
- 15% RMSE improvement vs linear regression
- Weight prediction: RMSE < 2 kg (humans)
- Hormone prediction: R² > 0.7
- Plateau detection: >85% accuracy

## Assumptions & Limitations

### Key Assumptions

1. **Energy balance drives mass changes**: First law of thermodynamics applies
2. **Leptin-fat mass relationship**: Linear proportionality with lag
3. **Ghrelin meal responses**: Predictable oscillatory pattern
4. **Diet-specific satiety**: HC vs HF have consistent differences
5. **Parameter stability**: Individual parameters constant over study period

### Known Limitations

1. **Simplified physiology**: Many metabolic processes not explicitly modeled
   - Insulin dynamics
   - Thyroid hormones
   - Cortisol effects
   - Exercise adaptations

2. **Individual variation**: Fixed population-level parameters
   - Genetic differences
   - Medical conditions
   - Medication effects
   - Behavioral factors

3. **Data requirements**: Needs longitudinal hormone measurements
   - Leptin/ghrelin not always available
   - Measurement frequency affects accuracy
   - Laboratory standardization issues

4. **Extrapolation limits**: Training domain boundaries
   - Extreme weight loss scenarios
   - Very long time periods (>1 year)
   - Unusual diet compositions

### Validation Needs

**Clinical Validation:**
- Performance on real clinical trial data
- Cross-population generalization
- Long-term prediction accuracy
- Safety in clinical decision support

**Mechanistic Validation:**
- Parameter values vs literature
- Hormone response patterns
- Energy balance calculations
- Cross-species scaling accuracy

## Future Directions

### Model Extensions

1. **Additional Hormones**: Insulin, cortisol, thyroid hormones
2. **Exercise Effects**: Physical activity impact on metabolism
3. **Circadian Rhythms**: Daily hormone and metabolic cycles
4. **Genetic Factors**: Personalization based on genetic markers

### Technical Improvements

1. **Uncertainty Quantification**: Confidence intervals on predictions
2. **Online Learning**: Model updates with new data
3. **Causal Inference**: Intervention effect estimation
4. **Multi-Task Learning**: Joint modeling of related outcomes

### Applications

1. **Clinical Decision Support**: Personalized weight loss planning
2. **Drug Development**: Metabolic intervention simulation
3. **Public Health**: Population-level intervention modeling
4. **Precision Nutrition**: Individualized diet recommendations