# API Reference

## Core Modules

### met_hybrid.io

#### Schema (`met_hybrid.io.schema`)

**Classes:**

- `MetabolicRecord`: Pydantic model for individual metabolic measurements
- `ODEState`: State variables for the ODE system  
- `ODEParameters`: Parameters for the mechanistic model

**Functions:**

- `validate_dataframe_schema(df: pd.DataFrame) -> pd.DataFrame`: Validate DataFrame against schema

#### Loaders (`met_hybrid.io.loaders`)

**Functions:**

- `load_csv(file_path, unit_map=None, validate=True) -> pd.DataFrame`: Load and preprocess CSV data
- `generate_synthetic_data(n_subjects=100, n_timepoints=50, ...) -> pd.DataFrame`: Generate synthetic metabolic data
- `save_processed_data(df: pd.DataFrame, output_path) -> None`: Save processed data

#### Units (`met_hybrid.io.units`)

**Functions:**

- `convert_mass(value, from_unit: str, to_unit: str) -> Union[float, np.ndarray]`: Convert mass units
- `convert_energy(value, from_unit: str, to_unit: str) -> Union[float, np.ndarray]`: Convert energy units
- `harmonize_units(df: pd.DataFrame, unit_map: Dict) -> pd.DataFrame`: Harmonize units across DataFrame

### met_hybrid.preprocess

#### Clean (`met_hybrid.preprocess.clean`)

**Functions:**

- `remove_outliers(df, columns=None, method='iqr', threshold=3.0) -> pd.DataFrame`: Remove statistical outliers
- `handle_missing_values(df, strategy='interpolate', by_subject=True) -> pd.DataFrame`: Handle missing data
- `validate_physiological_constraints(df) -> pd.DataFrame`: Check physiological plausibility
- `clean_data(df, remove_outliers_config=None, missing_values_config=None) -> pd.DataFrame`: Complete cleaning pipeline

#### Align (`met_hybrid.preprocess.align`)

**Functions:**

- `resample_timeseries(df, target_frequency='1D', method='linear') -> pd.DataFrame`: Resample to consistent frequency
- `align_study_timelines(df, alignment_method='baseline') -> pd.DataFrame`: Align study timelines
- `normalize_by_baseline(df, columns, baseline_window=(0, 14)) -> pd.DataFrame`: Normalize by baseline values
- `standardize_features(df, columns=None, by_study=True) -> Tuple[pd.DataFrame, Dict]`: Z-score standardization

### met_hybrid.model

#### ODE System (`met_hybrid.model.ode_system`)

**Classes:**

- `MetabolicODESystem(parameters=None)`: Mechanistic ODE system for metabolic dynamics

**Methods:**

- `.derivatives(t, y, energy_intake, diet_type) -> np.ndarray`: Compute state derivatives
- `.simulate(initial_state, energy_intake_schedule, diet_schedule, t_span, t_eval=None) -> Dict`: Simulate ODE system
- `.steady_state_weight(energy_intake, diet_type='HC') -> ODEState`: Find steady-state weight
- `.parameter_sensitivity(parameter_name, parameter_range, n_points=10) -> Dict`: Parameter sensitivity analysis

#### Simulator (`met_hybrid.model.simulator`)

**Classes:**

- `BatchODESimulator(ode_system=None, n_jobs=-1)`: Batch simulation for multiple subjects

**Methods:**

- `.simulate_subject(subject_data, parameters=None, target_columns=None) -> Dict`: Simulate single subject
- `.simulate_batch(data, parameters=None, target_columns=None) -> List[Dict]`: Simulate multiple subjects in parallel
- `.compute_residuals(simulation_results, target_columns=None) -> pd.DataFrame`: Compute residuals vs targets
- `.predict_trajectories(data, parameters, target_columns=None) -> pd.DataFrame`: Generate predictions DataFrame

#### Residual XGB (`met_hybrid.model.residual_xgb`)

**Classes:**

- `ResidualXGBModel(target_columns=None, xgb_params=None)`: XGBoost residual modeling

**Methods:**

- `.create_features(residual_data, original_data=None, lag_steps=3) -> pd.DataFrame`: Engineer features
- `.fit(features_df, validation_split=0.2, early_stopping_rounds=10) -> Dict`: Train XGBoost models
- `.predict(features_df, return_uncertainty=False) -> pd.DataFrame`: Predict residuals
- `.feature_importance(target_col, importance_type='gain') -> pd.Series`: Get feature importance

### met_hybrid.train

#### Pipeline (`met_hybrid.train.pipeline`)

**Classes:**

- `HybridTrainingPipeline(target_columns=None, ode_params_bounds=None, xgb_params=None)`: Complete training pipeline

**Methods:**

- `.fit_ode_parameters(data, method='least_squares', max_iter=100) -> ODEParameters`: Fit ODE parameters
- `.fit_xgb_model(data, ode_parameters=None, validation_split=0.2) -> Dict`: Fit XGBoost on residuals
- `.fit(data, fit_ode=True, fit_xgb=True, ...) -> Dict`: Fit complete hybrid model
- `.predict(data, use_xgb=True, return_components=False) -> pd.DataFrame`: Make hybrid predictions
- `.save_model(filepath) -> None`: Save fitted model
- `.load_model(filepath) -> None`: Load fitted model

**Functions:**

- `create_baseline_models(data, target_columns) -> Dict`: Create baseline models for comparison

#### Cross-Validation (`met_hybrid.train.cv`)

**Classes:**

- `HybridModelCV(cv_method='group', n_splits=5, group_column='study_id')`: Cross-validation for hybrid models

**Methods:**

- `.create_cv_splits(data) -> List[Tuple[pd.DataFrame, pd.DataFrame]]`: Create CV splits
- `.evaluate_hybrid_model(data, target_columns=None, pipeline_params=None) -> Dict`: Evaluate with CV
- `.compare_models(data, target_columns=None, include_baselines=True) -> Dict`: Compare multiple models

### met_hybrid.eval

#### Metrics (`met_hybrid.eval.metrics`)

**Functions:**

- `calculate_regression_metrics(y_true, y_pred, sample_weight=None) -> Dict[str, float]`: Comprehensive regression metrics
- `evaluate_predictions(predictions_df, target_columns, groupby_columns=None) -> Dict`: Evaluate predictions with grouping
- `evaluate_time_series_predictions(predictions_df, target_columns, time_column='time_days') -> Dict`: Time series specific metrics
- `create_evaluation_report(evaluation_results, target_columns, model_name='Model') -> str`: Formatted evaluation report

#### Plots (`met_hybrid.eval.plots`)

**Functions:**

- `plot_weight_trajectories(data, predictions=None, subject_ids=None, save_path=None) -> plt.Figure`: Plot weight trajectories
- `plot_plateau_demonstration(save_path=None) -> plt.Figure`: Demonstrate weight loss plateaus
- `plot_satiety_curves(save_path=None) -> plt.Figure`: Plot satiety curves for diet types
- `plot_model_comparison(cv_results, target_columns, save_path=None) -> plt.Figure`: Compare model performance
- `plot_residual_analysis(predictions, target_columns, save_path=None) -> plt.Figure`: Residual analysis plots
- `create_demo_plots(data_path=None, model_path=None, output_dir=Path('figs')) -> List[str]`: Create all demo plots

### met_hybrid.utils

#### Logging (`met_hybrid.utils.logging`)

**Functions:**

- `setup_logging(level='INFO', log_file=None, format_string=None) -> None`: Configure logging
- `get_logger(name: str) -> logger`: Get logger instance

## CLI Interface

### Commands

**Main Command:**
```bash
met-hybrid [OPTIONS] COMMAND [ARGS]...
```

**Global Options:**
- `--log-level TEXT`: Logging level (default: INFO)
- `--log-file TEXT`: Log file path

**Available Commands:**

#### prepare
```bash
met-hybrid prepare --config PATH [--input PATH] [--output PATH]
```
Prepare and preprocess data.

**Options:**
- `--config PATH`: Configuration file path (required)
- `--input PATH`: Input data path (overrides config)
- `--output PATH`: Output data path (overrides config)

#### train
```bash
met-hybrid train --config PATH [--data PATH] [--output PATH]
```
Train hybrid ODE+XGBoost model.

**Options:**
- `--config PATH`: Configuration file path (required)
- `--data PATH`: Training data path (overrides config)
- `--output PATH`: Model output path (overrides config)

#### evaluate
```bash
met-hybrid evaluate --config PATH [--cv INTEGER] [--data PATH] [--output PATH]
```
Evaluate model using cross-validation.

**Options:**
- `--config PATH`: Configuration file path (required)
- `--cv INTEGER`: Number of CV folds (default: 5)
- `--data PATH`: Data path (overrides config)
- `--output PATH`: Results output path

#### plot
```bash
met-hybrid plot [--output PATH] [--data PATH] [--model PATH]
```
Generate plots and visualizations.

**Options:**
- `--output PATH`: Output directory for plots (default: figs/)
- `--data PATH`: Data path for plotting
- `--model PATH`: Model path for predictions

#### demo
```bash
met-hybrid demo
```
Run end-to-end demo with synthetic data. No additional options required.

## Configuration Schema

### Default Configuration Structure

```yaml
# Data configuration
data:
  input_path: str                    # Input data file path
  output_path: str                   # Processed data output path
  n_subjects: int                    # Synthetic data: number of subjects
  n_timepoints: int                  # Synthetic data: timepoints per subject
  study_duration_days: int           # Synthetic data: study duration
  species: str                       # Synthetic data: species type
  diet_types: List[str]              # Synthetic data: diet types
  random_seed: int                   # Synthetic data: random seed

# Preprocessing configuration  
preprocessing:
  outliers:
    method: str                      # Outlier detection method
    threshold: float                 # Outlier threshold
    by_group: str                    # Group column for outlier detection
  missing_values:
    strategy: str                    # Missing value strategy
    by_subject: bool                 # Handle missing values per subject
  resample_freq: str                 # Resampling frequency
  alignment_method: str              # Timeline alignment method
  baseline_window: List[float]       # Baseline period definition
  normalize_columns: List[str]       # Columns to normalize
  standardize_columns: List[str]     # Columns to standardize

# Model configuration
model:
  target_columns: List[str]          # Target variables to model
  ode_parameter_bounds: Dict         # ODE parameter bounds
  xgb_params: Dict                   # XGBoost hyperparameters

# Training configuration
training:
  fit_ode: bool                      # Whether to fit ODE parameters
  fit_xgb: bool                      # Whether to fit XGBoost
  ode_method: str                    # ODE optimization method
  ode_max_iter: int                  # Maximum ODE iterations
  xgb_validation_split: float        # XGBoost validation split
  xgb_early_stopping_rounds: int    # XGBoost early stopping
  model_output_path: str             # Model save path

# Evaluation configuration
evaluation:
  cv_method: str                     # Cross-validation method
  group_column: str                  # Group column for CV
  stratify_column: str               # Stratification column
  include_baselines: bool            # Include baseline models
  metrics: List[str]                 # Metrics to compute

# Logging configuration
logging:
  level: str                         # Log level
  format: str                        # Log format
  log_file: str                      # Log file path
```

## Error Handling

### Common Exceptions

- `ValueError`: Invalid parameter values or data format issues
- `FileNotFoundError`: Missing input files or directories  
- `RuntimeError`: ODE integration failures or model fitting errors
- `ValidationError`: Pydantic schema validation failures

### Error Messages

The package provides informative error messages with suggestions for resolution:

```python
# Example error handling
try:
    pipeline = HybridTrainingPipeline()
    pipeline.fit(data)
except ValueError as e:
    logger.error(f"Data validation failed: {e}")
except RuntimeError as e:
    logger.error(f"Model fitting failed: {e}")
```

## Performance Considerations

### Memory Usage

- **Batch Processing**: Use `n_jobs` parameter to control parallelism
- **Large Datasets**: Consider data chunking for >100k records
- **Memory Monitoring**: Monitor RAM usage during ODE optimization

### Computational Time

- **ODE Fitting**: O(n_iterations × n_subjects × n_timepoints)
- **XGBoost Training**: O(n_estimators × n_features × n_samples)  
- **Parallel Processing**: Scales near-linearly with CPU cores

### Scaling Guidelines

- **Small datasets** (<1k records): Single-threaded processing sufficient
- **Medium datasets** (1k-10k records): Use 4-8 parallel jobs
- **Large datasets** (>10k records): Consider distributed processing

## Version Compatibility

### Python Versions
- **Supported**: Python 3.11+
- **Recommended**: Python 3.11 for best performance

### Dependency Versions
- **NumPy**: >=1.24.0
- **Pandas**: >=2.0.0  
- **SciPy**: >=1.10.0
- **XGBoost**: >=2.0.0
- **Scikit-learn**: >=1.3.0

### Breaking Changes

See [CHANGELOG.md](../CHANGELOG.md) for version-specific breaking changes and migration guides.