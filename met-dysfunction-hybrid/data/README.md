# Data Directory

This directory contains the data for the met-dysfunction-hybrid project.

## Structure

```
data/
├── raw/           # Raw input data files
├── interim/       # Intermediate processing results
└── processed/     # Final processed data ready for modeling
```

## Expected Data Format

The model expects CSV files with the following columns:

### Required Columns

- `subject_id` (str): Unique subject identifier
- `species` (str): "human", "mouse", or "rat"
- `study_id` (str): Study/cohort identifier for grouping
- `time_days` (float): Time from baseline in days (≥0)
- `weight_kg` (float): Total body weight in kg

### Optional Columns

- `fat_mass_kg` (float): Fat mass in kg
- `lean_mass_kg` (float): Lean mass in kg  
- `kcal_in` (float): Energy intake in kcal/day
- `kcal_out` (float): Energy expenditure in kcal/day
- `diet_type` (str): "HC" (high-carb) or "HF" (high-fat)
- `leptin_ng_ml` (float): Leptin concentration in ng/mL
- `ghrelin_pg_ml` (float): Ghrelin concentration in pg/mL

## Data Sources

### Real Data Integration

To use your own data:

1. **Format your data** according to the schema above
2. **Place CSV files** in `data/raw/`
3. **Update configuration** in `configs/default.yaml`:
   ```yaml
   data:
     input_path: "data/raw/your_data.csv"
   ```
4. **Run preprocessing**:
   ```bash
   met-hybrid prepare --config configs/default.yaml
   ```

### Synthetic Data Generation

If no real data is available, the system can generate synthetic data:

```bash
# Generate synthetic data automatically
met-hybrid demo

# Or generate synthetic data manually
python -c "
from met_hybrid.io.loaders import generate_synthetic_data
data = generate_synthetic_data(n_subjects=100, study_duration_days=180)
data.to_csv('data/raw/synthetic_data.csv', index=False)
"
```

## Data Quality Requirements

### Temporal Requirements
- **Minimum timepoints**: 10 per subject
- **Minimum duration**: 30 days
- **Regular sampling**: Daily or weekly preferred
- **Baseline period**: At least 7 days at study start

### Sample Size Requirements
- **Minimum subjects**: 20 (50+ recommended)
- **Multiple studies**: 2+ cohorts for robust validation
- **Balanced groups**: Similar sample sizes across diet types

### Data Completeness
- **Required variables**: `subject_id`, `time_days`, `weight_kg` must be complete
- **Missing data**: <20% missing for optional variables
- **Outliers**: Will be automatically detected and handled

## Unit Harmonization

The system supports automatic unit conversion:

### Mass Units
- `kg` (standard)
- `g`, `lb`, `oz`

### Energy Units  
- `kcal` (standard)
- `cal`, `kj`, `j`

### Concentration Units
- `ng_ml` (leptin standard)
- `pg_ml` (ghrelin standard)  
- `ng_l`, `ug_ml`, `mg_ml`

### Time Units
- `days` (standard)
- `hours`, `weeks`, `months`, `years`

Configure unit conversion in your config file:
```yaml
preprocessing:
  unit_harmonization:
    weight_kg: 
      from: "lb"
      to: "kg"
    leptin_ng_ml:
      from: "pg_ml" 
      to: "ng_ml"
```

## Cross-Species Considerations

### Human Data
- **Weight range**: 30-300 kg
- **Study duration**: weeks to years
- **Energy intake**: 1200-4000 kcal/day
- **Leptin range**: 1-50 ng/mL
- **Ghrelin range**: 200-2000 pg/mL

### Mouse Data  
- **Weight range**: 10-50 g (0.01-0.05 kg)
- **Study duration**: days to weeks
- **Energy intake**: 5-20 kcal/day
- **Leptin range**: 0.5-15 ng/mL
- **Ghrelin range**: 500-3000 pg/mL

### Rat Data
- **Weight range**: 100-1000 g (0.1-1.0 kg)  
- **Study duration**: days to months
- **Energy intake**: 20-100 kcal/day
- **Leptin range**: 1-20 ng/mL
- **Ghrelin range**: 400-2500 pg/mL

## Privacy and Ethics

### Data Protection
- **No PHI**: Remove all personally identifiable information
- **Anonymization**: Use anonymous subject IDs only
- **Local storage**: Keep sensitive data on secure local systems

### Sharing Guidelines
- **Synthetic data**: Safe to share publicly
- **Real data**: Follow institutional data sharing policies
- **Aggregated results**: Generally safe to share

## Troubleshooting

### Common Issues

**"Missing required columns"**
- Check column names match expected schema exactly
- Ensure `subject_id`, `time_days`, `weight_kg` are present

**"Data validation failed"**  
- Check for negative time values
- Verify weight values are in reasonable ranges
- Ensure species field contains valid values

**"Insufficient data"**
- Need minimum 20 subjects with 10+ timepoints each
- Check for subjects with too few measurements

**"Unit conversion failed"**
- Verify unit names in configuration file
- Check for typos in unit specifications

### Data Diagnostic Commands

```bash
# Check data schema
met-hybrid prepare --config configs/default.yaml --input your_data.csv

# Generate data quality report  
python -c "
from met_hybrid.io.loaders import load_csv
from met_hybrid.preprocess.clean import validate_physiological_constraints
data = load_csv('data/raw/your_data.csv')
validate_physiological_constraints(data)
"
```

## Example Datasets

See `notebooks/` for examples of:
- Loading and exploring real datasets
- Generating synthetic data variants
- Data quality assessment procedures
- Cross-species analysis workflows