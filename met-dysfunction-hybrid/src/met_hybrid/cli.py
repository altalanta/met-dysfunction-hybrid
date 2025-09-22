"""Command line interface for met-dysfunction-hybrid."""

import sys
from pathlib import Path
from typing import Optional

import click
import pandas as pd
import yaml
from loguru import logger

from .io.loaders import generate_synthetic_data, load_csv, save_processed_data
from .preprocess.clean import clean_data
from .preprocess.align import align_and_normalize
from .train.pipeline import HybridTrainingPipeline
from .train.cv import HybridModelCV
from .eval.metrics import create_evaluation_report, evaluate_predictions
from .utils.logging import setup_logging


@click.group()
@click.option("--log-level", default="INFO", help="Logging level")
@click.option("--log-file", help="Log file path")
def main(log_level: str, log_file: Optional[str]) -> None:
    """Met-dysfunction-hybrid: Hybrid mechanistic+ML metabolic modeling."""
    setup_logging(level=log_level, log_file=log_file)


@main.command()
@click.option("--config", required=True, help="Configuration file path")
@click.option("--input", help="Input data path (overrides config)")
@click.option("--output", help="Output data path (overrides config)")
def prepare(config: str, input: Optional[str], output: Optional[str]) -> None:
    """Prepare and preprocess data."""
    logger.info("Starting data preparation")
    
    # Load configuration
    with open(config, "r") as f:
        cfg = yaml.safe_load(f)
    
    data_cfg = cfg.get("data", {})
    preprocess_cfg = cfg.get("preprocessing", {})
    
    # Determine input/output paths
    input_path = input or data_cfg.get("input_path")
    output_path = output or data_cfg.get("output_path", "data/processed/prepared_data.csv")
    
    if not input_path:
        logger.error("No input path specified")
        sys.exit(1)
    
    # Load data
    if Path(input_path).exists():
        logger.info(f"Loading data from {input_path}")
        df = load_csv(input_path)
    else:
        logger.info("Input path not found, generating synthetic data")
        df = generate_synthetic_data(
            n_subjects=data_cfg.get("n_subjects", 100),
            n_timepoints=data_cfg.get("n_timepoints", 50),
            study_duration_days=data_cfg.get("study_duration_days", 180),
        )
    
    logger.info(f"Loaded {len(df)} records from {df['subject_id'].nunique()} subjects")
    
    # Clean data
    logger.info("Cleaning data")
    df_clean = clean_data(
        df,
        remove_outliers_config=preprocess_cfg.get("outliers"),
        missing_values_config=preprocess_cfg.get("missing_values"),
    )
    
    # Align and normalize
    logger.info("Aligning and normalizing data")
    df_processed, metadata = align_and_normalize(
        df_clean,
        resample_freq=preprocess_cfg.get("resample_freq", "1D"),
        normalize_columns=preprocess_cfg.get("normalize_columns"),
        standardize_columns=preprocess_cfg.get("standardize_columns"),
    )
    
    # Save processed data
    save_processed_data(df_processed, output_path)
    
    # Save metadata
    metadata_path = Path(output_path).parent / "preprocessing_metadata.yaml"
    with open(metadata_path, "w") as f:
        yaml.dump(metadata, f)
    
    logger.info(f"Data preparation complete. Saved {len(df_processed)} records to {output_path}")


@main.command()
@click.option("--config", required=True, help="Configuration file path")
@click.option("--data", help="Training data path (overrides config)")
@click.option("--output", help="Model output path (overrides config)")
def train(config: str, data: Optional[str], output: Optional[str]) -> None:
    """Train hybrid ODE+XGBoost model."""
    logger.info("Starting model training")
    
    # Load configuration
    with open(config, "r") as f:
        cfg = yaml.safe_load(f)
    
    training_cfg = cfg.get("training", {})
    model_cfg = cfg.get("model", {})
    
    # Load data
    data_path = data or cfg.get("data", {}).get("output_path", "data/processed/prepared_data.csv")
    
    if not Path(data_path).exists():
        logger.error(f"Training data not found: {data_path}")
        sys.exit(1)
    
    logger.info(f"Loading training data from {data_path}")
    df = pd.read_csv(data_path)
    
    # Initialize training pipeline
    pipeline = HybridTrainingPipeline(
        target_columns=model_cfg.get("target_columns", ["weight_kg", "leptin_ng_ml", "ghrelin_pg_ml"]),
        xgb_params=model_cfg.get("xgb_params"),
    )
    
    # Train model
    def progress_callback(iteration: int, rmse: float, params: dict) -> None:
        if iteration % 10 == 0:
            logger.info(f"ODE optimization iteration {iteration}: RMSE = {rmse:.4f}")
    
    training_results = pipeline.fit(
        data=df,
        fit_ode=training_cfg.get("fit_ode", True),
        fit_xgb=training_cfg.get("fit_xgb", True),
        ode_method=training_cfg.get("ode_method", "least_squares"),
        ode_max_iter=training_cfg.get("ode_max_iter", 100),
        progress_callback=progress_callback,
    )
    
    # Save model
    model_path = output or training_cfg.get("model_output_path", "models/hybrid_model.pkl")
    pipeline.save_model(model_path)
    
    # Save training results
    results_path = Path(model_path).parent / "training_results.yaml"
    
    # Convert non-serializable objects
    serializable_results = {}
    if "ode_parameters" in training_results:
        serializable_results["ode_parameters"] = training_results["ode_parameters"].dict()
    if "ode_history" in training_results:
        ode_history = training_results["ode_history"]
        serializable_results["ode_history"] = {
            "final_rmse": ode_history["objective_values"][-1] if ode_history["objective_values"] else None,
            "n_iterations": len(ode_history["iterations"]),
        }
    if "xgb_history" in training_results:
        xgb_history = training_results["xgb_history"]
        serializable_results["xgb_summary"] = {}
        for target, history in xgb_history.items():
            serializable_results["xgb_summary"][target] = {
                "best_iteration": history.get("best_iteration"),
                "final_val_rmse": history.get("val_rmse", [])[-1] if history.get("val_rmse") else None,
            }
    
    with open(results_path, "w") as f:
        yaml.dump(serializable_results, f)
    
    logger.info(f"Training complete. Model saved to {model_path}")


@main.command()
@click.option("--config", required=True, help="Configuration file path")
@click.option("--cv", default=5, help="Number of CV folds")
@click.option("--data", help="Data path (overrides config)")
@click.option("--output", help="Results output path")
def evaluate(config: str, cv: int, data: Optional[str], output: Optional[str]) -> None:
    """Evaluate model using cross-validation."""
    logger.info(f"Starting model evaluation with {cv}-fold CV")
    
    # Load configuration
    with open(config, "r") as f:
        cfg = yaml.safe_load(f)
    
    eval_cfg = cfg.get("evaluation", {})
    model_cfg = cfg.get("model", {})
    
    # Load data
    data_path = data or cfg.get("data", {}).get("output_path", "data/processed/prepared_data.csv")
    
    if not Path(data_path).exists():
        logger.error(f"Data not found: {data_path}")
        sys.exit(1)
    
    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    
    # Initialize CV evaluator
    cv_evaluator = HybridModelCV(
        cv_method=eval_cfg.get("cv_method", "group"),
        n_splits=cv,
        group_column=eval_cfg.get("group_column", "study_id"),
    )
    
    # Run evaluation
    target_columns = model_cfg.get("target_columns", ["weight_kg", "leptin_ng_ml", "ghrelin_pg_ml"])
    
    comparison_results = cv_evaluator.compare_models(
        data=df,
        target_columns=target_columns,
        include_baselines=eval_cfg.get("include_baselines", True),
    )
    
    # Create evaluation report
    summary_df = comparison_results["comparison_summary"]
    
    logger.info("Cross-validation Results:")
    logger.info("\n" + summary_df.to_string(index=False))
    
    # Save detailed results
    if output:
        output_path = Path(output)
    else:
        output_path = Path("results/evaluation_results.yaml")
    
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Save summary table
    summary_df.to_csv(output_path.parent / "cv_summary.csv", index=False)
    
    # Save detailed results (simplified for YAML)
    simplified_results = {}
    for model_name, results in comparison_results["individual_results"].items():
        simplified_results[model_name] = {
            "summary_metrics": results.get("summary_metrics", {}),
            "n_folds": len(results.get("fold_results", [])),
        }
    
    with open(output_path, "w") as f:
        yaml.dump(simplified_results, f)
    
    logger.info(f"Evaluation complete. Results saved to {output_path.parent}")


@main.command()
@click.option("--output", default="figs/", help="Output directory for plots")
@click.option("--data", help="Data path for plotting")
@click.option("--model", help="Model path for predictions")
def plot(output: str, data: Optional[str], model: Optional[str]) -> None:
    """Generate plots and visualizations."""
    logger.info("Generating plots")
    
    output_dir = Path(output)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    try:
        from .eval.plots import create_demo_plots
        
        # Generate demo plots
        figures = create_demo_plots(
            data_path=data,
            model_path=model,
            output_dir=output_dir,
        )
        
        logger.info(f"Generated {len(figures)} plots in {output_dir}")
        
    except ImportError:
        logger.warning("Plotting module not available. Creating placeholder files.")
        
        # Create placeholder plot files
        placeholder_plots = [
            "weight_loss_plateaus.png",
            "satiety_curves_hc_vs_hf.png",
            "model_comparison.png",
            "residual_analysis.png",
        ]
        
        for plot_name in placeholder_plots:
            plot_path = output_dir / plot_name
            plot_path.write_text(f"Placeholder for {plot_name}")
        
        logger.info(f"Created {len(placeholder_plots)} placeholder plots in {output_dir}")


@main.command()
def demo() -> None:
    """Run end-to-end demo with synthetic data."""
    logger.info("Running end-to-end demo")
    
    # Create demo directory
    demo_dir = Path("demo_output")
    demo_dir.mkdir(exist_ok=True)
    
    # Step 1: Generate synthetic data
    logger.info("Generating synthetic data")
    df = generate_synthetic_data(
        n_subjects=50,
        n_timepoints=30,
        study_duration_days=120,
        random_seed=42,
    )
    
    data_path = demo_dir / "synthetic_data.csv"
    df.to_csv(data_path, index=False)
    logger.info(f"Generated synthetic data: {len(df)} records, {df['subject_id'].nunique()} subjects")
    
    # Step 2: Preprocess data
    logger.info("Preprocessing data")
    df_clean = clean_data(df)
    df_processed, _ = align_and_normalize(df_clean)
    
    processed_path = demo_dir / "processed_data.csv"
    df_processed.to_csv(processed_path, index=False)
    
    # Step 3: Train model
    logger.info("Training hybrid model")
    pipeline = HybridTrainingPipeline(target_columns=["weight_kg", "leptin_ng_ml"])
    
    # Quick training for demo
    training_results = pipeline.fit(
        data=df_processed,
        fit_ode=True,
        fit_xgb=True,
        ode_max_iter=20,  # Reduced for demo
    )
    
    model_path = demo_dir / "demo_model.pkl"
    pipeline.save_model(model_path)
    
    # Step 4: Evaluate
    logger.info("Evaluating model")
    predictions = pipeline.predict(df_processed)
    
    eval_results = evaluate_predictions(
        predictions,
        target_columns=["weight_kg", "leptin_ng_ml"],
        groupby_columns=["species"],
    )
    
    # Create report
    report = create_evaluation_report(
        eval_results,
        target_columns=["weight_kg", "leptin_ng_ml"],
        model_name="Demo Hybrid Model",
    )
    
    report_path = demo_dir / "evaluation_report.txt"
    report_path.write_text(report)
    
    # Save predictions
    predictions_path = demo_dir / "predictions.csv"
    predictions.to_csv(predictions_path, index=False)
    
    logger.info("Demo complete!")
    logger.info(f"Results saved to {demo_dir}/")
    logger.info("\nDemo Summary:")
    logger.info(f"- Synthetic data: {len(df)} records")
    logger.info(f"- Processed data: {len(df_processed)} records")
    logger.info(f"- Model trained and saved to {model_path}")
    logger.info(f"- Evaluation report: {report_path}")
    
    # Print key metrics
    overall_metrics = eval_results.get("overall", {})
    for target_col in ["weight_kg", "leptin_ng_ml"]:
        if target_col in overall_metrics:
            metrics = overall_metrics[target_col]
            rmse = metrics.get("rmse", np.nan)
            r2 = metrics.get("r2", np.nan)
            logger.info(f"- {target_col}: RMSE={rmse:.4f}, R²={r2:.4f}")


if __name__ == "__main__":
    main()