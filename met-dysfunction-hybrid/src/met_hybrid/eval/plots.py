"""Plotting and visualization utilities."""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from loguru import logger

# Set plotting style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


def plot_weight_trajectories(
    data: pd.DataFrame,
    predictions: Optional[pd.DataFrame] = None,
    subject_ids: Optional[List[str]] = None,
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot weight trajectories with optional predictions.
    
    Args:
        data: DataFrame with weight data
        predictions: Optional predictions DataFrame
        subject_ids: Optional list of specific subjects to plot
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    if subject_ids is None:
        subject_ids = data['subject_id'].unique()[:4]
    
    for i, subject_id in enumerate(subject_ids[:4]):
        ax = axes[i]
        
        # Plot actual data
        subject_data = data[data['subject_id'] == subject_id]
        if not subject_data.empty:
            ax.plot(subject_data['time_days'], subject_data['weight_kg'], 
                   'o-', label='Actual', alpha=0.7, linewidth=2)
        
        # Plot predictions if available
        if predictions is not None:
            pred_data = predictions[predictions['subject_id'] == subject_id]
            if not pred_data.empty and 'weight_kg_hybrid_pred' in pred_data.columns:
                ax.plot(pred_data['time_days'], pred_data['weight_kg_hybrid_pred'],
                       's--', label='Hybrid Prediction', alpha=0.7, linewidth=2)
        
        ax.set_xlabel('Time (days)')
        ax.set_ylabel('Weight (kg)')
        ax.set_title(f'Subject {subject_id}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved weight trajectories plot to {save_path}")
    
    return fig


def plot_plateau_demonstration(
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Create demonstration plot of weight loss plateaus.
    
    Args:
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    # Generate example plateau data
    time = np.linspace(0, 180, 180)
    
    # Different plateau scenarios
    scenarios = {
        'No Plateau': lambda t: 80 - 15 * (1 - np.exp(-t/60)),
        'Early Plateau': lambda t: 80 - 10 * (1 - np.exp(-t/30)) - 5 * (1 - np.exp(-(t-60)/90)) * (t > 60),
        'Late Plateau': lambda t: 80 - 12 * (1 - np.exp(-t/40)) * (t < 90) - 3 * (t >= 90),
        'Multiple Plateaus': lambda t: 80 - 8 * (1 - np.exp(-t/25)) * (t < 60) - 4 * (1 - np.exp(-(t-60)/30)) * ((t >= 60) & (t < 120)) - 3 * (t >= 120),
    }
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    
    for i, (scenario, func) in enumerate(scenarios.items()):
        weight = func(time)
        # Add noise
        weight += np.random.normal(0, 0.5, len(time))
        
        ax.plot(time, weight, label=scenario, linewidth=2.5, color=colors[i])
    
    ax.set_xlabel('Time (days)', fontsize=12)
    ax.set_ylabel('Weight (kg)', fontsize=12)
    ax.set_title('Weight Loss Plateau Patterns', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    
    # Add annotations
    ax.annotate('Rapid initial loss', xy=(30, 72), xytext=(50, 68),
                arrowprops=dict(arrowstyle='->', color='gray'),
                fontsize=10, ha='center')
    
    ax.annotate('Plateau phase', xy=(120, 67), xytext=(140, 63),
                arrowprops=dict(arrowstyle='->', color='gray'),
                fontsize=10, ha='center')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved plateau demonstration plot to {save_path}")
    
    return fig


def plot_satiety_curves(
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot satiety curves for different diet types.
    
    Args:
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    # Simulate satiety response for different diet types
    time = np.linspace(0, 24, 100)  # 24 hours
    
    # Meal times (breakfast, lunch, dinner)
    meal_times = [7, 12, 18]
    
    # High-carb diet satiety
    hc_satiety = 0.3 + 0.2 * np.sin(2 * np.pi * time / 24)  # Circadian rhythm
    for meal_time in meal_times:
        # Sharp rise and fall for HC meals
        meal_response = 0.6 * np.exp(-((time - meal_time) ** 2) / 2)
        hc_satiety += meal_response
    
    # High-fat diet satiety
    hf_satiety = 0.4 + 0.15 * np.sin(2 * np.pi * time / 24)  # Higher baseline
    for meal_time in meal_times:
        # Slower rise, longer duration for HF meals
        meal_response = 0.4 * np.exp(-((time - meal_time) ** 2) / 8)
        hf_satiety += meal_response
    
    # Clip satiety to [0, 1]
    hc_satiety = np.clip(hc_satiety, 0, 1)
    hf_satiety = np.clip(hf_satiety, 0, 1)
    
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot satiety curves
    ax1.plot(time, hc_satiety, label='High-Carb Diet', linewidth=3, color='#ff7f0e')
    ax1.plot(time, hf_satiety, label='High-Fat Diet', linewidth=3, color='#2ca02c')
    
    # Mark meal times
    for meal_time in meal_times:
        ax1.axvline(meal_time, color='gray', linestyle='--', alpha=0.7)
    
    ax1.set_xlabel('Time of Day (hours)', fontsize=12)
    ax1.set_ylabel('Satiety Level', fontsize=12)
    ax1.set_title('Predicted Satiety Response by Diet Type', fontsize=14, fontweight='bold')
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    ax1.set_xlim(0, 24)
    ax1.set_ylim(0, 1)
    
    # Add meal labels
    meal_labels = ['Breakfast', 'Lunch', 'Dinner']
    for i, (meal_time, label) in enumerate(zip(meal_times, meal_labels)):
        ax1.text(meal_time, 0.95, label, ha='center', va='top', fontsize=10,
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))
    
    # Plot cumulative hunger (inverse of satiety area under curve)
    hc_hunger = 1 - hc_satiety
    hf_hunger = 1 - hf_satiety
    
    hc_cumulative = np.cumsum(hc_hunger) / len(hc_hunger)
    hf_cumulative = np.cumsum(hf_hunger) / len(hf_hunger)
    
    ax2.plot(time, hc_cumulative, label='High-Carb Diet', linewidth=3, color='#ff7f0e')
    ax2.plot(time, hf_cumulative, label='High-Fat Diet', linewidth=3, color='#2ca02c')
    
    ax2.set_xlabel('Time of Day (hours)', fontsize=12)
    ax2.set_ylabel('Cumulative Hunger', fontsize=12)
    ax2.set_title('Cumulative Hunger Throughout Day', fontsize=14, fontweight='bold')
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    ax2.set_xlim(0, 24)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved satiety curves plot to {save_path}")
    
    return fig


def plot_model_comparison(
    cv_results: Dict,
    target_columns: List[str],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot model comparison results.
    
    Args:
        cv_results: Cross-validation results dictionary
        target_columns: Target columns to plot
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    if 'comparison_summary' not in cv_results:
        logger.warning("No comparison summary found in cv_results")
        return plt.figure()
    
    summary_df = cv_results['comparison_summary']
    
    # Create subplots for each target
    n_targets = len(target_columns)
    fig, axes = plt.subplots(1, n_targets, figsize=(6 * n_targets, 6))
    if n_targets == 1:
        axes = [axes]
    
    for i, target_col in enumerate(target_columns):
        ax = axes[i]
        
        rmse_col = f"{target_col}_rmse"
        r2_col = f"{target_col}_r2"
        
        if rmse_col in summary_df.columns and r2_col in summary_df.columns:
            # Create scatter plot of RMSE vs R²
            valid_mask = ~(summary_df[rmse_col].isna() | summary_df[r2_col].isna())
            
            if valid_mask.any():
                x = summary_df.loc[valid_mask, rmse_col]
                y = summary_df.loc[valid_mask, r2_col]
                models = summary_df.loc[valid_mask, 'model']
                
                # Color mapping for model types
                colors = []
                for model in models:
                    if 'hybrid' in model.lower():
                        colors.append('#d62728')  # Red for hybrid
                    elif 'ode' in model.lower():
                        colors.append('#2ca02c')  # Green for ODE
                    elif 'xgb' in model.lower() or 'xgboost' in model.lower():
                        colors.append('#ff7f0e')  # Orange for XGBoost
                    else:
                        colors.append('#1f77b4')  # Blue for baseline
                
                scatter = ax.scatter(x, y, c=colors, s=100, alpha=0.7, edgecolors='black')
                
                # Add model labels
                for j, (xi, yi, model) in enumerate(zip(x, y, models)):
                    ax.annotate(model, (xi, yi), xytext=(5, 5), 
                              textcoords='offset points', fontsize=9)
        
        ax.set_xlabel(f'RMSE ({target_col})', fontsize=12)
        ax.set_ylabel(f'R² ({target_col})', fontsize=12)
        ax.set_title(f'Model Comparison: {target_col}', fontsize=13, fontweight='bold')
        ax.grid(True, alpha=0.3)
        
        # Add ideal point annotation
        ax.axhline(y=1.0, color='gray', linestyle='--', alpha=0.5, label='Perfect R²')
        ax.axvline(x=0.0, color='gray', linestyle='--', alpha=0.5, label='Perfect RMSE')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved model comparison plot to {save_path}")
    
    return fig


def plot_residual_analysis(
    predictions: pd.DataFrame,
    target_columns: List[str],
    save_path: Optional[str] = None,
) -> plt.Figure:
    """Plot residual analysis for model predictions.
    
    Args:
        predictions: DataFrame with predictions and actual values
        target_columns: Target columns to analyze
        save_path: Optional path to save figure
        
    Returns:
        Matplotlib figure
    """
    n_targets = len(target_columns)
    fig, axes = plt.subplots(2, n_targets, figsize=(6 * n_targets, 10))
    if n_targets == 1:
        axes = axes.reshape(-1, 1)
    
    for i, target_col in enumerate(target_columns):
        actual_col = target_col
        pred_col = f"{target_col}_hybrid_pred"
        
        if actual_col not in predictions.columns or pred_col not in predictions.columns:
            continue
        
        # Remove NaN values
        mask = ~(predictions[actual_col].isna() | predictions[pred_col].isna())
        if not mask.any():
            continue
        
        actual = predictions.loc[mask, actual_col]
        predicted = predictions.loc[mask, pred_col]
        residuals = actual - predicted
        
        # Prediction vs Actual plot
        ax1 = axes[0, i]
        ax1.scatter(predicted, actual, alpha=0.6, s=20)
        
        # Perfect prediction line
        min_val = min(actual.min(), predicted.min())
        max_val = max(actual.max(), predicted.max())
        ax1.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, alpha=0.8)
        
        ax1.set_xlabel(f'Predicted {target_col}', fontsize=11)
        ax1.set_ylabel(f'Actual {target_col}', fontsize=11)
        ax1.set_title(f'Predicted vs Actual: {target_col}', fontsize=12, fontweight='bold')
        ax1.grid(True, alpha=0.3)
        
        # Add R² annotation
        r2 = np.corrcoef(actual, predicted)[0, 1] ** 2
        ax1.text(0.05, 0.95, f'R² = {r2:.3f}', transform=ax1.transAxes,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        # Residual plot
        ax2 = axes[1, i]
        ax2.scatter(predicted, residuals, alpha=0.6, s=20)
        ax2.axhline(y=0, color='r', linestyle='--', linewidth=2, alpha=0.8)
        
        ax2.set_xlabel(f'Predicted {target_col}', fontsize=11)
        ax2.set_ylabel(f'Residuals', fontsize=11)
        ax2.set_title(f'Residual Plot: {target_col}', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        
        # Add residual statistics
        rmse = np.sqrt(np.mean(residuals ** 2))
        bias = np.mean(residuals)
        ax2.text(0.05, 0.95, f'RMSE = {rmse:.3f}\nBias = {bias:.3f}', 
                transform=ax2.transAxes,
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        logger.info(f"Saved residual analysis plot to {save_path}")
    
    return fig


def create_demo_plots(
    data_path: Optional[str] = None,
    model_path: Optional[str] = None,
    output_dir: Path = Path("figs"),
) -> List[str]:
    """Create demonstration plots for the repository.
    
    Args:
        data_path: Optional path to data file
        model_path: Optional path to model file
        output_dir: Output directory for plots
        
    Returns:
        List of created plot files
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    created_plots = []
    
    # Create plateau demonstration
    plateau_fig = plot_plateau_demonstration()
    plateau_path = output_dir / "weight_loss_plateaus.png"
    plateau_fig.savefig(plateau_path, dpi=300, bbox_inches='tight')
    plt.close(plateau_fig)
    created_plots.append(str(plateau_path))
    
    # Create satiety curves
    satiety_fig = plot_satiety_curves()
    satiety_path = output_dir / "satiety_curves_hc_vs_hf.png"
    satiety_fig.savefig(satiety_path, dpi=300, bbox_inches='tight')
    plt.close(satiety_fig)
    created_plots.append(str(satiety_path))
    
    # If data and model available, create more specific plots
    if data_path and Path(data_path).exists():
        try:
            data = pd.read_csv(data_path)
            
            # Weight trajectories
            weight_fig = plot_weight_trajectories(data)
            weight_path = output_dir / "example_weight_trajectories.png"
            weight_fig.savefig(weight_path, dpi=300, bbox_inches='tight')
            plt.close(weight_fig)
            created_plots.append(str(weight_path))
            
            if model_path and Path(model_path).exists():
                # Load model and make predictions for plotting
                try:
                    from ..train.pipeline import HybridTrainingPipeline
                    
                    pipeline = HybridTrainingPipeline()
                    pipeline.load_model(model_path)
                    
                    predictions = pipeline.predict(data)
                    
                    # Residual analysis
                    residual_fig = plot_residual_analysis(
                        predictions, 
                        ['weight_kg', 'leptin_ng_ml', 'ghrelin_pg_ml']
                    )
                    residual_path = output_dir / "residual_analysis.png"
                    residual_fig.savefig(residual_path, dpi=300, bbox_inches='tight')
                    plt.close(residual_fig)
                    created_plots.append(str(residual_path))
                    
                except Exception as e:
                    logger.warning(f"Could not create model-based plots: {e}")
        
        except Exception as e:
            logger.warning(f"Could not load data for plotting: {e}")
    
    logger.info(f"Created {len(created_plots)} demo plots in {output_dir}")
    return created_plots