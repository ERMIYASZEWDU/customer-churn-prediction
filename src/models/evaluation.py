"""
Comprehensive model evaluation and comparison framework for Customer Churn Prediction.

This module provides advanced evaluation metrics, visualizations, and business
impact analysis for comparing churn prediction models across different datasets.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
try:
    import plotly.express as px
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots
    PLOTLY_AVAILABLE = True
except ImportError:
    PLOTLY_AVAILABLE = False
    px = go = make_subplots = None

from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
    confusion_matrix, classification_report, roc_curve, precision_recall_curve,
    average_precision_score
)
from sklearn.calibration import calibration_curve
from typing import Dict, List, Tuple, Any, Optional
import joblib
from pathlib import Path
import logging
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ModelEvaluator:
    """
    Comprehensive model evaluation class with advanced metrics and visualizations.
    """
    
    def __init__(self):
        """Initialize the evaluator."""
        self.results = {}
        self.business_metrics = {}
        
    def evaluate_single_model(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series,
                            model_name: str, dataset_name: str = "") -> Dict[str, float]:
        """
        Comprehensive evaluation of a single model.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            model_name: Name of the model
            dataset_name: Name of dataset
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Basic metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba),
            'avg_precision': average_precision_score(y_test, y_pred_proba)
        }
        
        # Confusion matrix components
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        metrics.update({
            'true_positives': tp,
            'false_positives': fp,
            'true_negatives': tn,
            'false_negatives': fn,
            'specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'sensitivity': tp / (tp + fn) if (tp + fn) > 0 else 0
        })
        
        # Store predictions for later analysis
        key = f"{dataset_name}_{model_name}" if dataset_name else model_name
        self.results[key] = {
            'y_true': y_test,
            'y_pred': y_pred,
            'y_pred_proba': y_pred_proba,
            'metrics': metrics,
            'model_name': model_name,
            'dataset_name': dataset_name
        }
        
        logger.info(f"Evaluated {model_name} on {dataset_name}: AUC={metrics['roc_auc']:.4f}")
        return metrics
    
    def calculate_business_metrics(self, y_true: pd.Series, y_pred: np.ndarray,
                                 avg_clv: float = 1000, retention_cost: float = 100,
                                 acquisition_cost: float = 200) -> Dict[str, float]:
        """
        Calculate business impact metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            avg_clv: Average customer lifetime value
            retention_cost: Cost to retain a customer
            acquisition_cost: Cost to acquire new customer
            
        Returns:
            Dictionary with business metrics
        """
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        
        # Revenue calculations
        revenue_saved = tp * avg_clv  # Successfully retained customers
        retention_costs = (tp + fp) * retention_cost  # Total retention efforts
        missed_revenue = fn * avg_clv  # Lost customers we didn't identify
        acquisition_costs = fn * acquisition_cost  # Cost to replace lost customers
        
        # Net calculations
        total_costs = retention_costs + acquisition_costs
        total_potential_loss = (tp + fn) * avg_clv  # Total at-risk revenue
        net_benefit = revenue_saved - retention_costs - acquisition_costs
        
        # Efficiency metrics
        retention_efficiency = tp / (tp + fp) if (tp + fp) > 0 else 0
        coverage = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        return {
            'revenue_saved': revenue_saved,
            'retention_costs': retention_costs,
            'missed_revenue': missed_revenue,
            'acquisition_costs': acquisition_costs,
            'total_costs': total_costs,
            'net_benefit': net_benefit,
            'roi_percentage': (net_benefit / retention_costs * 100) if retention_costs > 0 else 0,
            'customers_saved': tp,
            'customers_lost': fn,
            'retention_attempts': tp + fp,
            'retention_efficiency': retention_efficiency,
            'coverage': coverage,
            'cost_per_customer_saved': retention_costs / tp if tp > 0 else 0
        }
    
    def compare_models_performance(self, results_dict: Dict[str, Dict]) -> pd.DataFrame:
        """
        Compare performance metrics across multiple models.
        
        Args:
            results_dict: Dictionary of model results
            
        Returns:
            DataFrame with comparison metrics
        """
        comparison_data = []
        
        for key, result in results_dict.items():
            metrics = result['metrics']
            row = {
                'Model': result['model_name'],
                'Dataset': result['dataset_name'],
                'Accuracy': metrics['accuracy'],
                'Precision': metrics['precision'],
                'Recall': metrics['recall'],
                'F1-Score': metrics['f1_score'],
                'ROC-AUC': metrics['roc_auc'],
                'Avg Precision': metrics['avg_precision']
            }
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        return comparison_df
    
    def plot_roc_curves(self, results_dict: Dict[str, Dict], title: str = "ROC Curves") -> plt.Figure:
        """
        Plot ROC curves for multiple models.
        
        Args:
            results_dict: Dictionary of model results
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        plt.figure(figsize=(10, 8))
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(results_dict)))
        
        for i, (key, result) in enumerate(results_dict.items()):
            y_true = result['y_true']
            y_pred_proba = result['y_pred_proba']
            
            fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
            auc = roc_auc_score(y_true, y_pred_proba)
            
            plt.plot(fpr, tpr, color=colors[i], lw=2, 
                    label=f"{result['model_name']} (AUC = {auc:.3f})")
        
        # Plot diagonal line
        plt.plot([0, 1], [0, 1], 'k--', lw=1)
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate')
        plt.ylabel('True Positive Rate')
        plt.title(title)
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        return plt.gcf()
    
    def plot_precision_recall_curves(self, results_dict: Dict[str, Dict], 
                                    title: str = "Precision-Recall Curves") -> plt.Figure:
        """
        Plot Precision-Recall curves for multiple models.
        
        Args:
            results_dict: Dictionary of model results
            title: Plot title
            
        Returns:
            Matplotlib figure
        """
        plt.figure(figsize=(10, 8))
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(results_dict)))
        
        for i, (key, result) in enumerate(results_dict.items()):
            y_true = result['y_true']
            y_pred_proba = result['y_pred_proba']
            
            precision, recall, _ = precision_recall_curve(y_true, y_pred_proba)
            avg_precision = average_precision_score(y_true, y_pred_proba)
            
            plt.plot(recall, precision, color=colors[i], lw=2,
                    label=f"{result['model_name']} (AP = {avg_precision:.3f})")
        
        # Baseline
        baseline = sum(result['y_true']) / len(result['y_true'])
        plt.axhline(y=baseline, color='k', linestyle='--', 
                   label=f'Baseline (AP = {baseline:.3f})')
        
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('Recall')
        plt.ylabel('Precision')
        plt.title(title)
        plt.legend()
        plt.grid(True, alpha=0.3)
        
        return plt.gcf()
    
    def plot_confusion_matrices(self, results_dict: Dict[str, Dict]) -> plt.Figure:
        """
        Plot confusion matrices for multiple models.
        
        Args:
            results_dict: Dictionary of model results
            
        Returns:
            Matplotlib figure
        """
        n_models = len(results_dict)
        cols = min(3, n_models)
        rows = (n_models + cols - 1) // cols
        
        fig, axes = plt.subplots(rows, cols, figsize=(5*cols, 4*rows))
        if n_models == 1:
            axes = [axes]
        elif rows == 1:
            axes = axes.reshape(1, -1)
        
        for i, (key, result) in enumerate(results_dict.items()):
            row, col = i // cols, i % cols
            ax = axes[row, col] if rows > 1 else axes[col]
            
            y_true = result['y_true']
            y_pred = result['y_pred']
            
            cm = confusion_matrix(y_true, y_pred)
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                       xticklabels=['No Churn', 'Churn'],
                       yticklabels=['No Churn', 'Churn'])
            
            ax.set_title(f"{result['model_name']}")
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
        
        # Hide empty subplots
        for i in range(n_models, rows * cols):
            row, col = i // cols, i % cols
            axes[row, col].set_visible(False) if rows > 1 else axes[col].set_visible(False)
        
        plt.tight_layout()
        return fig
    
    def plot_model_comparison_radar(self, comparison_df: pd.DataFrame, 
                                  dataset_name: str = "") -> plt.Figure:
        """
        Create radar chart for model comparison.
        
        Args:
            comparison_df: DataFrame with model metrics
            dataset_name: Name of dataset
            
        Returns:
            Matplotlib figure
        """
        # Filter for specific dataset if provided
        if dataset_name:
            df = comparison_df[comparison_df['Dataset'] == dataset_name].copy()
        else:
            df = comparison_df.copy()
        
        metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']
        
        # Create radar chart
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False)
        angles = np.concatenate((angles, [angles[0]]))  # Complete the circle
        
        fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(projection='polar'))
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(df)))
        
        for i, (_, row) in enumerate(df.iterrows()):
            values = [row[metric] for metric in metrics]
            values += [values[0]]  # Complete the circle
            
            ax.plot(angles, values, 'o-', linewidth=2, color=colors[i], 
                   label=row['Model'])
            ax.fill(angles, values, alpha=0.25, color=colors[i])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics)
        ax.set_ylim(0, 1)
        ax.set_title(f'Model Performance Comparison{" - " + dataset_name if dataset_name else ""}',
                    pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.2, 1.0))
        ax.grid(True)
        
        return fig
    
    def create_business_impact_summary(self, results_dict: Dict[str, Dict],
                                     clv_values: Dict[str, float] = None) -> pd.DataFrame:
        """
        Create business impact summary for all models.
        
        Args:
            results_dict: Dictionary of model results
            clv_values: Dictionary of CLV values by dataset
            
        Returns:
            DataFrame with business impact metrics
        """
        if clv_values is None:
            clv_values = {'telco': 1200, 'bank': 2000, 'ecommerce': 800}
        
        business_data = []
        
        for key, result in results_dict.items():
            dataset = result['dataset_name'].lower()
            clv = clv_values.get(dataset, 1000)
            
            business_metrics = self.calculate_business_metrics(
                result['y_true'], result['y_pred'],
                avg_clv=clv, retention_cost=clv*0.1, acquisition_cost=clv*0.2
            )
            
            row = {
                'Model': result['model_name'],
                'Dataset': result['dataset_name'],
                'Customers Saved': business_metrics['customers_saved'],
                'Revenue Saved': business_metrics['revenue_saved'],
                'Retention Cost': business_metrics['retention_costs'],
                'Net Benefit': business_metrics['net_benefit'],
                'ROI (%)': business_metrics['roi_percentage'],
                'Retention Efficiency': business_metrics['retention_efficiency'],
                'Coverage': business_metrics['coverage']
            }
            business_data.append(row)
        
        business_df = pd.DataFrame(business_data)
        return business_df
    
    def generate_evaluation_report(self, results_dict: Dict[str, Dict], 
                                 output_dir: str = "reports") -> str:
        """
        Generate comprehensive evaluation report.
        
        Args:
            results_dict: Dictionary of model results
            output_dir: Output directory for report
            
        Returns:
            Report content as string
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Generate comparisons
        performance_df = self.compare_models_performance(results_dict)
        business_df = self.create_business_impact_summary(results_dict)
        
        # Create report content
        report_lines = [
            "# Customer Churn Prediction - Model Evaluation Report\n",
            f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
            f"Total models evaluated: {len(results_dict)}\n",
            
            "## Model Performance Summary\n",
            performance_df.round(4).to_string(index=False),
            "\n",
            
            "## Business Impact Analysis\n",
            business_df.round(2).to_string(index=False),
            "\n",
            
            "## Key Findings\n"
        ]
        
        # Add key findings
        best_auc_model = performance_df.loc[performance_df['ROC-AUC'].idxmax()]
        best_business_model = business_df.loc[business_df['Net Benefit'].idxmax()]
        
        report_lines.extend([
            f"### Performance Leader\n",
            f"- **Best AUC Score**: {best_auc_model['Model']} on {best_auc_model['Dataset']} "
            f"({best_auc_model['ROC-AUC']:.4f})\n",
            f"- **Best Business Impact**: {best_business_model['Model']} on {best_business_model['Dataset']} "
            f"(${best_business_model['Net Benefit']:,.0f} net benefit)\n",
            
            "### Dataset Performance\n"
        ])
        
        # Dataset-wise analysis
        for dataset in performance_df['Dataset'].unique():
            dataset_perf = performance_df[performance_df['Dataset'] == dataset]
            best_model = dataset_perf.loc[dataset_perf['ROC-AUC'].idxmax()]
            
            report_lines.append(
                f"- **{dataset}**: Best model is {best_model['Model']} "
                f"(AUC: {best_model['ROC-AUC']:.4f})\n"
            )
        
        report_content = "".join(report_lines)
        
        # Save report
        report_path = Path(output_dir) / "model_evaluation_report.md"
        with open(report_path, 'w') as f:
            f.write(report_content)
        
        logger.info(f"Evaluation report saved to {report_path}")
        return report_content


def evaluate_all_saved_models(models_dir: str = "models") -> Dict[str, Any]:
    """
    Load and evaluate all saved models.
    
    Args:
        models_dir: Directory containing saved models
        
    Returns:
        Dictionary with evaluation results
    """
    from data.preprocessing import prepare_dataset_for_modeling
    
    models_path = Path(models_dir)
    datasets = ['telco', 'bank', 'ecommerce']
    
    evaluator = ModelEvaluator()
    all_results = {}
    
    for dataset in datasets:
        dataset_path = models_path / dataset
        if not dataset_path.exists():
            logger.warning(f"No models found for {dataset} dataset")
            continue
        
        # Load test data
        data_file = f"data/raw/{dataset}_churn.csv"
        data_splits = prepare_dataset_for_modeling(data_file, dataset, test_size=0.2, random_state=42)
        X_test = data_splits['X_test']
        y_test = data_splits['y_test']
        
        # Load and evaluate models
        for model_file in dataset_path.glob("*_model.pkl"):
            model_name = model_file.stem.replace("_model", "")
            
            try:
                model = joblib.load(model_file)
                metrics = evaluator.evaluate_single_model(
                    model, X_test, y_test, model_name, dataset.title()
                )
                all_results[f"{dataset}_{model_name}"] = evaluator.results[f"{dataset.title()}_{model_name}"]
                
            except Exception as e:
                logger.error(f"Error evaluating {model_name} on {dataset}: {str(e)}")
                continue
    
    return {
        'evaluator': evaluator,
        'results': all_results
    }


if __name__ == "__main__":
    print("Model Evaluation Framework")
    print("=========================")
    print("This module provides comprehensive evaluation capabilities:")
    print("- Performance metrics (Accuracy, Precision, Recall, F1, AUC)")
    print("- Business impact analysis (ROI, revenue saved, retention costs)")
    print("- Visualization tools (ROC curves, confusion matrices, radar charts)")
    print("- Comparison framework across models and datasets")
    print("- Automated report generation")
    print("\nExample usage:")
    print("  evaluator = ModelEvaluator()")
    print("  results = evaluate_all_saved_models()")
    print("  report = evaluator.generate_evaluation_report(results['results'])")