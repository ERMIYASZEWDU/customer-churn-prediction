"""
Machine Learning model training for Customer Churn Prediction.

This module provides comprehensive model training capabilities including
Logistic Regression, Random Forest, XGBoost, and ensemble methods with
hyperparameter tuning and cross-validation.
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.model_selection import GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.metrics import (classification_report, confusion_matrix, roc_auc_score,
                            precision_recall_curve, roc_curve, accuracy_score,
                            precision_score, recall_score, f1_score)
import xgboost as xgb
from typing import Dict, Tuple, Any, List
import joblib
import logging
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ChurnModelTrainer:
    """
    Comprehensive model training class for customer churn prediction.
    
    Supports multiple algorithms with hyperparameter tuning, cross-validation,
    and comprehensive evaluation metrics.
    """
    
    def __init__(self, random_state: int = 42):
        """
        Initialize model trainer.
        
        Args:
            random_state: Random seed for reproducibility
        """
        self.random_state = random_state
        self.models = {}
        self.best_params = {}
        self.cv_scores = {}
        self.feature_importance = {}
        
    def get_model_configs(self) -> Dict[str, Dict]:
        """
        Get model configurations with hyperparameter grids.
        
        Returns:
            Dictionary of model configurations
        """
        return {
            'logistic_regression': {
                'model': LogisticRegression(random_state=self.random_state, max_iter=1000),
                'param_grid': {
                    'C': [0.1, 1, 10, 100],
                    'penalty': ['l1', 'l2'],
                    'solver': ['liblinear', 'saga']
                }
            },
            'random_forest': {
                'model': RandomForestClassifier(random_state=self.random_state),
                'param_grid': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [5, 10, 15, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2']
                }
            },
            'xgboost': {
                'model': xgb.XGBClassifier(random_state=self.random_state, eval_metric='logloss'),
                'param_grid': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [3, 6, 9],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'subsample': [0.8, 0.9, 1.0],
                    'colsample_bytree': [0.8, 0.9, 1.0]
                }
            }
        }
    
    def train_single_model(self, X_train: pd.DataFrame, y_train: pd.Series,
                          model_name: str, use_grid_search: bool = True,
                          cv_folds: int = 5) -> Dict[str, Any]:
        """
        Train a single model with optional hyperparameter tuning.
        
        Args:
            X_train: Training features
            y_train: Training target
            model_name: Name of model to train
            use_grid_search: Whether to use hyperparameter tuning
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary with trained model and metrics
        """
        logger.info(f"Training {model_name} model...")
        
        model_configs = self.get_model_configs()
        if model_name not in model_configs:
            raise ValueError(f"Unknown model: {model_name}")
        
        config = model_configs[model_name]
        base_model = config['model']
        param_grid = config['param_grid']
        
        if use_grid_search and len(param_grid) > 0:
            # Hyperparameter tuning with GridSearchCV
            cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=self.random_state)
            
            grid_search = GridSearchCV(
                base_model, param_grid, 
                cv=cv, scoring='roc_auc', 
                n_jobs=-1, verbose=0
            )
            
            grid_search.fit(X_train, y_train)
            best_model = grid_search.best_estimator_
            best_params = grid_search.best_params_
            
            logger.info(f"Best parameters for {model_name}: {best_params}")
        else:
            # Train with default parameters
            best_model = base_model
            best_model.fit(X_train, y_train)
            best_params = {}
        
        # Cross-validation scores
        cv_scores = cross_val_score(best_model, X_train, y_train, 
                                   cv=cv_folds, scoring='roc_auc')
        
        # Store results
        self.models[model_name] = best_model
        self.best_params[model_name] = best_params
        self.cv_scores[model_name] = cv_scores
        
        # Feature importance (if available)
        if hasattr(best_model, 'feature_importances_'):
            self.feature_importance[model_name] = best_model.feature_importances_
        elif hasattr(best_model, 'coef_'):
            self.feature_importance[model_name] = abs(best_model.coef_[0])
        
        logger.info(f"{model_name} training complete. CV AUC: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
        
        return {
            'model': best_model,
            'best_params': best_params,
            'cv_scores': cv_scores,
            'cv_mean': cv_scores.mean(),
            'cv_std': cv_scores.std()
        }
    
    def train_all_models(self, X_train: pd.DataFrame, y_train: pd.Series,
                        use_grid_search: bool = True, cv_folds: int = 5) -> Dict[str, Any]:
        """
        Train all available models.
        
        Args:
            X_train: Training features
            y_train: Training target
            use_grid_search: Whether to use hyperparameter tuning
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary with all trained models and results
        """
        logger.info("Training all models...")
        
        results = {}
        model_names = list(self.get_model_configs().keys())
        
        for model_name in model_names:
            try:
                result = self.train_single_model(
                    X_train, y_train, model_name, use_grid_search, cv_folds
                )
                results[model_name] = result
            except Exception as e:
                logger.error(f"Error training {model_name}: {str(e)}")
                continue
        
        return results
    
    def create_ensemble_model(self, X_train: pd.DataFrame, y_train: pd.Series) -> Any:
        """
        Create ensemble model from trained individual models.
        
        Args:
            X_train: Training features
            y_train: Training target
            
        Returns:
            Trained ensemble model
        """
        if len(self.models) < 2:
            logger.warning("Need at least 2 trained models for ensemble")
            return None
        
        logger.info("Creating ensemble model...")
        
        # Create voting classifier with trained models
        estimators = [(name, model) for name, model in self.models.items()]
        
        ensemble = VotingClassifier(
            estimators=estimators,
            voting='soft'  # Use predict_proba for voting
        )
        
        ensemble.fit(X_train, y_train)
        self.models['ensemble'] = ensemble
        
        logger.info("Ensemble model created successfully")
        return ensemble
    
    def evaluate_model(self, model: Any, X_test: pd.DataFrame, y_test: pd.Series,
                      model_name: str = "") -> Dict[str, float]:
        """
        Comprehensive model evaluation.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test target
            model_name: Name for logging
            
        Returns:
            Dictionary with evaluation metrics
        """
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1_score': f1_score(y_test, y_pred),
            'roc_auc': roc_auc_score(y_test, y_pred_proba)
        }
        
        if model_name:
            logger.info(f"{model_name} Test Results:")
            for metric, value in metrics.items():
                logger.info(f"  {metric}: {value:.4f}")
        
        return metrics
    
    def evaluate_all_models(self, X_test: pd.DataFrame, y_test: pd.Series) -> pd.DataFrame:
        """
        Evaluate all trained models.
        
        Args:
            X_test: Test features
            y_test: Test target
            
        Returns:
            DataFrame with evaluation results
        """
        if not self.models:
            raise ValueError("No trained models found. Train models first.")
        
        logger.info("Evaluating all models...")
        
        results = []
        for model_name, model in self.models.items():
            metrics = self.evaluate_model(model, X_test, y_test, model_name)
            metrics['model'] = model_name
            results.append(metrics)
        
        results_df = pd.DataFrame(results)
        results_df = results_df.set_index('model')
        
        return results_df
    
    def plot_feature_importance(self, feature_names: List[str], 
                              model_name: str, top_n: int = 20) -> plt.Figure:
        """
        Plot feature importance for a specific model.
        
        Args:
            feature_names: List of feature names
            model_name: Name of model
            top_n: Number of top features to show
            
        Returns:
            Matplotlib figure
        """
        if model_name not in self.feature_importance:
            raise ValueError(f"No feature importance found for {model_name}")
        
        importance = self.feature_importance[model_name]
        
        # Create DataFrame and sort
        feat_imp = pd.DataFrame({
            'feature': feature_names,
            'importance': importance
        }).sort_values('importance', ascending=False).head(top_n)
        
        # Plot
        plt.figure(figsize=(10, 8))
        sns.barplot(data=feat_imp, x='importance', y='feature')
        plt.title(f'Top {top_n} Feature Importance - {model_name.title()}')
        plt.xlabel('Importance')
        plt.tight_layout()
        
        return plt.gcf()
    
    def plot_model_comparison(self, results_df: pd.DataFrame) -> plt.Figure:
        """
        Plot model comparison across different metrics.
        
        Args:
            results_df: DataFrame with model evaluation results
            
        Returns:
            Matplotlib figure
        """
        metrics = ['accuracy', 'precision', 'recall', 'f1_score', 'roc_auc']
        
        fig, axes = plt.subplots(1, len(metrics), figsize=(20, 4))
        
        for i, metric in enumerate(metrics):
            results_df[metric].plot(kind='bar', ax=axes[i])
            axes[i].set_title(f'{metric.replace("_", " ").title()}')
            axes[i].set_ylabel('Score')
            axes[i].tick_params(axis='x', rotation=45)
            axes[i].set_ylim(0, 1)
        
        plt.tight_layout()
        return fig
    
    def save_models(self, save_dir: str):
        """
        Save all trained models to disk.
        
        Args:
            save_dir: Directory to save models
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        for model_name, model in self.models.items():
            model_path = save_path / f"{model_name}_model.pkl"
            joblib.dump(model, model_path)
            logger.info(f"Saved {model_name} to {model_path}")
        
        # Save additional metadata
        metadata = {
            'best_params': self.best_params,
            'cv_scores': self.cv_scores,
            'feature_importance': self.feature_importance
        }
        metadata_path = save_path / "training_metadata.pkl"
        joblib.dump(metadata, metadata_path)
        logger.info(f"Saved training metadata to {metadata_path}")
    
    def load_models(self, save_dir: str):
        """
        Load trained models from disk.
        
        Args:
            save_dir: Directory containing saved models
        """
        save_path = Path(save_dir)
        
        # Load models
        for model_file in save_path.glob("*_model.pkl"):
            model_name = model_file.stem.replace("_model", "")
            model = joblib.load(model_file)
            self.models[model_name] = model
            logger.info(f"Loaded {model_name} from {model_file}")
        
        # Load metadata
        metadata_path = save_path / "training_metadata.pkl"
        if metadata_path.exists():
            metadata = joblib.load(metadata_path)
            self.best_params = metadata.get('best_params', {})
            self.cv_scores = metadata.get('cv_scores', {})
            self.feature_importance = metadata.get('feature_importance', {})
            logger.info("Loaded training metadata")


def train_churn_models(X_train: pd.DataFrame, y_train: pd.Series,
                      X_test: pd.DataFrame, y_test: pd.Series,
                      feature_names: List[str], dataset_name: str = "",
                      use_grid_search: bool = True) -> Dict[str, Any]:
    """
    Complete model training pipeline for churn prediction.
    
    Args:
        X_train, y_train: Training data
        X_test, y_test: Test data
        feature_names: List of feature names
        dataset_name: Name of dataset for logging
        use_grid_search: Whether to use hyperparameter tuning
        
    Returns:
        Dictionary with trained models and results
    """
    logger.info(f"Starting model training for {dataset_name} dataset")
    
    # Initialize trainer
    trainer = ChurnModelTrainer(random_state=42)
    
    # Train all models
    training_results = trainer.train_all_models(X_train, y_train, use_grid_search)
    
    # Create ensemble
    ensemble = trainer.create_ensemble_model(X_train, y_train)
    
    # Evaluate all models
    evaluation_results = trainer.evaluate_all_models(X_test, y_test)
    
    return {
        'trainer': trainer,
        'training_results': training_results,
        'evaluation_results': evaluation_results,
        'feature_names': feature_names
    }


if __name__ == "__main__":
    # Example usage - would normally load preprocessed data
    print("Customer Churn Model Training Module")
    print("Use this module to train and evaluate churn prediction models")
    print("\\nSupported models:")
    print("  - Logistic Regression")
    print("  - Random Forest")  
    print("  - XGBoost")
    print("  - Ensemble (Voting Classifier)")
    print("\\nExample usage:")
    print("  trainer = ChurnModelTrainer()")
    print("  results = trainer.train_all_models(X_train, y_train)")
    print("  evaluation = trainer.evaluate_all_models(X_test, y_test)")