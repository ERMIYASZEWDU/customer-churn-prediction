"""
Data downloading and loading utilities for Customer Churn Prediction project.

This module handles downloading datasets from various sources including Kaggle,
and provides utilities for loading and initial data validation.
"""

import os
import pandas as pd
import requests
from pathlib import Path
import zipfile
from typing import Tuple, Dict, Any
import logging

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Data directory paths
DATA_DIR = Path("data")
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"

# Dataset URLs and information
DATASETS = {
    'telco': {
        'name': 'Telco Customer Churn',
        'url': 'https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv',
        'filename': 'telco_churn.csv',
        'description': 'IBM Telco Customer Churn dataset with 21 features and 7043 customers'
    },
    'bank': {
        'name': 'Bank Customer Churn',
        'url': 'https://raw.githubusercontent.com/srees1988/predict-churn-py/main/data/BankChurners.csv',
        'filename': 'bank_churn.csv',
        'description': 'Bank customer churn dataset with demographic and transaction data'
    },
    'ecommerce': {
        'name': 'E-commerce Customer Churn',
        'url': 'https://raw.githubusercontent.com/ankitverma5859/eCommerce-Customer-Churn/main/E%20Commerce%20Dataset.csv',
        'filename': 'ecommerce_churn.csv',
        'description': 'E-commerce customer churn with behavioral and transaction features'
    }
}

def create_directories():
    """Create necessary directories if they don't exist."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Created data directories")

def download_dataset(dataset_key: str) -> bool:
    """
    Download a specific dataset.
    
    Args:
        dataset_key: Key identifying the dataset ('telco', 'bank', 'ecommerce')
        
    Returns:
        bool: True if successful, False otherwise
    """
    if dataset_key not in DATASETS:
        logger.error(f"Unknown dataset: {dataset_key}")
        return False
    
    dataset_info = DATASETS[dataset_key]
    filepath = RAW_DATA_DIR / dataset_info['filename']
    
    if filepath.exists():
        logger.info(f"Dataset {dataset_info['name']} already exists at {filepath}")
        return True
    
    try:
        logger.info(f"Downloading {dataset_info['name']}...")
        response = requests.get(dataset_info['url'])
        response.raise_for_status()
        
        with open(filepath, 'wb') as f:
            f.write(response.content)
        
        logger.info(f"Successfully downloaded {dataset_info['name']} to {filepath}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to download {dataset_info['name']}: {str(e)}")
        return False

def download_all_datasets():
    """Download all available datasets."""
    create_directories()
    
    success_count = 0
    for dataset_key in DATASETS.keys():
        if download_dataset(dataset_key):
            success_count += 1
    
    logger.info(f"Successfully downloaded {success_count}/{len(DATASETS)} datasets")
    return success_count == len(DATASETS)

def load_dataset(dataset_key: str) -> pd.DataFrame:
    """
    Load a dataset into a pandas DataFrame.
    
    Args:
        dataset_key: Key identifying the dataset
        
    Returns:
        pd.DataFrame: Loaded dataset
    """
    if dataset_key not in DATASETS:
        raise ValueError(f"Unknown dataset: {dataset_key}")
    
    dataset_info = DATASETS[dataset_key]
    filepath = RAW_DATA_DIR / dataset_info['filename']
    
    if not filepath.exists():
        logger.warning(f"Dataset {dataset_info['name']} not found. Downloading...")
        if not download_dataset(dataset_key):
            raise FileNotFoundError(f"Could not download dataset: {dataset_key}")
    
    try:
        df = pd.read_csv(filepath)
        logger.info(f"Loaded {dataset_info['name']}: {df.shape[0]} rows, {df.shape[1]} columns")
        return df
    except Exception as e:
        logger.error(f"Failed to load dataset {dataset_key}: {str(e)}")
        raise

def get_dataset_info() -> Dict[str, Any]:
    """Get information about all available datasets."""
    return DATASETS

def validate_dataset(df: pd.DataFrame, dataset_key: str) -> Dict[str, Any]:
    """
    Validate dataset and return basic statistics.
    
    Args:
        df: DataFrame to validate
        dataset_key: Dataset identifier
        
    Returns:
        dict: Validation results and basic statistics
    """
    validation_results = {
        'dataset': dataset_key,
        'shape': df.shape,
        'columns': list(df.columns),
        'missing_values': df.isnull().sum().sum(),
        'missing_percentage': (df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100,
        'data_types': df.dtypes.value_counts().to_dict(),
        'memory_usage': f"{df.memory_usage(deep=True).sum() / 1024**2:.2f} MB"
    }
    
    # Check for target column variations
    possible_target_columns = ['Churn', 'churn', 'Exited', 'exited', 'Churned', 'churned']
    target_column = None
    for col in possible_target_columns:
        if col in df.columns:
            target_column = col
            break
    
    if target_column:
        validation_results['target_column'] = target_column
        validation_results['target_distribution'] = df[target_column].value_counts().to_dict()
        validation_results['churn_rate'] = df[target_column].mean() if df[target_column].dtype in ['int64', 'float64'] else None
    else:
        validation_results['target_column'] = None
        validation_results['warning'] = "No standard churn target column found"
    
    return validation_results

if __name__ == "__main__":
    # Download all datasets
    print("=== Customer Churn Prediction - Data Download ===\n")
    
    success = download_all_datasets()
    
    if success:
        print("\n=== Dataset Information ===")
        for key, info in DATASETS.items():
            print(f"\n{info['name']}:")
            print(f"  Description: {info['description']}")
            print(f"  File: {info['filename']}")
            
            try:
                df = load_dataset(key)
                validation = validate_dataset(df, key)
                
                print(f"  Shape: {validation['shape']}")
                print(f"  Missing values: {validation['missing_values']} ({validation['missing_percentage']:.2f}%)")
                if validation['target_column']:
                    print(f"  Target column: {validation['target_column']}")
                    if validation['churn_rate'] is not None:
                        print(f"  Churn rate: {validation['churn_rate']:.2%}")
                
            except Exception as e:
                print(f"  Error loading dataset: {str(e)}")
    
    print(f"\n=== Download {'Complete' if success else 'Failed'} ===")