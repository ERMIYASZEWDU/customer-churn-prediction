"""
Data preprocessing pipeline for Customer Churn Prediction.

This module provides comprehensive preprocessing utilities for telco, bank, 
and e-commerce customer churn datasets including feature encoding, scaling,
and feature engineering.
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from typing import Dict, Tuple, List, Optional, Any
import logging
import joblib
from pathlib import Path

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ChurnDataPreprocessor:
    """
    Comprehensive preprocessing pipeline for customer churn datasets.
    
    Handles multiple dataset types (telco, bank, ecommerce) with automatic
    feature detection, encoding, scaling, and feature engineering.
    """
    
    def __init__(self, dataset_type: str):
        """
        Initialize preprocessor for specific dataset type.
        
        Args:
            dataset_type: One of 'telco', 'bank', 'ecommerce'
        """
        if dataset_type not in ['telco', 'bank', 'ecommerce']:
            raise ValueError("dataset_type must be one of: 'telco', 'bank', 'ecommerce'")
        
        self.dataset_type = dataset_type
        self.scalers = {}
        self.encoders = {}
        self.feature_names = []
        self.target_column = self._get_target_column()
        self.is_fitted = False
        
    def _get_target_column(self) -> str:
        """Get target column name for dataset type."""
        target_mapping = {
            'telco': 'Churn',
            'bank': 'Attrition_Flag', 
            'ecommerce': 'Churn'
        }
        return target_mapping[self.dataset_type]
    
    def _get_id_column(self) -> str:
        """Get ID column name for dataset type."""
        id_mapping = {
            'telco': 'customerID',
            'bank': 'CLIENTNUM',
            'ecommerce': 'CustomerID'
        }
        return id_mapping[self.dataset_type]
    
    def _identify_feature_types(self, df: pd.DataFrame) -> Dict[str, List[str]]:
        """
        Automatically identify numerical and categorical features.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Dictionary with 'numerical' and 'categorical' feature lists
        """
        # Exclude target and ID columns
        exclude_cols = {self.target_column, self._get_id_column()}
        available_cols = [col for col in df.columns if col not in exclude_cols]
        
        numerical_features = []
        categorical_features = []
        
        for col in available_cols:
            if df[col].dtype in ['int64', 'float64']:
                # Check if it's actually categorical (like binary 0/1)
                unique_vals = df[col].nunique()
                if unique_vals <= 10 and df[col].dtype == 'int64':
                    categorical_features.append(col)
                else:
                    numerical_features.append(col)
            else:
                categorical_features.append(col)
        
        return {
            'numerical': numerical_features,
            'categorical': categorical_features
        }
    
    def _create_features_telco(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create domain-specific features for telco dataset."""
        df = df.copy()
        
        # Tenure-based features
        df['tenure_group'] = pd.cut(df['tenure'], 
                                   bins=[0, 12, 24, 48, 72], 
                                   labels=['0-1 year', '1-2 years', '2-4 years', '4+ years'])
        
        # Service count features
        service_cols = ['PhoneService', 'MultipleLines', 'InternetService', 
                       'OnlineSecurity', 'OnlineBackup', 'DeviceProtection',
                       'TechSupport', 'StreamingTV', 'StreamingMovies']
        
        df['total_services'] = 0
        for col in service_cols:
            if col in df.columns:
                df['total_services'] += (df[col] == 'Yes').astype(int)
        
        # Monthly charges per service
        df['charges_per_service'] = df['MonthlyCharges'] / (df['total_services'] + 1)
        
        # Contract and payment features
        df['is_month_to_month'] = (df['Contract'] == 'Month-to-month').astype(int)
        df['automatic_payment'] = df['PaymentMethod'].str.contains('automatic').astype(int)
        
        # Customer value features
        df['avg_monthly_charges'] = df['TotalCharges'] / (df['tenure'] + 1)
        df['charges_ratio'] = df['MonthlyCharges'] / df['avg_monthly_charges'].replace(0, 1)
        
        return df
    
    def _create_features_bank(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create domain-specific features for bank dataset."""
        df = df.copy()
        
        # Credit utilization features
        df['credit_utilization_category'] = pd.cut(df['Avg_Utilization_Ratio'],
                                                  bins=[0, 0.1, 0.3, 0.7, 1.0],
                                                  labels=['Low', 'Medium', 'High', 'Very High'])
        
        # Transaction behavior features
        df['avg_transaction_amount'] = df['Total_Trans_Amt'] / (df['Total_Trans_Ct'] + 1)
        df['transaction_frequency_monthly'] = df['Total_Trans_Ct'] / 12
        
        # Customer engagement features
        df['months_per_product'] = df['Months_on_book'] / (df['Total_Relationship_Count'] + 1)
        df['contact_rate'] = df['Contacts_Count_12_mon'] / 12
        
        # Age and tenure features
        df['age_group'] = pd.cut(df['Customer_Age'],
                               bins=[0, 35, 50, 65, 100],
                               labels=['Young', 'Middle', 'Senior', 'Elder'])
        
        # Income and credit features
        df['credit_to_income_proxy'] = df['Credit_Limit'] / 50000  # Approximate income proxy
        
        return df
    
    def _create_features_ecommerce(self, df: pd.DataFrame) -> pd.DataFrame:
        """Create domain-specific features for e-commerce dataset."""
        df = df.copy()
        
        # Engagement features
        df['engagement_score'] = (
            df['LoginFrequency'] * 0.3 + 
            df['TimeSpentOnApp'] * 0.4 + 
            df['TransactionFrequency'] * 0.3
        )
        
        # Customer lifecycle features
        df['days_per_order'] = df['DaySinceLastOrder'] / (df['NumberOfOrders'] + 1)
        df['avg_order_value'] = df['OrderAmountHikeFromlastYear'] / (df['OrderCount'] + 1)
        
        # Satisfaction and complaint features
        df['satisfaction_group'] = pd.cut(df['SatisfactionScore'],
                                        bins=[0, 2, 3, 4, 5],
                                        labels=['Poor', 'Fair', 'Good', 'Excellent'])
        
        # Loyalty features
        df['tenure_months_group'] = pd.cut(df['Tenure'],
                                         bins=[0, 6, 12, 24, 61],
                                         labels=['New', 'Recent', 'Established', 'Loyal'])
        
        # Value features
        df['points_per_month'] = df['PointsInWallet'] / (df['Tenure'] + 1)
        df['cashback_ratio'] = df['CashbackAmount'] / (df['PointsInWallet'] + 1)
        
        return df
    
    def engineer_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Apply dataset-specific feature engineering.
        
        Args:
            df: Input DataFrame
            
        Returns:
            DataFrame with engineered features
        """
        if self.dataset_type == 'telco':
            return self._create_features_telco(df)
        elif self.dataset_type == 'bank':
            return self._create_features_bank(df)
        elif self.dataset_type == 'ecommerce':
            return self._create_features_ecommerce(df)
        else:
            return df
    
    def encode_categorical_features(self, df: pd.DataFrame, 
                                  categorical_features: List[str],
                                  method: str = 'onehot') -> pd.DataFrame:
        """
        Encode categorical features using specified method.
        
        Args:
            df: Input DataFrame
            categorical_features: List of categorical columns
            method: 'onehot' or 'label'
            
        Returns:
            DataFrame with encoded features
        """
        df_encoded = df.copy()
        
        for col in categorical_features:
            if col not in df_encoded.columns:
                continue
                
            if method == 'onehot':
                if not self.is_fitted:
                    # Fit encoder
                    encoder = OneHotEncoder(sparse_output=False, drop='first', handle_unknown='ignore')
                    encoded_data = encoder.fit_transform(df_encoded[[col]])
                    self.encoders[col] = encoder
                    
                    # Create feature names
                    feature_names = [f"{col}_{cat}" for cat in encoder.categories_[0][1:]]
                else:
                    # Transform using fitted encoder
                    encoder = self.encoders[col]
                    encoded_data = encoder.transform(df_encoded[[col]])
                    feature_names = [f"{col}_{cat}" for cat in encoder.categories_[0][1:]]
                
                # Add encoded columns
                encoded_df = pd.DataFrame(encoded_data, columns=feature_names, index=df_encoded.index)
                df_encoded = pd.concat([df_encoded, encoded_df], axis=1)
                
            elif method == 'label':
                if not self.is_fitted:
                    encoder = LabelEncoder()
                    df_encoded[col] = encoder.fit_transform(df_encoded[col])
                    self.encoders[col] = encoder
                else:
                    encoder = self.encoders[col]
                    # Handle unknown categories
                    mask = df_encoded[col].isin(encoder.classes_)
                    df_encoded.loc[mask, col] = encoder.transform(df_encoded.loc[mask, col])
                    df_encoded.loc[~mask, col] = -1  # Unknown category
            
            # Remove original categorical column for onehot
            if method == 'onehot':
                df_encoded.drop(col, axis=1, inplace=True)
        
        return df_encoded
    
    def scale_numerical_features(self, df: pd.DataFrame, 
                               numerical_features: List[str]) -> pd.DataFrame:
        """
        Scale numerical features using StandardScaler.
        
        Args:
            df: Input DataFrame
            numerical_features: List of numerical columns
            
        Returns:
            DataFrame with scaled features
        """
        df_scaled = df.copy()
        
        for col in numerical_features:
            if col not in df_scaled.columns:
                continue
                
            if not self.is_fitted:
                scaler = StandardScaler()
                df_scaled[col] = scaler.fit_transform(df_scaled[[col]])
                self.scalers[col] = scaler
            else:
                scaler = self.scalers[col]
                df_scaled[col] = scaler.transform(df_scaled[[col]])
        
        return df_scaled
    
    def fit_transform(self, df: pd.DataFrame, 
                     encoding_method: str = 'onehot') -> Tuple[pd.DataFrame, pd.Series]:
        """
        Fit preprocessor and transform data.
        
        Args:
            df: Input DataFrame
            encoding_method: 'onehot' or 'label'
            
        Returns:
            Tuple of (processed_features, target)
        """
        logger.info(f"Fitting preprocessor for {self.dataset_type} dataset")
        
        # Engineer features first
        df_engineered = self.engineer_features(df)
        
        # Identify feature types
        feature_types = self._identify_feature_types(df_engineered)
        
        # Separate features and target
        X = df_engineered.drop([self.target_column, self._get_id_column()], 
                              axis=1, errors='ignore')
        y = df_engineered[self.target_column]
        
        # Handle missing values
        if X.isnull().sum().sum() > 0:
            logger.warning("Missing values detected, applying imputation")
            # Numerical imputation
            num_cols = [col for col in feature_types['numerical'] if col in X.columns]
            if num_cols:
                num_imputer = SimpleImputer(strategy='median')
                X[num_cols] = num_imputer.fit_transform(X[num_cols])
                self.encoders['num_imputer'] = num_imputer
            
            # Categorical imputation
            cat_cols = [col for col in feature_types['categorical'] if col in X.columns]
            if cat_cols:
                cat_imputer = SimpleImputer(strategy='most_frequent')
                X[cat_cols] = cat_imputer.fit_transform(X[cat_cols])
                self.encoders['cat_imputer'] = cat_imputer
        
        # Encode categorical features
        X = self.encode_categorical_features(X, feature_types['categorical'], encoding_method)
        
        # Scale numerical features
        X = self.scale_numerical_features(X, feature_types['numerical'])
        
        # Store feature names
        self.feature_names = list(X.columns)
        self.is_fitted = True
        
        logger.info(f"Preprocessing complete. Features: {len(self.feature_names)}")
        return X, y
    
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Transform new data using fitted preprocessor.
        
        Args:
            df: Input DataFrame
            
        Returns:
            Processed features
        """
        if not self.is_fitted:
            raise ValueError("Preprocessor must be fitted before transform")
        
        # Engineer features
        df_engineered = self.engineer_features(df)
        
        # Identify feature types
        feature_types = self._identify_feature_types(df_engineered)
        
        # Separate features
        X = df_engineered.drop([self.target_column, self._get_id_column()], 
                              axis=1, errors='ignore')
        
        # Handle missing values with fitted imputers
        if 'num_imputer' in self.encoders:
            num_cols = [col for col in feature_types['numerical'] if col in X.columns]
            if num_cols:
                X[num_cols] = self.encoders['num_imputer'].transform(X[num_cols])
        
        if 'cat_imputer' in self.encoders:
            cat_cols = [col for col in feature_types['categorical'] if col in X.columns]
            if cat_cols:
                X[cat_cols] = self.encoders['cat_imputer'].transform(X[cat_cols])
        
        # Apply transformations
        X = self.encode_categorical_features(X, feature_types['categorical'])
        X = self.scale_numerical_features(X, feature_types['numerical'])
        
        # Ensure consistent feature ordering
        X = X.reindex(columns=self.feature_names, fill_value=0)
        
        return X
    
    def save_preprocessor(self, filepath: str):
        """Save fitted preprocessor to disk."""
        if not self.is_fitted:
            raise ValueError("Cannot save unfitted preprocessor")
        
        preprocessor_data = {
            'dataset_type': self.dataset_type,
            'scalers': self.scalers,
            'encoders': self.encoders,
            'feature_names': self.feature_names,
            'target_column': self.target_column
        }
        
        joblib.dump(preprocessor_data, filepath)
        logger.info(f"Preprocessor saved to {filepath}")
    
    @classmethod
    def load_preprocessor(cls, filepath: str):
        """Load fitted preprocessor from disk."""
        preprocessor_data = joblib.load(filepath)
        
        preprocessor = cls(preprocessor_data['dataset_type'])
        preprocessor.scalers = preprocessor_data['scalers']
        preprocessor.encoders = preprocessor_data['encoders']
        preprocessor.feature_names = preprocessor_data['feature_names']
        preprocessor.target_column = preprocessor_data['target_column']
        preprocessor.is_fitted = True
        
        logger.info(f"Preprocessor loaded from {filepath}")
        return preprocessor


def prepare_dataset_for_modeling(dataset_path: str, dataset_type: str, 
                                test_size: float = 0.2, random_state: int = 42,
                                encoding_method: str = 'onehot') -> Dict[str, Any]:
    """
    Complete preprocessing pipeline for a dataset.
    
    Args:
        dataset_path: Path to CSV file
        dataset_type: 'telco', 'bank', or 'ecommerce'
        test_size: Fraction for test split
        random_state: Random seed
        encoding_method: 'onehot' or 'label'
        
    Returns:
        Dictionary with train/test splits and preprocessor
    """
    logger.info(f"Preparing {dataset_type} dataset from {dataset_path}")
    
    # Load data
    df = pd.read_csv(dataset_path)
    logger.info(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Initialize and fit preprocessor
    preprocessor = ChurnDataPreprocessor(dataset_type)
    X, y = preprocessor.fit_transform(df, encoding_method)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )
    
    logger.info(f"Train set: {X_train.shape[0]} samples")
    logger.info(f"Test set: {X_test.shape[0]} samples")
    logger.info(f"Features: {X_train.shape[1]}")
    
    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'preprocessor': preprocessor,
        'feature_names': preprocessor.feature_names
    }


def create_preprocessing_report(dataset_path: str, dataset_type: str) -> pd.DataFrame:
    """
    Generate preprocessing report for a dataset.
    
    Args:
        dataset_path: Path to CSV file
        dataset_type: Dataset type
        
    Returns:
        DataFrame with preprocessing statistics
    """
    # Load original data
    df_original = pd.read_csv(dataset_path)
    
    # Process data
    preprocessor = ChurnDataPreprocessor(dataset_type)
    df_engineered = preprocessor.engineer_features(df_original)
    X, y = preprocessor.fit_transform(df_original)
    
    # Generate report
    report_data = []
    
    # Original dataset stats
    report_data.append({
        'Metric': 'Original Features',
        'Value': len(df_original.columns) - 1,  # Exclude target
        'Description': 'Number of features in raw dataset'
    })
    
    report_data.append({
        'Metric': 'Engineered Features',
        'Value': len(df_engineered.columns) - len(df_original.columns),
        'Description': 'Number of new features created'
    })
    
    report_data.append({
        'Metric': 'Final Features',
        'Value': len(X.columns),
        'Description': 'Total features after preprocessing'
    })
    
    report_data.append({
        'Metric': 'Missing Values (Original)',
        'Value': df_original.isnull().sum().sum(),
        'Description': 'Missing values in raw dataset'
    })
    
    report_data.append({
        'Metric': 'Missing Values (Processed)',
        'Value': X.isnull().sum().sum(),
        'Description': 'Missing values after preprocessing'
    })
    
    # Feature types
    feature_types = preprocessor._identify_feature_types(df_engineered)
    report_data.append({
        'Metric': 'Numerical Features',
        'Value': len(feature_types['numerical']),
        'Description': 'Count of numerical features'
    })
    
    report_data.append({
        'Metric': 'Categorical Features',
        'Value': len(feature_types['categorical']),
        'Description': 'Count of categorical features'
    })
    
    # Class distribution
    class_dist = y.value_counts(normalize=True)
    report_data.append({
        'Metric': 'Class Balance',
        'Value': f"{class_dist.iloc[1]:.1%} churn",
        'Description': 'Target class distribution'
    })
    
    return pd.DataFrame(report_data)


if __name__ == "__main__":
    # Example usage for all datasets
    datasets = {
        'telco': 'data/raw/telco_churn.csv',
        'bank': 'data/raw/bank_churn.csv', 
        'ecommerce': 'data/raw/ecommerce_churn.csv'
    }
    
    print("=== Customer Churn Preprocessing Pipeline ===\n")
    
    for dataset_type, filepath in datasets.items():
        print(f"\n--- {dataset_type.upper()} DATASET ---")
        
        try:
            # Generate preprocessing report
            report = create_preprocessing_report(filepath, dataset_type)
            print(report.to_string(index=False))
            
            # Prepare dataset for modeling
            data_splits = prepare_dataset_for_modeling(filepath, dataset_type)
            
            print(f"\n✓ Preprocessing complete for {dataset_type}")
            print(f"  Features: {len(data_splits['feature_names'])}")
            print(f"  Train samples: {len(data_splits['X_train'])}")
            print(f"  Test samples: {len(data_splits['X_test'])}")
            
        except Exception as e:
            print(f"✗ Error processing {dataset_type}: {str(e)}")
    
    print(f"\n{'='*50}")
    print("Preprocessing pipeline ready for model development!")