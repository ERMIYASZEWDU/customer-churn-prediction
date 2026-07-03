"""
Create sample customer churn datasets for demonstration purposes.

This module generates realistic sample datasets that mimic the structure and 
characteristics of real customer churn data from telecom, banking, and e-commerce domains.
"""

import pandas as pd
import numpy as np
from pathlib import Path
import logging
from datetime import datetime, timedelta
from typing import Dict, Any

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Data directory paths
DATA_DIR = Path("data")
RAW_DATA_DIR = DATA_DIR / "raw"

def create_directories():
    """Create necessary directories if they don't exist."""
    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    logger.info("Created data directories")

def create_telco_sample_data(n_samples: int = 5000) -> pd.DataFrame:
    """
    Create sample telecom customer churn dataset.
    
    Args:
        n_samples: Number of samples to generate
        
    Returns:
        pd.DataFrame: Sample telecom churn dataset
    """
    np.random.seed(42)
    
    # Customer demographics
    gender = np.random.choice(['Male', 'Female'], n_samples)
    senior_citizen = np.random.choice([0, 1], n_samples, p=[0.85, 0.15])
    partner = np.random.choice(['Yes', 'No'], n_samples, p=[0.52, 0.48])
    dependents = np.random.choice(['Yes', 'No'], n_samples, p=[0.30, 0.70])
    
    # Account information
    tenure = np.random.exponential(24, n_samples).astype(int)
    tenure = np.clip(tenure, 0, 72)
    
    # Services
    phone_service = np.random.choice(['Yes', 'No'], n_samples, p=[0.90, 0.10])
    multiple_lines = np.where(
        phone_service == 'No', 
        'No phone service',
        np.random.choice(['Yes', 'No'], n_samples, p=[0.42, 0.58])
    )
    
    internet_service = np.random.choice(['DSL', 'Fiber optic', 'No'], n_samples, p=[0.34, 0.44, 0.22])
    
    online_security = np.where(
        internet_service == 'No',
        'No internet service',
        np.random.choice(['Yes', 'No'], n_samples, p=[0.35, 0.65])
    )
    
    online_backup = np.where(
        internet_service == 'No',
        'No internet service',
        np.random.choice(['Yes', 'No'], n_samples, p=[0.36, 0.64])
    )
    
    device_protection = np.where(
        internet_service == 'No',
        'No internet service',
        np.random.choice(['Yes', 'No'], n_samples, p=[0.35, 0.65])
    )
    
    tech_support = np.where(
        internet_service == 'No',
        'No internet service',
        np.random.choice(['Yes', 'No'], n_samples, p=[0.35, 0.65])
    )
    
    streaming_tv = np.where(
        internet_service == 'No',
        'No internet service',
        np.random.choice(['Yes', 'No'], n_samples, p=[0.40, 0.60])
    )
    
    streaming_movies = np.where(
        internet_service == 'No',
        'No internet service',
        np.random.choice(['Yes', 'No'], n_samples, p=[0.39, 0.61])
    )
    
    # Contract and payment
    contract = np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.55, 0.21, 0.24])
    paperless_billing = np.random.choice(['Yes', 'No'], n_samples, p=[0.59, 0.41])
    payment_method = np.random.choice([
        'Electronic check', 'Mailed check', 'Bank transfer (automatic)', 'Credit card (automatic)'
    ], n_samples, p=[0.34, 0.19, 0.22, 0.25])
    
    # Monthly charges (influenced by services)
    base_charge = 20
    service_charges = (
        (phone_service == 'Yes') * 10 +
        (multiple_lines == 'Yes') * 15 +
        (internet_service == 'DSL') * 25 +
        (internet_service == 'Fiber optic') * 50 +
        (online_security == 'Yes') * 5 +
        (online_backup == 'Yes') * 5 +
        (device_protection == 'Yes') * 5 +
        (tech_support == 'Yes') * 5 +
        (streaming_tv == 'Yes') * 10 +
        (streaming_movies == 'Yes') * 10
    )
    monthly_charges = base_charge + service_charges + np.random.normal(0, 5, n_samples)
    monthly_charges = np.clip(monthly_charges, 18.25, 118.75)
    
    # Total charges
    total_charges = monthly_charges * tenure + np.random.normal(0, 100, n_samples)
    total_charges = np.maximum(total_charges, 0)
    
    # Churn (influenced by various factors)
    churn_prob = (
        0.05 +  # base rate
        (contract == 'Month-to-month') * 0.30 +
        (senior_citizen == 1) * 0.10 +
        (tenure < 12) * 0.25 +
        (payment_method == 'Electronic check') * 0.15 +
        (monthly_charges > 80) * 0.10 +
        (internet_service == 'Fiber optic') * 0.05 -
        (partner == 'Yes') * 0.05 -
        (dependents == 'Yes') * 0.05 -
        (online_security == 'Yes') * 0.08 -
        (tech_support == 'Yes') * 0.08
    )
    churn_prob = np.clip(churn_prob, 0.01, 0.8)
    churn = np.random.binomial(1, churn_prob, n_samples)
    
    # Create DataFrame
    df = pd.DataFrame({
        'customerID': [f'CUST_{i:05d}' for i in range(1, n_samples + 1)],
        'gender': gender,
        'SeniorCitizen': senior_citizen,
        'Partner': partner,
        'Dependents': dependents,
        'tenure': tenure,
        'PhoneService': phone_service,
        'MultipleLines': multiple_lines,
        'InternetService': internet_service,
        'OnlineSecurity': online_security,
        'OnlineBackup': online_backup,
        'DeviceProtection': device_protection,
        'TechSupport': tech_support,
        'StreamingTV': streaming_tv,
        'StreamingMovies': streaming_movies,
        'Contract': contract,
        'PaperlessBilling': paperless_billing,
        'PaymentMethod': payment_method,
        'MonthlyCharges': np.round(monthly_charges, 2),
        'TotalCharges': np.round(total_charges, 2),
        'Churn': churn
    })
    
    logger.info(f"Created Telco sample dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    logger.info(f"Churn rate: {df['Churn'].mean():.2%}")
    
    return df

def create_bank_sample_data(n_samples: int = 4000) -> pd.DataFrame:
    """
    Create sample bank customer churn dataset.
    
    Args:
        n_samples: Number of samples to generate
        
    Returns:
        pd.DataFrame: Sample bank churn dataset
    """
    np.random.seed(123)
    
    # Customer demographics
    customer_age = np.random.normal(39, 10, n_samples).astype(int)
    customer_age = np.clip(customer_age, 18, 92)
    
    gender = np.random.choice(['M', 'F'], n_samples)
    dependent_count = np.random.poisson(1, n_samples)
    dependent_count = np.clip(dependent_count, 0, 5)
    
    education_level = np.random.choice([
        'Uneducated', 'High School', 'College', 'Graduate', 'Post-Graduate', 'Doctorate'
    ], n_samples, p=[0.10, 0.25, 0.25, 0.20, 0.15, 0.05])
    
    marital_status = np.random.choice(['Married', 'Single', 'Divorced'], n_samples, p=[0.60, 0.30, 0.10])
    
    income_category = np.random.choice([
        'Less than $40K', '$40K - $60K', '$60K - $80K', '$80K - $120K', '$120K +'
    ], n_samples, p=[0.30, 0.25, 0.20, 0.15, 0.10])
    
    # Account information
    months_on_book = np.random.exponential(36, n_samples).astype(int)
    months_on_book = np.clip(months_on_book, 13, 56)
    
    total_relationship_count = np.random.poisson(4, n_samples)
    total_relationship_count = np.clip(total_relationship_count, 1, 6)
    
    months_inactive_12_mon = np.random.poisson(2, n_samples)
    months_inactive_12_mon = np.clip(months_inactive_12_mon, 0, 6)
    
    contacts_count_12_mon = np.random.poisson(2.5, n_samples)
    contacts_count_12_mon = np.clip(contacts_count_12_mon, 0, 6)
    
    # Financial metrics
    credit_limit = np.random.lognormal(9.5, 0.5, n_samples)
    credit_limit = np.round(credit_limit, 2)
    
    total_revolving_bal = credit_limit * np.random.beta(0.3, 1.2, n_samples)
    total_revolving_bal = np.round(total_revolving_bal, 2)
    
    avg_open_to_buy = credit_limit - total_revolving_bal
    
    total_amt_chng_q4_q1 = np.random.normal(0.76, 0.4, n_samples)
    total_amt_chng_q4_q1 = np.round(total_amt_chng_q4_q1, 3)
    
    total_trans_amt = np.random.lognormal(8.5, 0.6, n_samples).astype(int)
    total_trans_ct = np.random.poisson(65, n_samples)
    total_trans_ct = np.clip(total_trans_ct, 10, 139)
    
    total_ct_chng_q4_q1 = np.random.normal(0.7, 0.4, n_samples)
    total_ct_chng_q4_q1 = np.round(total_ct_chng_q4_q1, 3)
    
    avg_utilization_ratio = total_revolving_bal / credit_limit
    avg_utilization_ratio = np.clip(avg_utilization_ratio, 0, 1)
    avg_utilization_ratio = np.round(avg_utilization_ratio, 3)
    
    # Card category
    card_category = np.random.choice(['Blue', 'Silver', 'Gold', 'Platinum'], n_samples, p=[0.70, 0.18, 0.09, 0.03])
    
    # Churn (influenced by various factors)
    churn_prob = (
        0.10 +  # base rate
        (months_inactive_12_mon > 3) * 0.25 +
        (contacts_count_12_mon < 2) * 0.15 +
        (total_relationship_count < 3) * 0.10 +
        (avg_utilization_ratio < 0.1) * 0.20 +
        (total_trans_ct < 40) * 0.15 +
        (customer_age > 50) * 0.05 -
        (total_relationship_count > 4) * 0.08 -
        (months_on_book > 36) * 0.05
    )
    churn_prob = np.clip(churn_prob, 0.05, 0.6)
    attrition_flag = np.random.binomial(1, churn_prob, n_samples)
    
    # Create DataFrame
    df = pd.DataFrame({
        'CLIENTNUM': [f'CLIENT_{i:06d}' for i in range(1, n_samples + 1)],
        'Customer_Age': customer_age,
        'Gender': gender,
        'Dependent_count': dependent_count,
        'Education_Level': education_level,
        'Marital_Status': marital_status,
        'Income_Category': income_category,
        'Card_Category': card_category,
        'Months_on_book': months_on_book,
        'Total_Relationship_Count': total_relationship_count,
        'Months_Inactive_12_mon': months_inactive_12_mon,
        'Contacts_Count_12_mon': contacts_count_12_mon,
        'Credit_Limit': credit_limit,
        'Total_Revolving_Bal': total_revolving_bal,
        'Avg_Open_To_Buy': avg_open_to_buy,
        'Total_Amt_Chng_Q4_Q1': total_amt_chng_q4_q1,
        'Total_Trans_Amt': total_trans_amt,
        'Total_Trans_Ct': total_trans_ct,
        'Total_Ct_Chng_Q4_Q1': total_ct_chng_q4_q1,
        'Avg_Utilization_Ratio': avg_utilization_ratio,
        'Attrition_Flag': attrition_flag
    })
    
    logger.info(f"Created Bank sample dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    logger.info(f"Churn rate: {df['Attrition_Flag'].mean():.2%}")
    
    return df

def create_ecommerce_sample_data(n_samples: int = 3500) -> pd.DataFrame:
    """
    Create sample e-commerce customer churn dataset.
    
    Args:
        n_samples: Number of samples to generate
        
    Returns:
        pd.DataFrame: Sample e-commerce churn dataset
    """
    np.random.seed(456)
    
    # Customer demographics
    customer_age = np.random.normal(35, 12, n_samples).astype(int)
    customer_age = np.clip(customer_age, 16, 70)
    
    gender = np.random.choice(['Male', 'Female'], n_samples)
    
    # Geographic
    city_tier = np.random.choice([1, 2, 3], n_samples, p=[0.25, 0.45, 0.30])
    
    # Account information
    tenure = np.random.exponential(18, n_samples).astype(int)
    tenure = np.clip(tenure, 0, 61)
    
    # Behavioral metrics
    login_frequency = np.random.poisson(15, n_samples)
    login_frequency = np.clip(login_frequency, 0, 73)
    
    time_spent_on_app = np.random.exponential(3, n_samples)
    time_spent_on_app = np.round(time_spent_on_app, 1)
    
    transaction_frequency = np.random.poisson(8, n_samples)
    transaction_frequency = np.clip(transaction_frequency, 0, 50)
    
    points_in_wallet = np.random.exponential(1500, n_samples)
    points_in_wallet = np.round(points_in_wallet, 2)
    
    used_special_discount = np.random.choice([0, 1], n_samples, p=[0.40, 0.60])
    offer_application_preference = np.random.choice([0, 1], n_samples, p=[0.35, 0.65])
    past_complaint = np.random.choice([0, 1], n_samples, p=[0.75, 0.25])
    
    # Satisfaction and feedback
    satisfaction_score = np.random.choice([1, 2, 3, 4, 5], n_samples, p=[0.05, 0.10, 0.25, 0.40, 0.20])
    feedback = np.random.choice([
        'Poor Website', 'Poor Customer Service', 'Too many ads', 'Poor Product Quality',
        'No reason specified', 'Products always in Stock', 'Reasonable Price', 'Quality Customer care'
    ], n_samples)
    
    # Order metrics
    number_of_orders = np.random.poisson(5, n_samples)
    number_of_orders = np.clip(number_of_orders, 1, 25)
    
    order_amount_hike_from_last_year = np.random.normal(15, 8, n_samples)
    order_amount_hike_from_last_year = np.round(order_amount_hike_from_last_year, 2)
    
    coupon_used = np.random.poisson(3, n_samples)
    coupon_used = np.clip(coupon_used, 0, 16)
    
    order_count = np.random.poisson(7, n_samples)
    order_count = np.clip(order_count, 1, 30)
    
    days_since_last_order = np.random.exponential(10, n_samples).astype(int)
    days_since_last_order = np.clip(days_since_last_order, 0, 46)
    
    # Cashback
    cashback_amount = points_in_wallet * 0.1 * np.random.uniform(0.5, 1.5, n_samples)
    cashback_amount = np.round(cashback_amount, 2)
    
    # Churn (influenced by various factors)
    churn_prob = (
        0.08 +  # base rate
        (satisfaction_score <= 2) * 0.40 +
        (past_complaint == 1) * 0.25 +
        (days_since_last_order > 20) * 0.30 +
        (tenure < 6) * 0.20 +
        (login_frequency < 5) * 0.15 +
        (transaction_frequency < 3) * 0.20 -
        (used_special_discount == 1) * 0.10 -
        (satisfaction_score >= 4) * 0.15 -
        (order_count > 10) * 0.08
    )
    churn_prob = np.clip(churn_prob, 0.02, 0.7)
    churn = np.random.binomial(1, churn_prob, n_samples)
    
    # Create DataFrame
    df = pd.DataFrame({
        'CustomerID': [f'EC_{i:05d}' for i in range(1, n_samples + 1)],
        'Age': customer_age,
        'Gender': gender,
        'CityTier': city_tier,
        'Tenure': tenure,
        'LoginFrequency': login_frequency,
        'TimeSpentOnApp': time_spent_on_app,
        'TransactionFrequency': transaction_frequency,
        'PointsInWallet': points_in_wallet,
        'UsedSpecialDiscount': used_special_discount,
        'OfferApplicationPreference': offer_application_preference,
        'PastComplaint': past_complaint,
        'SatisfactionScore': satisfaction_score,
        'Feedback': feedback,
        'NumberOfOrders': number_of_orders,
        'OrderAmountHikeFromlastYear': order_amount_hike_from_last_year,
        'CouponUsed': coupon_used,
        'OrderCount': order_count,
        'DaySinceLastOrder': days_since_last_order,
        'CashbackAmount': cashback_amount,
        'Churn': churn
    })
    
    logger.info(f"Created E-commerce sample dataset: {df.shape[0]} rows, {df.shape[1]} columns")
    logger.info(f"Churn rate: {df['Churn'].mean():.2%}")
    
    return df

def create_all_sample_datasets():
    """Create all sample datasets and save them to CSV files."""
    create_directories()
    
    # Create datasets
    datasets = {
        'telco_churn.csv': create_telco_sample_data(),
        'bank_churn.csv': create_bank_sample_data(),
        'ecommerce_churn.csv': create_ecommerce_sample_data()
    }
    
    # Save to CSV files
    for filename, df in datasets.items():
        filepath = RAW_DATA_DIR / filename
        df.to_csv(filepath, index=False)
        logger.info(f"Saved {filename} to {filepath}")
    
    return datasets

def get_dataset_summary():
    """Print summary of all datasets."""
    datasets = {
        'telco_churn.csv': 'Telco Customer Churn',
        'bank_churn.csv': 'Bank Customer Churn', 
        'ecommerce_churn.csv': 'E-commerce Customer Churn'
    }
    
    print("=== Customer Churn Datasets Summary ===\n")
    
    for filename, name in datasets.items():
        filepath = RAW_DATA_DIR / filename
        if filepath.exists():
            df = pd.read_csv(filepath)
            churn_col = None
            for col in ['Churn', 'Attrition_Flag']:
                if col in df.columns:
                    churn_col = col
                    break
            
            print(f"{name}:")
            print(f"  File: {filename}")
            print(f"  Shape: {df.shape[0]} rows × {df.shape[1]} columns")
            print(f"  Missing values: {df.isnull().sum().sum()}")
            if churn_col:
                churn_rate = df[churn_col].mean()
                print(f"  Churn rate: {churn_rate:.1%}")
            print(f"  Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
            print()

if __name__ == "__main__":
    print("=== Creating Sample Customer Churn Datasets ===\n")
    
    # Create all datasets
    datasets = create_all_sample_datasets()
    
    print("\n" + "="*50)
    get_dataset_summary()
    
    print("Sample datasets created successfully!")
    print("\nNext steps:")
    print("1. Load datasets using: pd.read_csv('data/raw/telco_churn.csv')")
    print("2. Run exploratory data analysis")
    print("3. Build preprocessing pipeline")
    print("4. Develop machine learning models")