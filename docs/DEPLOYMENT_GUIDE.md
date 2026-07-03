# Customer Churn Prediction - Deployment Guide

## 📋 Overview

This guide provides step-by-step instructions for deploying the Customer Churn Prediction models in production environments. The deployment supports three industry verticals with different model recommendations based on performance and business requirements.

## 🎯 Deployment Recommendations

### 🏆 Model Selection by Industry

| Industry | Recommended Model | Reason | Performance |
|----------|------------------|---------|------------|
| **E-commerce** | Ensemble | Highest AUC (82.1%) | Best overall accuracy |
| **Telecommunications** | Logistic Regression | Consistent + High ROI | 75.6% AUC, $104K benefit |
| **Banking** | Logistic Regression | Most reliable | 73.2% AUC, needs optimization |

### 🔄 Alternative Deployment Strategies

1. **Conservative Approach**: Use Logistic Regression across all industries (most consistent)
2. **Performance-First**: Deploy best model per industry as recommended above
3. **ROI-Focused**: Prioritize Telecom (XGBoost) for highest financial return

## 🛠️ Technical Requirements

### System Requirements
- **Python**: 3.8 or higher
- **Memory**: Minimum 4GB RAM (8GB+ recommended)
- **Storage**: 2GB free space for models and data
- **CPU**: Multi-core processor recommended for training

### Dependencies
```bash
pip install -r requirements.txt
```

**Core Libraries:**
- pandas>=1.3.0
- scikit-learn>=1.0.0
- xgboost>=1.5.0
- numpy>=1.21.0
- joblib>=1.0.0

## 🚀 Deployment Steps

### Step 1: Environment Setup

```bash
# Clone repository
git clone <repository-url>
cd customer-churn-prediction

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### Step 2: Model Training (if needed)

```bash
# Generate sample datasets
python src/data/create_sample_data.py

# Train all models
python train_all_models.py

# Evaluate performance
python evaluate_models.py
```

### Step 3: Production Model Loading

```python
import joblib
from src.data.preprocessing import ChurnDataPreprocessor

# Load trained model
model = joblib.load('models/ecommerce/ensemble_model.pkl')

# Load preprocessor
preprocessor = ChurnDataPreprocessor.load_preprocessor('models/ecommerce_preprocessor.pkl')

# Process new data
X_processed = preprocessor.transform(new_customer_data)

# Generate predictions
churn_probability = model.predict_proba(X_processed)[:, 1]
churn_prediction = model.predict(X_processed)
```

### Step 4: Batch Scoring Pipeline

```python
# Example batch scoring script
import pandas as pd
import numpy as np

def batch_score_customers(data_path, model_path, preprocessor_path, output_path):
    """
    Score a batch of customers for churn probability.
    
    Args:
        data_path: Path to customer data CSV
        model_path: Path to trained model
        preprocessor_path: Path to preprocessor
        output_path: Path for output results
    """
    # Load data and models
    df = pd.read_csv(data_path)
    model = joblib.load(model_path)
    preprocessor = ChurnDataPreprocessor.load_preprocessor(preprocessor_path)
    
    # Process data
    X_processed = preprocessor.transform(df)
    
    # Generate predictions
    df['churn_probability'] = model.predict_proba(X_processed)[:, 1]
    df['churn_prediction'] = model.predict(X_processed)
    df['risk_tier'] = pd.cut(df['churn_probability'], 
                            bins=[0, 0.3, 0.7, 1.0], 
                            labels=['Low', 'Medium', 'High'])
    
    # Save results
    df.to_csv(output_path, index=False)
    return df

# Usage
results = batch_score_customers(
    'new_customers.csv',
    'models/ecommerce/ensemble_model.pkl',
    'models/ecommerce_preprocessor.pkl',
    'churn_scores.csv'
)
```

## 🔄 Real-Time API Deployment

### Flask API Example

```python
from flask import Flask, request, jsonify
import pandas as pd
import joblib
import numpy as np

app = Flask(__name__)

# Load models on startup
models = {
    'telco': joblib.load('models/telco/logistic_regression_model.pkl'),
    'bank': joblib.load('models/bank/logistic_regression_model.pkl'),
    'ecommerce': joblib.load('models/ecommerce/ensemble_model.pkl')
}

preprocessors = {
    'telco': ChurnDataPreprocessor.load_preprocessor('models/telco_preprocessor.pkl'),
    'bank': ChurnDataPreprocessor.load_preprocessor('models/bank_preprocessor.pkl'),
    'ecommerce': ChurnDataPreprocessor.load_preprocessor('models/ecommerce_preprocessor.pkl')
}

@app.route('/predict', methods=['POST'])
def predict_churn():
    try:
        data = request.json
        industry = data.get('industry', 'telco')
        customer_data = pd.DataFrame([data.get('features', {})])
        
        # Process and predict
        model = models.get(industry)
        preprocessor = preprocessors.get(industry)
        
        if not model or not preprocessor:
            return jsonify({'error': 'Invalid industry'}), 400
        
        X_processed = preprocessor.transform(customer_data)
        probability = float(model.predict_proba(X_processed)[0, 1])
        prediction = int(model.predict(X_processed)[0])
        
        # Risk tier
        if probability < 0.3:
            risk_tier = 'Low'
        elif probability < 0.7:
            risk_tier = 'Medium'
        else:
            risk_tier = 'High'
        
        return jsonify({
            'churn_probability': round(probability, 4),
            'churn_prediction': prediction,
            'risk_tier': risk_tier,
            'model_used': industry,
            'recommended_action': get_retention_action(probability, industry)
        })
        
    except Exception as e:
        return jsonify({'error': str(e)}), 500

def get_retention_action(probability, industry):
    """Get recommended retention action based on churn probability."""
    if probability > 0.8:
        return "Immediate intervention required - personal outreach"
    elif probability > 0.6:
        return "High priority - targeted retention offer"
    elif probability > 0.4:
        return "Medium priority - automated campaign"
    else:
        return "Monitor - general engagement activities"

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
```

### API Usage

```bash
curl -X POST http://localhost:5000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "industry": "ecommerce",
    "features": {
      "Age": 35,
      "Tenure": 12,
      "SatisfactionScore": 2,
      "LoginFrequency": 8,
      "TimeSpentOnApp": 2.5
    }
  }'
```

## 📊 Monitoring and Maintenance

### Model Performance Monitoring

```python
import pandas as pd
from datetime import datetime, timedelta

def monitor_model_performance(predictions_df, actual_results_df):
    """
    Monitor model performance over time.
    
    Args:
        predictions_df: DataFrame with historical predictions
        actual_results_df: DataFrame with actual churn outcomes
    """
    from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
    
    # Merge predictions with actuals
    df = pd.merge(predictions_df, actual_results_df, on='customer_id', how='inner')
    
    # Calculate metrics
    metrics = {
        'date': datetime.now(),
        'accuracy': accuracy_score(df['actual_churn'], df['predicted_churn']),
        'precision': precision_score(df['actual_churn'], df['predicted_churn']),
        'recall': recall_score(df['actual_churn'], df['predicted_churn']),
        'auc': roc_auc_score(df['actual_churn'], df['churn_probability']),
        'sample_size': len(df)
    }
    
    return metrics

# Set up automated monitoring
def setup_monitoring():
    """Setup automated model monitoring."""
    # Check performance weekly
    # Alert if metrics drop below threshold
    # Trigger retraining if needed
    
    thresholds = {
        'accuracy': 0.65,
        'precision': 0.40,
        'recall': 0.30,
        'auc': 0.60
    }
    
    return thresholds
```

### Retraining Pipeline

```python
def retrain_models(new_data_path, industry):
    """
    Retrain models with new data.
    
    Args:
        new_data_path: Path to new training data
        industry: Industry to retrain ('telco', 'bank', 'ecommerce')
    """
    from src.data.preprocessing import prepare_dataset_for_modeling
    from src.models.train_model import train_churn_models
    
    # Prepare new data
    data_splits = prepare_dataset_for_modeling(new_data_path, industry)
    
    # Retrain models
    results = train_churn_models(
        data_splits['X_train'], data_splits['y_train'],
        data_splits['X_test'], data_splits['y_test'],
        data_splits['feature_names'],
        dataset_name=industry.title()
    )
    
    # Save updated models
    results['trainer'].save_models(f'models/{industry}')
    
    return results
```

## 🎯 Retention Campaign Integration

### Campaign Automation

```python
def trigger_retention_campaigns(scored_customers_df):
    """
    Trigger retention campaigns based on churn scores.
    
    Args:
        scored_customers_df: DataFrame with customer churn scores
    """
    high_risk = scored_customers_df[scored_customers_df['churn_probability'] > 0.7]
    medium_risk = scored_customers_df[
        (scored_customers_df['churn_probability'] > 0.4) & 
        (scored_customers_df['churn_probability'] <= 0.7)
    ]
    
    campaigns = {
        'high_risk': {
            'customers': high_risk,
            'action': 'personal_outreach',
            'budget_per_customer': 150,
            'channel': 'phone_call'
        },
        'medium_risk': {
            'customers': medium_risk,
            'action': 'targeted_email',
            'budget_per_customer': 25,
            'channel': 'email_automation'
        }
    }
    
    return campaigns
```

## 🚨 Alerts and Notifications

### Performance Alert System

```python
def setup_alerts():
    """Setup automated alerting for model performance."""
    
    alert_conditions = {
        'model_drift': 'AUC drops below 0.60',
        'data_quality': 'Missing values > 10%',
        'prediction_volume': 'Daily predictions < expected',
        'business_impact': 'Retention campaign ROI < 100%'
    }
    
    # Integration with monitoring systems
    # Slack, email, or dashboard alerts
    
    return alert_conditions
```

## 📈 Success Metrics

### KPIs to Track

1. **Model Performance**
   - AUC-ROC score (target: >0.70)
   - Precision (target: >0.50)
   - Recall (target: >0.40)

2. **Business Impact**
   - Retention campaign ROI (target: >200%)
   - Churn rate reduction (target: 20%+ improvement)
   - Revenue protected (monthly tracking)

3. **Operational Metrics**
   - Model uptime (target: 99.5%)
   - Prediction latency (target: <100ms)
   - Data freshness (target: <24 hours)

## 🔧 Troubleshooting

### Common Issues

1. **Model Loading Errors**
   - Check Python version compatibility
   - Verify all dependencies installed
   - Confirm model file paths

2. **Preprocessing Errors**
   - Validate input data format
   - Check for missing required columns
   - Verify data types match training data

3. **Performance Degradation**
   - Monitor data drift over time
   - Check for changes in customer behavior
   - Consider model retraining

### Support Contacts

- **Technical Issues**: Check project documentation
- **Model Performance**: Review evaluation notebooks
- **Business Questions**: Consult business insights reports

---

## 🎉 Deployment Checklist

- [ ] Environment setup completed
- [ ] Models trained and validated
- [ ] API endpoints tested
- [ ] Monitoring system configured
- [ ] Retention campaigns integrated
- [ ] Performance baselines established
- [ ] Documentation reviewed
- [ ] Stakeholder training completed

**🚀 Ready for Production Deployment!**