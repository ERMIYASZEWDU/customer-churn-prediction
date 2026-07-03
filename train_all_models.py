"""
Train models on all customer churn datasets and save results.
"""
import sys
sys.path.append('src')

from data.preprocessing import prepare_dataset_for_modeling
from models.train_model import train_churn_models
import pandas as pd

print('=== Training Models on All Datasets ===\n')

datasets = {
    'telco': ('data/raw/telco_churn.csv', 'telco'),
    'bank': ('data/raw/bank_churn.csv', 'bank'),
    'ecommerce': ('data/raw/ecommerce_churn.csv', 'ecommerce')
}

all_results = {}

for name, (filepath, dataset_type) in datasets.items():
    print(f'Training models for {name} dataset...')
    
    # Prepare data
    data = prepare_dataset_for_modeling(filepath, dataset_type, test_size=0.2, random_state=42)
    
    # Train models (using simplified grid search for speed)
    results = train_churn_models(
        data['X_train'], data['y_train'],
        data['X_test'], data['y_test'],
        data['feature_names'],
        dataset_name=name.title(),
        use_grid_search=False  # Faster training for demo
    )
    
    all_results[name] = results
    
    # Save models
    results['trainer'].save_models(f'models/{name}')
    
    print(f'✓ {name} models saved\n')

print('All models trained and saved successfully!')

# Create summary comparison
summary_data = []
for name, results in all_results.items():
    eval_results = results['evaluation_results']
    best_model = eval_results['roc_auc'].idxmax()
    best_auc = eval_results.loc[best_model, 'roc_auc']
    
    summary_data.append({
        'Dataset': name.title(),
        'Best Model': best_model.replace('_', ' ').title(),
        'AUC Score': f'{best_auc:.3f}',
        'Features': len(results['feature_names']),
    })

summary_df = pd.DataFrame(summary_data)
print('\n=== Model Performance Summary ===')
print(summary_df.to_string(index=False))