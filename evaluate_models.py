"""
Comprehensive evaluation of all trained churn prediction models.
"""
import sys
sys.path.append('src')

from models.evaluation import evaluate_all_saved_models
import warnings
warnings.filterwarnings('ignore')

def main():
    print('=== Comprehensive Model Evaluation ===\n')
    
    # Run evaluation
    evaluation_data = evaluate_all_saved_models('models')
    evaluator = evaluation_data['evaluator']
    results = evaluation_data['results']
    
    if not results:
        print("No models found to evaluate!")
        return
    
    print(f'Evaluated {len(results)} model-dataset combinations\n')
    
    # Performance comparison
    performance_df = evaluator.compare_models_performance(results)
    print('=== Performance Summary ===')
    print(performance_df.round(4).to_string(index=False))
    
    # Business impact
    clv_values = {'telco': 1200, 'bank': 2000, 'ecommerce': 800}
    business_df = evaluator.create_business_impact_summary(results, clv_values)
    print('\n=== Business Impact Summary ===')
    print(business_df.round(2).to_string(index=False))
    
    # Generate report
    report = evaluator.generate_evaluation_report(results, 'reports')
    print('\n✓ Comprehensive report generated')
    
    # Best performers
    best_auc = performance_df.loc[performance_df['ROC-AUC'].idxmax()]
    best_business = business_df.loc[business_df['Net Benefit'].idxmax()]
    
    print(f'\n🏆 Top Performers:')
    print(f'   Best AUC: {best_auc["Model"]} on {best_auc["Dataset"]} ({best_auc["ROC-AUC"]:.4f})')
    print(f'   Best ROI: {best_business["Model"]} on {best_business["Dataset"]} (${best_business["Net Benefit"]:,.0f})')
    
    print(f'\n=== Key Insights ===')
    
    # Dataset performance insights
    print('\nDataset Performance:')
    for dataset in performance_df['Dataset'].unique():
        dataset_perf = performance_df[performance_df['Dataset'] == dataset]
        best_model = dataset_perf.loc[dataset_perf['ROC-AUC'].idxmax()]
        print(f'  • {dataset}: {best_model["Model"]} performs best (AUC: {best_model["ROC-AUC"]:.4f})')
    
    # Model consistency insights
    print('\nModel Consistency:')
    model_avg_performance = performance_df.groupby('Model')['ROC-AUC'].agg(['mean', 'std'])
    for model, stats in model_avg_performance.iterrows():
        print(f'  • {model}: Avg AUC = {stats["mean"]:.4f} (±{stats["std"]:.4f})')
    
    print('\n=== Evaluation Complete ===')

if __name__ == "__main__":
    main()