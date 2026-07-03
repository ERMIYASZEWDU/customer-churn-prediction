"""
Generate comprehensive business insights and strategic recommendations
for the Customer Churn Prediction project.
"""
import sys
sys.path.append('src')

from business.insights import analyze_churn_business_impact
import warnings
warnings.filterwarnings('ignore')

def main():
    print("🏢 CUSTOMER CHURN PREDICTION - BUSINESS INSIGHTS")
    print("=" * 55)
    
    # Run comprehensive business analysis
    print("\n🔍 Generating comprehensive business analysis...")
    
    try:
        business_analysis = analyze_churn_business_impact('models', 'reports')
        
        # Extract key components
        executive_summary = business_analysis['executive_summary']
        performance_df = business_analysis['performance_analysis']
        business_df = business_analysis['business_impact']
        dashboard_data = business_analysis['dashboard_data']
        
        print("✅ Analysis complete!\n")
        
        # Display executive dashboard
        print("📊 EXECUTIVE DASHBOARD")
        print("-" * 25)
        
        overview = executive_summary['executive_overview']
        kpis = dashboard_data['kpi_summary']
        
        print(f"\n🎯 PROJECT SCOPE:")
        print(f"   • Models Evaluated: {overview['models_evaluated']}")
        print(f"   • Industries Analyzed: {kpis['industry_count']}")
        print(f"   • Customers Analyzed: {overview['total_customers_analyzed']:,}")
        print(f"   • Best Performing Model: {overview['best_performing_model']}")
        
        print(f"\n💰 FINANCIAL IMPACT:")
        print(f"   • Total Revenue Impact: ${kpis['total_revenue_impact']:,.0f}")
        print(f"   • Customers Saved: {kpis['total_customers_saved']:,}")
        print(f"   • Average ROI: {kpis['average_roi']:.0f}%")
        print(f"   • Best Model: {kpis['best_model']}")
        
        # Industry performance rankings
        print(f"\n🏆 INDUSTRY PERFORMANCE RANKINGS:")
        industry_rankings = performance_df.groupby('Dataset')['ROC-AUC'].agg(['mean', 'max']).sort_values('mean', ascending=False)
        for i, (industry, stats) in enumerate(industry_rankings.iterrows(), 1):
            print(f"   {i}. {industry}: Avg AUC {stats['mean']:.3f} (Peak: {stats['max']:.3f})")
        
        # Business impact by industry
        print(f"\n💼 BUSINESS IMPACT BY INDUSTRY:")
        business_summary = business_df.groupby('Dataset').agg({
            'Net Benefit': 'sum',
            'Customers Saved': 'sum',
            'ROI (%)': 'mean'
        })
        
        for industry, stats in business_summary.iterrows():
            print(f"   • {industry}: ${stats['Net Benefit']:,.0f} benefit, "
                  f"{stats['Customers Saved']} customers saved, "
                  f"{stats['ROI (%)']:.0f}% ROI")
        
        # Strategic recommendations
        print(f"\n🎯 TOP STRATEGIC RECOMMENDATIONS:")
        recommendations = executive_summary['strategic_recommendations']['immediate_priorities']
        for i, rec in enumerate(recommendations[:3], 1):
            print(f"   {i}. {rec}")
        
        # Implementation roadmap
        print(f"\n🛣️ IMPLEMENTATION PHASES:")
        roadmap = executive_summary['implementation_roadmap']
        for phase_key, phase_details in roadmap.items():
            phase_name = phase_key.replace('_', ' ').title()
            print(f"   • {phase_name}: {phase_details['duration']} - {phase_details['expected_impact']}")
        
        # Model recommendations by use case
        print(f"\n🔧 MODEL DEPLOYMENT RECOMMENDATIONS:")
        
        # Best overall model
        best_overall = performance_df.loc[performance_df['ROC-AUC'].idxmax()]
        print(f"   • Best Overall Performance: {best_overall['Model']} on {best_overall['Dataset']} (AUC: {best_overall['ROC-AUC']:.3f})")
        
        # Most profitable model
        best_profit = business_df.loc[business_df['Net Benefit'].idxmax()]
        print(f"   • Highest ROI: {best_profit['Model']} on {best_profit['Dataset']} (${best_profit['Net Benefit']:,.0f})")
        
        # Most consistent model across industries
        model_consistency = performance_df.groupby('Model')['ROC-AUC'].std().sort_values()
        most_consistent = model_consistency.index[0]
        avg_performance = performance_df.groupby('Model')['ROC-AUC'].mean()[most_consistent]
        print(f"   • Most Consistent: {most_consistent} (Avg AUC: {avg_performance:.3f}, Low variance)")
        
        # Industry-specific recommendations
        print(f"\n🏢 INDUSTRY-SPECIFIC DEPLOYMENT:")
        for dataset in performance_df['Dataset'].unique():
            dataset_data = performance_df[performance_df['Dataset'] == dataset]
            best_model = dataset_data.loc[dataset_data['ROC-AUC'].idxmax()]
            print(f"   • {dataset}: Deploy {best_model['Model']} (AUC: {best_model['ROC-AUC']:.3f})")
        
        # Success metrics
        print(f"\n📈 SUCCESS METRICS TO MONITOR:")
        success_metrics = executive_summary['success_metrics']['primary_kpis']
        for metric in success_metrics:
            print(f"   • {metric}")
        
        print(f"\n📁 REPORTS GENERATED:")
        print(f"   • Executive Summary: Available in analysis object")
        print(f"   • Industry Analysis: reports/industry_analysis_report.md") 
        print(f"   • Model Evaluation: reports/model_evaluation_report.md")
        print(f"   • Business Dashboard Data: Available for visualization")
        
        print(f"\n✅ Business insights generation complete!")
        print(f"📊 Ready for executive presentation and model deployment.")
        
        return business_analysis
        
    except Exception as e:
        print(f"❌ Error generating business insights: {str(e)}")
        return None

if __name__ == "__main__":
    analysis_results = main()
    
    if analysis_results:
        print(f"\n" + "="*60)
        print("🎉 CUSTOMER CHURN PREDICTION PROJECT - ANALYSIS COMPLETE")
        print("="*60)
        print("The comprehensive analysis has identified significant opportunities")
        print("for revenue protection and customer retention across all industries.")
        print("Models are ready for deployment with clear ROI projections.")
        print("="*60)