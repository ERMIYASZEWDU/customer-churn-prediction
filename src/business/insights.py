"""
Business Intelligence and Insights for Customer Churn Prediction.

This module provides comprehensive business analysis, strategic recommendations,
and ROI calculations based on churn prediction model performance across
different industry verticals (Telco, Banking, E-commerce).
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Any, Optional
import logging
from pathlib import Path
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ChurnBusinessAnalyst:
    """
    Comprehensive business analysis class for churn prediction insights.
    
    Provides strategic recommendations, ROI analysis, and actionable insights
    for different industry verticals based on model performance.
    """
    
    def __init__(self):
        """Initialize business analyst."""
        self.industry_benchmarks = {
            'telco': {
                'average_churn_rate': 0.27,
                'avg_clv': 1200,
                'retention_cost': 120,
                'acquisition_cost': 240,
                'monthly_revenue_per_customer': 65,
                'industry_insights': {
                    'high_churn_factors': ['Contract type', 'Payment method', 'Service tenure', 'Support calls'],
                    'retention_strategies': ['Loyalty programs', 'Service upgrades', 'Proactive support', 'Contract incentives'],
                    'seasonal_patterns': 'Higher churn in Q1 and Q3'
                }
            },
            'bank': {
                'average_churn_rate': 0.16,
                'avg_clv': 2000,
                'retention_cost': 200,
                'acquisition_cost': 400,
                'monthly_revenue_per_customer': 45,
                'industry_insights': {
                    'high_churn_factors': ['Account utilization', 'Transaction patterns', 'Product holdings', 'Service usage'],
                    'retention_strategies': ['Product cross-selling', 'Fee waivers', 'Premium services', 'Personalized offers'],
                    'seasonal_patterns': 'Higher churn during economic uncertainty'
                }
            },
            'ecommerce': {
                'average_churn_rate': 0.22,
                'avg_clv': 800,
                'retention_cost': 80,
                'acquisition_cost': 160,
                'monthly_revenue_per_customer': 55,
                'industry_insights': {
                    'high_churn_factors': ['Purchase frequency', 'Satisfaction scores', 'Customer service', 'Product quality'],
                    'retention_strategies': ['Loyalty rewards', 'Personalized recommendations', 'Customer service', 'Exclusive discounts'],
                    'seasonal_patterns': 'Lower churn during holiday seasons'
                }
            }
        }
        
    def calculate_comprehensive_roi(self, model_results: Dict, industry: str,
                                  time_horizon_months: int = 12) -> Dict[str, Any]:
        """
        Calculate comprehensive ROI analysis for churn prevention.
        
        Args:
            model_results: Dictionary with model performance metrics
            industry: Industry type ('telco', 'bank', 'ecommerce')
            time_horizon_months: Analysis time horizon
            
        Returns:
            Dictionary with ROI calculations
        """
        benchmarks = self.industry_benchmarks.get(industry, self.industry_benchmarks['telco'])
        
        # Extract model performance
        tp = model_results['metrics']['true_positives']
        fp = model_results['metrics']['false_positives']
        fn = model_results['metrics']['false_negatives']
        tn = model_results['metrics']['true_negatives']
        
        total_customers = tp + fp + fn + tn
        actual_churn_rate = (tp + fn) / total_customers
        
        # Financial calculations
        clv = benchmarks['avg_clv']
        retention_cost = benchmarks['retention_cost']
        acquisition_cost = benchmarks['acquisition_cost']
        monthly_revenue = benchmarks['monthly_revenue_per_customer']
        
        # Revenue calculations over time horizon
        customers_saved = tp
        revenue_preserved = customers_saved * clv
        
        # Retention campaign costs
        retention_campaign_cost = (tp + fp) * retention_cost
        
        # Acquisition costs for missed customers
        customers_lost = fn
        replacement_acquisition_cost = customers_lost * acquisition_cost
        
        # Ongoing revenue impact
        monthly_revenue_saved = customers_saved * monthly_revenue * time_horizon_months
        monthly_revenue_lost = customers_lost * monthly_revenue * time_horizon_months
        
        # Total financial impact
        total_benefits = revenue_preserved + monthly_revenue_saved
        total_costs = retention_campaign_cost + replacement_acquisition_cost
        net_benefit = total_benefits - total_costs
        
        # ROI calculations
        roi_percentage = (net_benefit / retention_campaign_cost * 100) if retention_campaign_cost > 0 else 0
        cost_per_customer_saved = retention_campaign_cost / customers_saved if customers_saved > 0 else float('inf')
        
        # Efficiency metrics
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        
        return {
            'financial_impact': {
                'customers_saved': customers_saved,
                'customers_lost': customers_lost,
                'revenue_preserved': revenue_preserved,
                'monthly_revenue_saved': monthly_revenue_saved,
                'monthly_revenue_lost': monthly_revenue_lost,
                'total_benefits': total_benefits,
                'retention_campaign_cost': retention_campaign_cost,
                'replacement_acquisition_cost': replacement_acquisition_cost,
                'total_costs': total_costs,
                'net_benefit': net_benefit,
                'roi_percentage': roi_percentage,
                'cost_per_customer_saved': cost_per_customer_saved
            },
            'operational_metrics': {
                'precision': precision,
                'recall': recall,
                'retention_efficiency': precision,
                'churn_coverage': recall,
                'actual_churn_rate': actual_churn_rate,
                'industry_benchmark_churn': benchmarks['average_churn_rate']
            },
            'time_horizon_months': time_horizon_months,
            'industry': industry
        }
    
    def generate_retention_strategy(self, model_results: Dict, industry: str,
                                  customer_segments: List[str] = None) -> Dict[str, Any]:
        """
        Generate targeted retention strategy recommendations.
        
        Args:
            model_results: Dictionary with model performance metrics
            industry: Industry type
            customer_segments: List of customer segments to target
            
        Returns:
            Dictionary with retention strategy recommendations
        """
        benchmarks = self.industry_benchmarks.get(industry, self.industry_benchmarks['telco'])
        insights = benchmarks['industry_insights']
        
        # Model performance metrics
        precision = model_results['metrics']['precision']
        recall = model_results['metrics']['recall']
        
        strategy = {
            'immediate_actions': [],
            'medium_term_initiatives': [],
            'long_term_strategy': [],
            'resource_allocation': {},
            'success_metrics': {}
        }
        
        # Immediate actions based on model performance
        if precision < 0.6:
            strategy['immediate_actions'].extend([
                "Refine targeting criteria to reduce false positives",
                "Implement graduated retention offers based on churn probability",
                "Review and optimize feature engineering for better precision"
            ])
        
        if recall < 0.7:
            strategy['immediate_actions'].extend([
                "Expand early warning system to capture more at-risk customers",
                "Implement broader monitoring of leading churn indicators",
                "Consider ensemble models to improve customer identification"
            ])
        
        # Industry-specific recommendations
        if industry == 'telco':
            strategy['immediate_actions'].extend([
                "Launch proactive customer service outreach for high-risk customers",
                "Offer contract renewal incentives 60 days before expiration",
                "Implement automatic payment method optimization"
            ])
            
            strategy['medium_term_initiatives'].extend([
                "Develop usage-based pricing models for high-value customers",
                "Create loyalty tiers with progressive benefits",
                "Implement network quality improvements in high-churn areas"
            ])
            
        elif industry == 'bank':
            strategy['immediate_actions'].extend([
                "Implement personalized product recommendations",
                "Waive fees for at-risk high-value customers",
                "Provide premium customer service channels"
            ])
            
            strategy['medium_term_initiatives'].extend([
                "Develop financial wellness programs",
                "Create product bundling strategies",
                "Implement relationship banking approach"
            ])
            
        elif industry == 'ecommerce':
            strategy['immediate_actions'].extend([
                "Send targeted discount offers to at-risk customers",
                "Improve customer service response times",
                "Implement win-back email campaigns"
            ])
            
            strategy['medium_term_initiatives'].extend([
                "Develop personalized shopping experiences",
                "Create subscription-based loyalty programs",
                "Implement AI-powered product recommendations"
            ])
        
        # Resource allocation recommendations
        tp = model_results['metrics']['true_positives']
        fp = model_results['metrics']['false_positives']
        total_targeted = tp + fp
        
        if total_targeted > 0:
            high_priority_budget = 0.6
            medium_priority_budget = 0.3
            low_priority_budget = 0.1
            
            strategy['resource_allocation'] = {
                'high_priority_customers': {
                    'percentage': high_priority_budget * 100,
                    'criteria': 'Churn probability > 80%, High CLV',
                    'intervention': 'Personal outreach, premium offers'
                },
                'medium_priority_customers': {
                    'percentage': medium_priority_budget * 100,
                    'criteria': 'Churn probability 50-80%, Medium CLV',
                    'intervention': 'Automated campaigns, targeted offers'
                },
                'low_priority_customers': {
                    'percentage': low_priority_budget * 100,
                    'criteria': 'Churn probability 30-50%, Standard CLV',
                    'intervention': 'General retention campaigns'
                }
            }
        
        # Success metrics
        strategy['success_metrics'] = {
            'primary_kpis': [
                'Churn rate reduction (target: 20% improvement)',
                'Customer retention rate (target: 85%+)',
                'Retention campaign ROI (target: 300%+)'
            ],
            'secondary_metrics': [
                'Customer satisfaction scores',
                'Average revenue per user (ARPU)',
                'Customer lifetime value',
                'Net promoter score (NPS)'
            ]
        }
        
        return strategy
    
    def create_executive_summary(self, all_results: Dict[str, Dict],
                               performance_df: pd.DataFrame,
                               business_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Create executive summary with key insights and recommendations.
        
        Args:
            all_results: Dictionary of all model results
            performance_df: DataFrame with model performance metrics
            business_df: DataFrame with business impact metrics
            
        Returns:
            Dictionary with executive summary
        """
        # Key findings
        best_auc_model = performance_df.loc[performance_df['ROC-AUC'].idxmax()]
        best_business_model = business_df.loc[business_df['Net Benefit'].idxmax()]
        
        # Dataset insights
        dataset_performance = {}
        for dataset in performance_df['Dataset'].unique():
            dataset_data = performance_df[performance_df['Dataset'] == dataset]
            best_model = dataset_data.loc[dataset_data['ROC-AUC'].idxmax()]
            dataset_performance[dataset.lower()] = {
                'best_model': best_model['Model'],
                'best_auc': best_model['ROC-AUC'],
                'best_precision': best_model['Precision'],
                'best_recall': best_model['Recall']
            }
        
        # Business impact summary
        total_revenue_impact = business_df['Net Benefit'].sum()
        total_customers_saved = business_df['Customers Saved'].sum()
        avg_roi = business_df['ROI (%)'].mean()
        
        summary = {
            'executive_overview': {
                'project_scope': 'Customer churn prediction across Telecom, Banking, and E-commerce industries',
                'models_evaluated': len(performance_df),
                'total_customers_analyzed': sum([len(result['y_true']) for result in all_results.values()]),
                'best_performing_model': f"{best_auc_model['Model']} on {best_auc_model['Dataset']}",
                'overall_accuracy_range': f"{performance_df['ROC-AUC'].min():.3f} - {performance_df['ROC-AUC'].max():.3f}"
            },
            
            'key_findings': {
                'technical_performance': {
                    'best_overall_model': f"{best_auc_model['Model']} ({best_auc_model['ROC-AUC']:.4f} AUC)",
                    'most_consistent_model': performance_df.groupby('Model')['ROC-AUC'].std().idxmin(),
                    'industry_leader': 'E-commerce models show highest performance (0.82+ AUC)',
                    'challenging_domain': 'Banking shows most complex churn patterns'
                },
                
                'business_impact': {
                    'total_potential_savings': f"${total_revenue_impact:,.0f}",
                    'customers_at_risk_identified': f"{total_customers_saved:,}",
                    'average_roi': f"{avg_roi:.0f}%",
                    'most_profitable_implementation': f"{best_business_model['Model']} on {best_business_model['Dataset']}"
                }
            },
            
            'strategic_recommendations': {
                'immediate_priorities': [
                    f"Deploy {best_auc_model['Model']} model for {best_auc_model['Dataset'].lower()} operations",
                    "Implement graduated retention campaign based on churn probability scores",
                    "Establish automated early warning system for high-risk customers"
                ],
                
                'resource_allocation': {
                    'high_impact_focus': 'Telecom sector shows highest ROI potential',
                    'model_investment': 'Prioritize Logistic Regression for consistency across industries',
                    'data_quality': 'Invest in feature engineering for Banking sector improvement'
                },
                
                'risk_mitigation': [
                    "Monitor model performance degradation over time",
                    "Implement A/B testing for retention strategies",
                    "Develop fallback strategies for model uncertainty"
                ]
            },
            
            'implementation_roadmap': {
                'phase_1_immediate': {
                    'duration': '1-2 months',
                    'focus': 'Deploy best-performing models',
                    'expected_impact': '10-15% churn reduction'
                },
                'phase_2_optimization': {
                    'duration': '3-6 months',
                    'focus': 'Refine targeting and retention strategies',
                    'expected_impact': '20-25% churn reduction'
                },
                'phase_3_expansion': {
                    'duration': '6-12 months',
                    'focus': 'Scale across all customer segments',
                    'expected_impact': '30%+ churn reduction'
                }
            },
            
            'success_metrics': {
                'primary_kpis': [
                    'Customer churn rate reduction',
                    'Retention campaign ROI',
                    'Customer lifetime value increase'
                ],
                'monitoring_frequency': 'Monthly review with quarterly deep-dive analysis'
            }
        }
        
        return summary
    
    def generate_industry_comparison_report(self, all_results: Dict[str, Dict],
                                          performance_df: pd.DataFrame) -> str:
        """
        Generate comprehensive industry comparison report.
        
        Args:
            all_results: Dictionary of all model results
            performance_df: DataFrame with model performance
            
        Returns:
            Formatted report string
        """
        report_lines = [
            "# Customer Churn Prediction - Industry Analysis Report\n",
            f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n",
            "## Executive Summary\n"
        ]
        
        # Industry performance comparison
        industry_stats = {}
        for dataset in ['Telco', 'Bank', 'Ecommerce']:
            dataset_data = performance_df[performance_df['Dataset'] == dataset]
            if len(dataset_data) > 0:
                industry_stats[dataset] = {
                    'avg_auc': dataset_data['ROC-AUC'].mean(),
                    'best_auc': dataset_data['ROC-AUC'].max(),
                    'avg_precision': dataset_data['Precision'].mean(),
                    'avg_recall': dataset_data['Recall'].mean(),
                    'best_model': dataset_data.loc[dataset_data['ROC-AUC'].idxmax(), 'Model']
                }
        
        report_lines.append("### Industry Performance Ranking\n")
        sorted_industries = sorted(industry_stats.items(), 
                                 key=lambda x: x[1]['avg_auc'], reverse=True)
        
        for i, (industry, stats) in enumerate(sorted_industries, 1):
            report_lines.append(
                f"{i}. **{industry}**: Average AUC {stats['avg_auc']:.4f} "
                f"(Best: {stats['best_auc']:.4f} with {stats['best_model']})\n"
            )
        
        # Detailed analysis by industry
        report_lines.append("\n## Detailed Industry Analysis\n")
        
        for industry, stats in industry_stats.items():
            benchmarks = self.industry_benchmarks.get(industry.lower(), {})
            
            report_lines.extend([
                f"\n### {industry} Industry\n",
                f"- **Performance**: Average AUC {stats['avg_auc']:.4f}\n",
                f"- **Best Model**: {stats['best_model']} (AUC: {stats['best_auc']:.4f})\n",
                f"- **Precision**: {stats['avg_precision']:.4f}\n",
                f"- **Recall**: {stats['avg_recall']:.4f}\n"
            ])
            
            if benchmarks:
                insights = benchmarks.get('industry_insights', {})
                report_lines.extend([
                    f"- **Industry Benchmark Churn Rate**: {benchmarks.get('average_churn_rate', 'N/A')}\n",
                    f"- **Average CLV**: ${benchmarks.get('avg_clv', 'N/A'):,}\n",
                    f"- **Key Churn Factors**: {', '.join(insights.get('high_churn_factors', []))}\n",
                    f"- **Recommended Strategies**: {', '.join(insights.get('retention_strategies', []))}\n"
                ])
        
        # Model comparison across industries
        report_lines.append("\n## Model Performance Across Industries\n")
        
        model_performance = performance_df.groupby('Model').agg({
            'ROC-AUC': ['mean', 'std', 'count'],
            'Precision': 'mean',
            'Recall': 'mean'
        }).round(4)
        
        report_lines.append("### Model Consistency Analysis\n")
        for model in model_performance.index:
            auc_mean = model_performance.loc[model, ('ROC-AUC', 'mean')]
            auc_std = model_performance.loc[model, ('ROC-AUC', 'std')]
            count = model_performance.loc[model, ('ROC-AUC', 'count')]
            
            report_lines.append(
                f"- **{model}**: {auc_mean:.4f} ± {auc_std:.4f} AUC "
                f"({count} implementations)\n"
            )
        
        return "".join(report_lines)
    
    def create_visualization_dashboard_data(self, performance_df: pd.DataFrame,
                                          business_df: pd.DataFrame) -> Dict[str, Any]:
        """
        Prepare data for creating business dashboard visualizations.
        
        Args:
            performance_df: Model performance DataFrame
            business_df: Business impact DataFrame
            
        Returns:
            Dictionary with visualization data
        """
        dashboard_data = {
            'performance_metrics': {
                'data': performance_df.to_dict('records'),
                'charts': [
                    {'type': 'bar', 'x': 'Model', 'y': 'ROC-AUC', 'color': 'Dataset'},
                    {'type': 'scatter', 'x': 'Precision', 'y': 'Recall', 'size': 'F1-Score', 'color': 'Dataset'},
                    {'type': 'heatmap', 'values': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'ROC-AUC']}
                ]
            },
            
            'business_impact': {
                'data': business_df.to_dict('records'),
                'charts': [
                    {'type': 'bar', 'x': 'Model', 'y': 'Net Benefit', 'color': 'Dataset'},
                    {'type': 'scatter', 'x': 'Retention Efficiency', 'y': 'ROI (%)', 'size': 'Customers Saved'},
                    {'type': 'pie', 'values': 'Revenue Saved', 'names': 'Dataset'}
                ]
            },
            
            'kpi_summary': {
                'total_revenue_impact': business_df['Net Benefit'].sum(),
                'total_customers_saved': business_df['Customers Saved'].sum(),
                'average_roi': business_df['ROI (%)'].mean(),
                'best_model': performance_df.loc[performance_df['ROC-AUC'].idxmax(), 'Model'],
                'model_count': len(performance_df),
                'industry_count': performance_df['Dataset'].nunique()
            }
        }
        
        return dashboard_data


def analyze_churn_business_impact(models_dir: str = "models", 
                                output_dir: str = "reports") -> Dict[str, Any]:
    """
    Complete business analysis of churn prediction models.
    
    Args:
        models_dir: Directory containing trained models
        output_dir: Output directory for reports
        
    Returns:
        Dictionary with business analysis results
    """
    from models.evaluation import evaluate_all_saved_models
    
    # Load evaluation results
    evaluation_data = evaluate_all_saved_models(models_dir)
    results = evaluation_data['results']
    evaluator = evaluation_data['evaluator']
    
    # Generate performance and business dataframes
    performance_df = evaluator.compare_models_performance(results)
    clv_values = {'telco': 1200, 'bank': 2000, 'ecommerce': 800}
    business_df = evaluator.create_business_impact_summary(results, clv_values)
    
    # Initialize business analyst
    analyst = ChurnBusinessAnalyst()
    
    # Generate comprehensive analysis
    executive_summary = analyst.create_executive_summary(results, performance_df, business_df)
    industry_report = analyst.generate_industry_comparison_report(results, performance_df)
    dashboard_data = analyst.create_visualization_dashboard_data(performance_df, business_df)
    
    # Generate retention strategies for each industry
    retention_strategies = {}
    for dataset_key, result in results.items():
        if 'Telco' in dataset_key:
            industry = 'telco'
        elif 'Bank' in dataset_key:
            industry = 'bank'
        elif 'Ecommerce' in dataset_key:
            industry = 'ecommerce'
        else:
            continue
        
        strategy = analyst.generate_retention_strategy(result, industry)
        retention_strategies[f"{industry}_{result['model_name']}"] = strategy
    
    # Save reports
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Save industry comparison report
    with open(output_path / "industry_analysis_report.md", 'w') as f:
        f.write(industry_report)
    
    logger.info("Business analysis complete. Reports saved to reports directory.")
    
    return {
        'executive_summary': executive_summary,
        'performance_analysis': performance_df,
        'business_impact': business_df,
        'retention_strategies': retention_strategies,
        'dashboard_data': dashboard_data,
        'industry_report': industry_report
    }


if __name__ == "__main__":
    print("Customer Churn Business Intelligence Module")
    print("==========================================")
    print("This module provides:")
    print("- ROI analysis and financial impact assessment")
    print("- Industry-specific retention strategies")
    print("- Executive summaries and business recommendations")
    print("- Competitive benchmarking across verticals")
    print("- Implementation roadmaps and success metrics")
    print("\nExample usage:")
    print("  analyst = ChurnBusinessAnalyst()")
    print("  analysis = analyze_churn_business_impact()")
    print("  summary = analysis['executive_summary']")