from setuptools import find_packages, setup

setup(
    name='customer_churn_prediction',
    packages=find_packages(),
    version='0.1.0',
    description='A comprehensive machine learning project for predicting customer churn',
    author='Your Name',
    license='MIT',
    install_requires=[
        'numpy>=1.21.0',
        'pandas>=1.3.0',
        'scikit-learn>=1.0.0',
        'xgboost>=1.5.0',
        'matplotlib>=3.4.0',
        'seaborn>=0.11.0',
        'plotly>=5.0.0',
        'jupyter>=1.0.0',
        'shap>=0.40.0',
        'imbalanced-learn>=0.8.0'
    ],
    python_requires='>=3.8',
)