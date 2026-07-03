# Customer Churn Prediction - Model Evaluation Report
Generated on: 2026-07-03 22:54:33
Total models evaluated: 12
## Model Performance Summary
              Model   Dataset  Accuracy  Precision  Recall  F1-Score  ROC-AUC  Avg Precision
           ensemble     Telco    0.6950     0.6216  0.4375    0.5136   0.7459         0.5859
logistic_regression     Telco    0.6960     0.6311  0.4185    0.5033   0.7563         0.5931
      random_forest     Telco    0.6820     0.6050  0.3913    0.4752   0.7220         0.5705
            xgboost     Telco    0.6770     0.5768  0.4592    0.5113   0.7194         0.5664
           ensemble      Bank    0.7425     0.5333  0.1896    0.2797   0.7115         0.4314
logistic_regression      Bank    0.7325     0.4831  0.2038    0.2867   0.7322         0.4515
      random_forest      Bank    0.7300     0.4468  0.0995    0.1628   0.7011         0.4099
            xgboost      Bank    0.7200     0.4472  0.2607    0.3293   0.6675         0.3930
           ensemble Ecommerce    0.8371     0.5882  0.3876    0.4673   0.8207         0.5507
logistic_regression Ecommerce    0.8486     0.6420  0.4031    0.4952   0.8202         0.5669
      random_forest Ecommerce    0.8371     0.6027  0.3411    0.4356   0.8157         0.5174
            xgboost Ecommerce    0.8300     0.5532  0.4031    0.4664   0.7914         0.4742
## Business Impact Analysis
              Model   Dataset  Customers Saved  Revenue Saved  Retention Cost  Net Benefit  ROI (%)  Retention Efficiency  Coverage
           ensemble     Telco              161         193200         31080.0     112440.0   361.78                  0.62      0.44
logistic_regression     Telco              154         184800         29280.0     104160.0   355.74                  0.63      0.42
      random_forest     Telco              144         172800         28560.0      90480.0   316.81                  0.61      0.39
            xgboost     Telco              169         202800         35160.0     119880.0   340.96                  0.58      0.46
           ensemble      Bank               40          80000         15000.0      -3400.0   -22.67                  0.53      0.19
logistic_regression      Bank               43          86000         17800.0       1000.0     5.62                  0.48      0.20
      random_forest      Bank               21          42000          9400.0     -43400.0  -461.70                  0.45      0.10
            xgboost      Bank               55         110000         24600.0      23000.0    93.50                  0.45      0.26
           ensemble Ecommerce               50          40000          6800.0      20560.0   302.35                  0.59      0.39
logistic_regression Ecommerce               52          41600          6480.0      22800.0   351.85                  0.64      0.40
      random_forest Ecommerce               44          35200          5840.0      15760.0   269.86                  0.60      0.34
            xgboost Ecommerce               52          41600          7520.0      21760.0   289.36                  0.55      0.40
## Key Findings
### Performance Leader
- **Best AUC Score**: ensemble on Ecommerce (0.8207)
- **Best Business Impact**: xgboost on Telco ($119,880 net benefit)
### Dataset Performance
- **Telco**: Best model is logistic_regression (AUC: 0.7563)
- **Bank**: Best model is logistic_regression (AUC: 0.7322)
- **Ecommerce**: Best model is ensemble (AUC: 0.8207)
