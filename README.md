Interpretability-Based Credit Risk Modelling (SHAP + LIME)

This project implements a high-performing machine learning model to predict loan default risk using an anonymized credit dataset. The focus is not only on predictive accuracy, but also on explainability, using SHAP (global explanations) and LIME (local explanations).

Model Used:
XGBoostClassifier
Train/Test Split: 80/20

Threshold metrics requirement met (AUC > 0.80)

Performance Snapshot:
Metric	Score
AUC	~0.868
Accuracy	~0.80
F1-score (default class)	~0.35 (expected due to class imbalance)

Explainability Outputs
SHAP Global Insights

Generated and saved:

shap_summary_beeswarm.png

shap_feature_importance_bar.png

These visualizations highlight feature importance and how each factor shifts prediction probability.

LIME Local Case Studies

Three contrasting customer profiles were analyzed:

Case Type	Index
Non-default	  1
Default	      7
Borderline	 20102

Outputs saved as:

lime_explanations_three_cases.csv

three_cases_feature_values.csv
