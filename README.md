# Bank Customer Churn Prediction

## Overview
End-to-end exploratory data analysis and machine learning classification project built in Python (Google Colab) to identify bank customers likely to leave (`Exited = 1`) using the 10,000-row `Churn_Modelling.csv` dataset.

## Key Insights from EDA
- **Overall Churn Rate:** 20.37% (2,037 churned / 7,963 retained; zero missing values).
- **Geography:** Germany churns at **32.4%**, roughly double France (**16.2%**) and Spain (**16.7%**).
- **Age:** Churned customers average **44.8 years** vs. **37.4 years** for retained customers.
- **Products Held:** 2-product customers have the lowest churn (**7.6%**), whereas 3-product (**82.7%**) and 4-product (**100%**) customers show extreme churn risk.
- **Engagement:** Inactive members churn at **26.9%** vs. **14.3%** for active members.

![EDA Overview](churn_eda_overview.png)

## Model Performance (20% Stratified Holdout Test Set)
| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.7135 | 0.3872 | 0.7002 | 0.4987 | 0.7771 |
| Random Forest | 0.8430 | 0.6074 | 0.6462 | 0.6262 | 0.8632 |
| **Gradient Boosting** | **0.8710** | **0.7992** | **0.4889** | **0.6067** | **0.8708** |

![Model Evaluation](churn_model_evaluation.png)

## Files
- `Churn_Modelling.csv` — Raw dataset (10,000 × 14)
- `churn_analysis.ipynb` — Google Colab notebook with EDA, pipeline, and evaluation
- `churn_eda_overview.png` — Key churn driver charts
- `churn_model_evaluation.png` — ROC curves, confusion matrix, and feature importance
- `churn_predictions.csv` — Holdout predictions with churn probabilities

## Tech Stack
Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn
