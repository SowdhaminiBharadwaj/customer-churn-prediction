# Customer Churn Prediction

## Problem Statement
Telecom companies lose significant revenue when customers cancel their service. 
This project builds a machine learning pipeline to predict which customers are 
at risk of churning — before they leave — enabling proactive retention strategies.

## Dataset
- Source: IBM Telco Customer Churn Dataset (Kaggle)
- 7,043 customers | 21 features | 26.5% churn rate

## Approach
1. Exploratory Data Analysis (EDA)
2. Feature Engineering (tenure buckets, charge-per-month ratio)
3. Class Imbalance Handling using SMOTE
4. Trained & compared 3 models:
   - Logistic Regression
   - Random Forest
   - XGBoost (tuned with GridSearchCV)
5. SHAP for model explainability
6. Experiment tracking with MLflow

## Results

| Model | AUC-ROC |
|---|---|
| Logistic Regression | **0.8452** (Best) |
| Random Forest | 0.8268 |
| XGBoost (Tuned) | 0.8252 |

## Top Churn Drivers (SHAP)
1. **Contract Type** — Month-to-month customers churn the most
2. **Tenure** — Customers with less than 12 months at highest risk
3. **Monthly Charges** — Higher bills strongly linked to churn

## Business Impact
- Estimated monthly revenue at risk: $121,036
- Model identifies at-risk customers before they churn
- Targeting top 30% risk segment could save ~$1.2M/year

## Tech Stack
Python | scikit-learn | XGBoost | SHAP | MLflow | Pandas | NumPy | Matplotlib | Seaborn

## How to Run
```bash
# Install dependencies
pip install -r requirements.txt

# Launch Jupyter
jupyter notebook notebooks/churn_prediction.ipynb
```

## Project Structure
```
customer-churn-prediction/
├── data/
├── models/
├── notebooks/
│   └── churn_prediction.ipynb
├── confusion_matrix.png
├── shap_feature_importance.png
└── README.md
```
```

---

**Step 2 — Create requirements.txt**

Create another file called `requirements.txt` in the same folder and paste this:
```
pandas
numpy
matplotlib
seaborn
scikit-learn
xgboost
mlflow
shap
imbalanced-learn
joblib
jupyter
