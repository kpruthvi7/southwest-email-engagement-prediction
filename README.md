[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-red)](https://southwest-email-engagement-prediction.streamlit.app/)
[![Python](https://img.shields.io/badge/Python-3.11-blue)](https://www.python.org/)

# Southwest Email Campaign Success Prediction

A local machine-learning case study using synthetic data. This is not actual
Southwest Airlines customer or campaign data.

## Project structure

- `data/raw/` - four input CSV tables
- `train_model.py` - merge, clean, train, compare and save models
- `app.py` - Streamlit prediction interface
- `models/` - saved best model and feature metadata (created after training)
- `reports/` - model comparison and IQR review (created after training)

## 1. Open the project

Open the `Southwest_Email_Prediction_Project` folder in VS Code.
Open the terminal in that folder (the folder containing `train_model.py`).

## 2. Install packages

```powershell
python -m pip install pandas numpy scikit-learn joblib streamlit
```

## 3. Train and compare models

```powershell
python train_model.py
```

This trains Logistic Regression, Decision Tree, Random Forest and Gradient
Boosting. It saves the best model based on ROC-AUC.

## 4. Start Streamlit

```powershell
python -m streamlit run app.py
```

## Missing-value treatment

- `days_since_last_flight`: zero for never-flown customers, with
  `has_flown_before` retained to distinguish them.
- `days_since_last_open` and `days_since_last_click`: missingness indicators
  are created; numerical median imputation is learned from training data only.
- Other numerical feature gaps: median imputation learned from training data.
- Categorical feature gaps: most-frequent (mode) imputation learned from
  training data.
- Missing target rows: dropped; the target is never imputed.
- `open_timestamp` missing for non-opens is an expected outcome and excluded
  from model features.
- IQR bounds are calculated and saved for review. Outliers are not automatically
  deleted or capped because high spend/flight values may be valid customers.

## Leakage prevention and evaluation

The model excludes `email_opened` from inputs, along with post-send outcomes
(`email_delivered`, `open_timestamp`, `email_clicked`) and identifiers. The
split is grouped by customer so the same customer does not appear in both
training and test sets.

## Important limitations

- The data is synthetic and generated for learning/demo purposes.
- Campaign send timestamps are not part of the supplied schema.
- The model is a demonstration and should not be used for real campaign
  decisions without real data, time-based validation and business review.

## Application Screenshots

### Dashboard Overview

![Dashboard Overview](screenshots/dashboard_overview.png)

### Customer ID Search

View individual customer profiles, historical email engagement and predicted email open probability for a selected campaign.

![Customer Prediction](screenshots/customer_prediction.png)

### Campaign-Based Customer Discovery

Identify and rank customers based on their predicted likelihood of opening a selected campaign email.

![Campaign Discovery](screenshots/campaign_discovery.png)
