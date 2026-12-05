"""
Southwest Airlines Email Campaign Success Prediction
Synthetic case-study data only; not actual Southwest Airlines customer data.

Run from the project root:
    python train_model.py
"""

from pathlib import Path
import json
import warnings

import joblib
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GroupShuffleSplit
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
)
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier

warnings.filterwarnings("ignore", category=FutureWarning)

PROJECT_DIR = Path(__file__).resolve().parent
DATA_DIR = PROJECT_DIR / "data" / "raw"
MODEL_DIR = PROJECT_DIR / "models"
REPORT_DIR = PROJECT_DIR / "reports"
MODEL_DIR.mkdir(exist_ok=True)
REPORT_DIR.mkdir(exist_ok=True)

RANDOM_STATE = 42
TARGET = "email_opened"


def load_and_merge_data():
    """Load the four CSV tables and join them without multiplying rows."""
    customers = pd.read_csv(DATA_DIR / "customers.csv")
    engagement = pd.read_csv(DATA_DIR / "customer_email_engagement.csv")
    campaigns = pd.read_csv(DATA_DIR / "campaigns.csv")
    responses = pd.read_csv(DATA_DIR / "email_responses.csv")

    df = responses.merge(
        customers, on="customer_id", how="left", validate="many_to_one"
    )
    df = df.merge(
        engagement, on="customer_id", how="left", validate="many_to_one"
    )
    df = df.merge(
        campaigns, on="campaign_id", how="left", validate="many_to_one"
    )

    print("\n========== SOURCE TABLES ==========")
    print("Customers:", customers.shape)
    print("Customer email engagement:", engagement.shape)
    print("Campaigns:", campaigns.shape)
    print("Email responses:", responses.shape)
    print("\nCombined dataset:", df.shape)

    return df


def clean_and_prepare_features(df):
    """
    Apply meaning-aware missing-value handling and create pre-send features.

    Do not use post-send information such as delivery, open timestamp,
    click outcome, or the target itself as model input.
    """
    df = df.copy()

    # The two missing engagement recency fields mean that no prior event
    # was recorded. Keep that information in explicit indicator columns.
    df["no_previous_open_recorded"] = (
        df["days_since_last_open"].isna().astype(int)
    )
    df["no_previous_click_recorded"] = (
        df["days_since_last_click"].isna().astype(int)
    )

    # For model input, the numeric imputer below fills these missing recency
    # values with the training-set median. The indicator columns preserve
    # the fact that the customer had no previous open/click record.

    # Drop records with missing target only; never impute the outcome.
    before = len(df)
    df = df.dropna(subset=[TARGET]).copy()
    if len(df) != before:
        print(f"Dropped {before - len(df)} rows with missing target.")

    # Validate binary target.
    df = df[df[TARGET].isin([0, 1])].copy()
    df[TARGET] = df[TARGET].astype(int)

    # A never-flown customer has no meaningful flight recency.
    # In the updated customer file, days_since_last_flight is already 0
    # for never-flown customers; retain has_flown_before to distinguish them.
    if "days_since_last_flight" in df.columns:
        df.loc[df["has_flown_before"] == 0, "days_since_last_flight"] = 0

    # Only information available before the email is sent is permitted.
    # Exclude identifiers, outcomes, timestamps, delivery status and
    # click/open results to prevent target leakage.
    excluded_columns = [
        "interaction_id",
        "customer_id",
        "campaign_id",
        "campaign_name",
        "email_sent",
        "email_delivered",
        "email_opened",
        "open_timestamp",
        "email_clicked",
        "first_ticket_booked_date",
        "last_flight_date",
    ]

    feature_columns = [
        col for col in df.columns if col not in excluded_columns + [TARGET]
    ]

    X = df[feature_columns].copy()
    y = df[TARGET].copy()
    groups = df["customer_id"].copy()

    # Identify column types from the actual merged dataset.
    categorical_features = X.select_dtypes(include=["object", "category"]).columns.tolist()
    numerical_features = X.select_dtypes(include=["number", "bool"]).columns.tolist()

    # IQR is used as a diagnostic, not as an automatic deletion rule.
    # Extreme spend/flight values may represent legitimate high-value customers.
    numeric_for_iqr = [
        c for c in numerical_features
        if X[c].nunique(dropna=True) > 10
    ]
    iqr_rows = []
    for col in numeric_for_iqr:
        series = pd.to_numeric(X[col], errors="coerce").dropna()
        if series.empty:
            continue
        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        count = int(((series < lower) | (series > upper)).sum())
        iqr_rows.append({
            "column": col,
            "lower_IQR_bound": float(lower),
            "upper_IQR_bound": float(upper),
            "potential_outlier_count": count,
        })

    iqr_report = pd.DataFrame(iqr_rows)
    iqr_report.to_csv(REPORT_DIR / "iqr_outlier_review.csv", index=False)

    # Numerical missing values: median is robust to skew and outliers.
    # Categorical missing values: most frequent category (mode).
    # Scaling is useful for Logistic Regression; tree models can use the
    # same transformed data for a consistent comparison.
    numeric_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median", add_indicator=False)),
        ("scaler", StandardScaler()),
    ])

    categorical_pipeline = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("numeric", numeric_pipeline, numerical_features),
            ("categorical", categorical_pipeline, categorical_features),
        ],
        remainder="drop",
    )

    print("\n========== MISSING VALUE REVIEW ==========")
    missing = df[feature_columns].isna().sum()
    missing = missing[missing > 0].sort_values(ascending=False)
    if missing.empty:
        print("No missing values in selected features.")
    else:
        print(missing.to_string())
    print("\nImputation plan:")
    print("- Numeric features: median (learned from training data only)")
    print("- Categorical features: mode / most frequent (training data only)")
    print("- Missing previous-open/click recency: median + missingness indicator")
    print("- Never-flown days_since_last_flight: 0, with has_flown_before indicator")
    print("- Missing target: drop; never impute target")
    print("- IQR: report potential outliers; do not automatically delete valid customers")

    print("\nPotential IQR outliers (review only):")
    if iqr_report.empty:
        print("No eligible numeric columns for IQR review.")
    else:
        print(iqr_report.to_string(index=False))

    return X, y, groups, preprocessor, numerical_features, categorical_features


def main():
    df = load_and_merge_data()

    print("\n========== DATA QUALITY CHECKS ==========")
    print("Missing customer IDs after merge:", int(df["age"].isna().sum()))
    print("Missing campaign names after merge:", int(df["campaign_type"].isna().sum()))
    print("Duplicate interaction IDs:", int(df["interaction_id"].duplicated().sum()))
    print("Missing target values:", int(df[TARGET].isna().sum()))
    print("Invalid target values:", int((~df[TARGET].isin([0, 1])).sum()))

    print("\nTarget distribution:")
    print(df[TARGET].value_counts())
    print((df[TARGET].value_counts(normalize=True) * 100).round(2).astype(str) + "%")

    X, y, groups, preprocessor, numeric_cols, categorical_cols = clean_and_prepare_features(df)

    # Split by customer, not by individual email row. A customer cannot
    # appear in both train and test, giving a stricter unseen-customer test.
    splitter = GroupShuffleSplit(
        n_splits=1, test_size=0.20, random_state=RANDOM_STATE
    )
    train_idx, test_idx = next(splitter.split(X, y, groups=groups))

    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    print("\n========== TRAIN / TEST SPLIT ==========")
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Training customers:", groups.iloc[train_idx].nunique())
    print("Testing customers:", groups.iloc[test_idx].nunique())

    models = {
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8, min_samples_leaf=20,
            class_weight="balanced", random_state=RANDOM_STATE
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=80, max_depth=14, min_samples_leaf=5,
            max_samples=0.60, class_weight="balanced_subsample",
            random_state=RANDOM_STATE, n_jobs=-1
        ),
        "Gradient Boosting": GradientBoostingClassifier(
            n_estimators=60, learning_rate=0.05,
            max_depth=2, subsample=0.80, random_state=RANDOM_STATE
        ),
    }

    results = []
    fitted_pipelines = {}

    print("\n========== MODEL TRAINING ==========")
    for name, estimator in models.items():
        pipeline = Pipeline(steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ])

        pipeline.fit(X_train, y_train)
        predictions = pipeline.predict(X_test)

        if hasattr(pipeline, "predict_proba"):
            probabilities = pipeline.predict_proba(X_test)[:, 1]
            auc = roc_auc_score(y_test, probabilities)
        else:
            auc = np.nan

        row = {
            "Model": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(y_test, predictions, zero_division=0),
            "Recall": recall_score(y_test, predictions, zero_division=0),
            "F1": f1_score(y_test, predictions, zero_division=0),
            "ROC_AUC": auc,
        }
        results.append(row)
        fitted_pipelines[name] = pipeline

        print(f"\n{name}")
        print(classification_report(y_test, predictions, zero_division=0))
        print("Confusion matrix:")
        print(confusion_matrix(y_test, predictions))

    results_df = pd.DataFrame(results).sort_values(
        by="ROC_AUC", ascending=False
    )
    results_df.to_csv(REPORT_DIR / "model_comparison.csv", index=False)

    print("\n========== MODEL COMPARISON ==========")
    print(results_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    best_name = results_df.iloc[0]["Model"]
    best_pipeline = fitted_pipelines[best_name]

    # Save model and metadata required by Streamlit.
    joblib.dump(best_pipeline, MODEL_DIR / "best_model.joblib")

    metadata = {
        "best_model_name": best_name,
        "target": TARGET,
        "feature_columns": X.columns.tolist(),
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "class_labels": {"0": "Not opened", "1": "Opened"},
        "note": (
            "Synthetic Southwest Airlines case-study dataset. "
            "Predictions are for demonstration and are not actual airline results."
        ),
    }
    with open(MODEL_DIR / "model_metadata.json", "w", encoding="utf-8") as file:
        json.dump(metadata, file, indent=4)

    print("\nBest model:", best_name)
    print("Saved model to:", MODEL_DIR / "best_model.joblib")
    print("Saved comparison to:", REPORT_DIR / "model_comparison.csv")
    print("\nTraining completed. Start the dashboard with:")
    print("streamlit run app.py")


if __name__ == "__main__":
    main()
