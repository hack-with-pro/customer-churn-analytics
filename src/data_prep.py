"""
data_prep.py - Data loading, cleaning, and feature engineering.
"""
import pandas as pd
import numpy as np
from src.config import DATA_PATH, CAT_FEATURES, NUM_FEATURES


def load_data():
    """Load and return the raw dataset."""
    df = pd.read_excel(DATA_PATH)
    print(f"[DATA] Loaded {df.shape[0]} rows x {df.shape[1]} columns")
    return df


def clean_data(df):
    """Clean the dataset: fix types, handle missing values, encode binary cols."""
    df = df.copy()

    # Convert Total Charges to numeric
    df["Total Charges"] = pd.to_numeric(df["Total Charges"], errors="coerce")

    # Fill missing Total Charges with median
    df["Total Charges"].fillna(df["Total Charges"].median(), inplace=True)

    # Standardize Senior Citizen to Yes/No
    if df["Senior Citizen"].dtype in ["int64", "float64"]:
        df["Senior Citizen"] = df["Senior Citizen"].map({1: "Yes", 0: "No"})

    # Create binary churn target
    df["Churn"] = df["Churn Label"].map({"Yes": 1, "No": 0})

    # Churn Reason is NaN for non-churned customers (expected)
    exclude = ["Churn Reason"]
    missing = df.drop(columns=exclude, errors="ignore").isnull().sum().sum()
    print(f"[CLEAN] Missing values remaining (excl Churn Reason): {missing}")
    return df


def engineer_features(df):
    """Create new features for better model performance."""
    df = df.copy()

    # Tenure groups
    bins = [0, 6, 12, 24, 48, 72, np.inf]
    labels = ["0-6m", "6-12m", "1-2yr", "2-4yr", "4-6yr", "6+yr"]
    df["Tenure Group"] = pd.cut(df["Tenure Months"], bins=bins, labels=labels)

    # Monthly Charges bins
    df["Charge Level"] = pd.cut(
        df["Monthly Charges"],
        bins=[0, 35, 65, 90, np.inf],
        labels=["Low", "Medium", "High", "Premium"],
    )

    # CLTV segments
    df["CLTV Segment"] = pd.cut(
        df["CLTV"],
        bins=[0, 3000, 5000, np.inf],
        labels=["Low Value", "Medium Value", "High Value"],
    )

    # Average monthly spend = Total / Tenure
    df["Avg Monthly Spend"] = np.where(
        df["Tenure Months"] > 0,
        df["Total Charges"] / df["Tenure Months"],
        df["Monthly Charges"],
    )

    # Number of services subscribed
    service_cols = [
        "Phone Service", "Multiple Lines", "Internet Service",
        "Online Security", "Online Backup", "Device Protection",
        "Tech Support", "Streaming TV", "Streaming Movies",
    ]
    df["Num Services"] = df[service_cols].apply(
        lambda row: sum(1 for v in row if v not in ["No", "No internet service", "No phone service"]),
        axis=1,
    )

    print(f"[FEAT] Engineered 5 new features. Total columns: {df.shape[1]}")
    return df


def prepare_model_data(df):
    """Encode categorical features and return X, y for modeling."""
    feature_cols = CAT_FEATURES + NUM_FEATURES + ["Num Services", "Avg Monthly Spend"]
    model_df = df[feature_cols + ["Churn"]].copy()

    # One-hot encode categoricals
    model_df = pd.get_dummies(model_df, columns=CAT_FEATURES, drop_first=True)

    # Ensure all numeric
    for col in model_df.columns:
        model_df[col] = pd.to_numeric(model_df[col], errors="coerce")
    model_df.fillna(0, inplace=True)

    X = model_df.drop("Churn", axis=1)
    y = model_df["Churn"]
    print(f"[PREP] Model data: {X.shape[0]} samples, {X.shape[1]} features")
    return X, y
