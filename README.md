# Customer Churn Analytics

A data analytics portfolio project that explores telecom customer churn, identifies business drivers, estimates revenue at risk, and uses predictive models to support retention decisions.

This project is positioned for Data Analyst interviews: the main focus is insight generation, dashboard storytelling, and business recommendations. Machine learning is included as supporting analysis, not as an overly complex ML engineering system.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-red) ![Analytics](https://img.shields.io/badge/Focus-Data%20Analytics-green)

## Business Problem

Customer churn causes recurring revenue loss for telecom companies. This project answers three practical business questions:

1. Which customer groups are most likely to churn?
2. What are the main churn drivers?
3. How much revenue is at risk, and where should retention efforts focus first?

## Key Results

| Metric | Value |
|---|---:|
| Total Customers | 7,043 |
| Churned Customers | 1,869 |
| Churn Rate | 26.5% |
| Monthly Revenue at Risk | $139,130 |
| Projected Annual Savings | $417,392 if 25% of at-risk revenue is retained |
| Best Supporting Model | Random Forest, F1: 0.628, AUC: 0.847 |

## Project Structure

```text
customer-churn-analysis/
|-- main.py                  # Runs the full analysis pipeline
|-- dashboard.py             # Interactive Streamlit dashboard
|-- requirements.txt         # Python dependencies
|-- Telco_customer_churn.xlsx # Dataset: 7,043 customers, 33 raw columns
|-- src/
|   |-- config.py            # Shared paths, feature lists, colors, plot styling
|   |-- data_prep.py         # Data loading, cleaning, feature engineering
|   |-- eda.py               # Exploratory analysis charts
|   |-- modeling.py          # Baseline and comparison models
|   `-- business_insights.py # Revenue impact and recommendations
`-- outputs/
    |-- charts/              # 16 interactive HTML charts
    `-- models/              # Saved trained models, scaler, feature names
```

## Quick Start

```bash
pip install -r requirements.txt
python main.py
streamlit run dashboard.py
```

Run `python main.py` first to generate model artifacts and charts. The dashboard loads pre-trained models from `outputs/models/` for instant startup.

## Analysis Pipeline

1. Load the telecom churn dataset with customer demographics, services, billing, churn status, CLTV, and churn reasons.
2. Clean key fields such as `Total Charges`, standardize binary labels, and create the churn target.
3. Engineer five business-friendly features: `Tenure Group`, `Charge Level`, `CLTV Segment`, `Avg Monthly Spend`, and `Num Services`.
4. Generate exploratory charts for churn distribution, contract type, tenure, payment method, churn reasons, CLTV, geography, and risk segments.
5. Train a simple baseline model and compare it with tree-based models.
6. Translate the findings into revenue impact and retention recommendations.

## Key Insights

- Month-to-month customers churn far more often than one-year and two-year contract customers.
- Early-tenure customers, especially customers in the first 0-6 months, are a major risk group.
- The top individual churn reason is support experience: `Attitude of support person`.
- Competitor-related reasons are also a major churn theme when grouped together.
- Electronic check customers show higher churn than other payment methods.
- High-value churned customers represent about $42,426/month in at-risk revenue.

## Supporting Model Results

| Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.743 | 0.511 | 0.773 | 0.615 | 0.847 |
| Decision Tree | 0.757 | 0.533 | 0.701 | 0.605 | 0.823 |
| **Random Forest** | **0.776** | **0.562** | **0.711** | **0.628** | **0.847** |
| XGBoost | 0.778 | 0.576 | 0.615 | 0.595 | 0.842 |

For the interview story, Logistic Regression can be described as the baseline and Random Forest as the best supporting model by F1-score. Decision Tree and XGBoost are comparison models.

## Interview Talking Point

I used customer data to identify churn patterns, quantify revenue risk, build an interactive dashboard, and test predictive models to support retention decisions. The strongest business actions are improving early customer onboarding, reducing month-to-month churn, addressing support experience issues, and prioritizing high-value customers for retention.

## Technologies

- Python: pandas, numpy, scikit-learn, XGBoost, imbalanced-learn
- Visualization: Plotly
- Dashboard: Streamlit
- Data source: Telco customer churn Excel dataset
