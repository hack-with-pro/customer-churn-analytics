"""
main.py - Customer Churn Analysis Pipeline
==========================================
Run this to execute the complete analysis:
    python main.py

Generates:
  - 16 interactive Plotly charts in outputs/charts/
  - 4 trained models + scaler in outputs/models/
  - Console output with all insights
"""
import sys
import time
from src.data_prep import load_data, clean_data, engineer_features, prepare_model_data
from src.eda import run_all_eda
from src.modeling import train_and_evaluate
from src.business_insights import revenue_impact_analysis, print_recommendations


def main():
    start = time.time()
    print("=" * 60)
    print("  CUSTOMER CHURN ANALYTICS PIPELINE")
    print("  End-to-End Business Analysis")
    print("=" * 60)

    # Step 1: Load & Understand
    df = load_data()
    print(f"\nDataset shape: {df.shape}")
    print(f"Churn distribution:\n{df['Churn Label'].value_counts()}")
    print(f"Churn rate: {df['Churn Label'].value_counts(normalize=True)['Yes']:.1%}")

    # Step 2: Clean
    df = clean_data(df)

    # Step 3: Feature Engineering
    df = engineer_features(df)

    # Step 4: EDA
    run_all_eda(df)

    # Step 5: Model Building & Evaluation
    X, y = prepare_model_data(df)
    results, models, scaler, features = train_and_evaluate(X, y)

    # Step 6: Business Insights
    metrics = revenue_impact_analysis(df)
    print_recommendations()

    elapsed = time.time() - start
    print(f"\n{'=' * 60}")
    print(f"  PIPELINE COMPLETE in {elapsed:.1f}s")
    print(f"  Charts: outputs/charts/ (16 interactive HTML files)")
    print(f"  Models: outputs/models/ (4 models + scaler)")
    print(f"{'=' * 60}")
    print(f"\n  Next: Run the Streamlit dashboard:")
    print(f"  streamlit run dashboard.py")


if __name__ == "__main__":
    main()
