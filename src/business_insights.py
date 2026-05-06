"""
business_insights.py - Revenue impact analysis and actionable recommendations.

Quantifies monthly revenue at risk, total revenue lost, projected savings
from retention efforts, and produces two summary charts (revenue dashboard
and churn risk matrix).
"""
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from src.config import COLORS, CHURN_COLORS, PALETTE_SEQ, CHARTS_DIR, style_figure
import os


def revenue_impact_analysis(df):
    """Calculate and visualize revenue at risk from churn.

    Returns:
        dict with total_customers, churn_count, churn_rate,
        monthly_rev_at_risk, total_rev_lost, annual_savings_25pct.
    """
    print("\n" + "=" * 60)
    print("BUSINESS INSIGHTS & REVENUE IMPACT")
    print("=" * 60)

    churned = df[df["Churn Label"] == "Yes"]
    retained = df[df["Churn Label"] == "No"]

    # Key metrics
    total_customers = len(df)
    churn_count = len(churned)
    churn_rate = churn_count / total_customers * 100
    monthly_rev_at_risk = churned["Monthly Charges"].sum()
    total_rev_lost = churned["Total Charges"].sum()
    avg_cltv_churned = churned["CLTV"].mean()
    avg_cltv_retained = retained["CLTV"].mean()

    print(f"\n--- KEY BUSINESS METRICS ---")
    print(f"  Total Customers:        {total_customers:,}")
    print(f"  Churned Customers:      {churn_count:,} ({churn_rate:.1f}%)")
    print(f"  Monthly Revenue at Risk: ${monthly_rev_at_risk:,.2f}")
    print(f"  Total Revenue Lost:      ${total_rev_lost:,.2f}")
    print(f"  Avg CLTV (Churned):      ${avg_cltv_churned:,.0f}")
    print(f"  Avg CLTV (Retained):     ${avg_cltv_retained:,.0f}")

    # Revenue at risk by segment
    if "CLTV Segment" in df.columns:
        seg = churned.groupby("CLTV Segment").agg(
            count=("Churn", "count"),
            monthly_loss=("Monthly Charges", "sum"),
            avg_cltv=("CLTV", "mean"),
        ).reset_index()
        print(f"\n--- REVENUE RISK BY CLTV SEGMENT ---")
        for _, r in seg.iterrows():
            print(f"  {r['CLTV Segment']}: {r['count']} customers, "
                  f"${r['monthly_loss']:,.0f}/mo at risk, Avg CLTV ${r['avg_cltv']:,.0f}")

    # Retention savings estimate
    retention_rate = 0.25  # if we retain 25% of at-risk customers
    savings = monthly_rev_at_risk * retention_rate * 12
    print(f"\n--- PROJECTED SAVINGS ---")
    print(f"  If we retain just 25% of at-risk customers:")
    print(f"  Annual savings: ${savings:,.2f}")

    # Plot revenue impact dashboard
    _plot_revenue_dashboard(df, churned, retained, monthly_rev_at_risk, savings)
    _plot_churn_risk_segments(df)

    return {
        "total_customers": total_customers,
        "churn_count": churn_count,
        "churn_rate": churn_rate,
        "monthly_rev_at_risk": monthly_rev_at_risk,
        "total_rev_lost": total_rev_lost,
        "annual_savings_25pct": savings,
    }


def _plot_revenue_dashboard(df, churned, retained, monthly_risk, savings):
    """Revenue impact overview chart with 4 subplots."""
    fig = make_subplots(
        rows=2, cols=2,
        subplot_titles=(
            "Revenue at Risk by Contract Type",
            "Avg Monthly Charges: Churned vs Retained",
            "Churn Cost by Tenure Group",
            "Projected Annual Savings",
        ),
        vertical_spacing=0.15, horizontal_spacing=0.1,
    )

    # Chart 1: Revenue at risk by contract
    rev_contract = churned.groupby("Contract")["Monthly Charges"].sum().sort_values()
    fig.add_trace(go.Bar(
        x=rev_contract.index, y=rev_contract.values,
        marker_color=[PALETTE_SEQ[i] for i in range(len(rev_contract))],
        text=[f"${v:,.0f}" for v in rev_contract.values], textposition="outside",
        showlegend=False,
    ), row=1, col=1)

    # Chart 2: Avg charges comparison
    fig.add_trace(go.Bar(
        x=["Retained", "Churned"],
        y=[retained["Monthly Charges"].mean(), churned["Monthly Charges"].mean()],
        marker_color=CHURN_COLORS,
        text=[f"${v:.2f}" for v in [retained["Monthly Charges"].mean(), churned["Monthly Charges"].mean()]],
        textposition="outside", showlegend=False,
    ), row=1, col=2)

    # Chart 3: Revenue loss by tenure group
    if "Tenure Group" in churned.columns:
        ten = churned.groupby("Tenure Group", observed=True)["Monthly Charges"].sum().reset_index()
        fig.add_trace(go.Bar(
            x=ten["Tenure Group"].astype(str), y=ten["Monthly Charges"],
            marker_color=COLORS["accent"],
            text=[f"${v:,.0f}" for v in ten["Monthly Charges"]], textposition="outside",
            showlegend=False,
        ), row=2, col=1)

    # Chart 4: Savings waterfall
    fig.add_trace(go.Bar(
        x=["Monthly Risk", "25% Retention", "Annual Savings"],
        y=[monthly_risk, monthly_risk * 0.25, savings],
        marker_color=[COLORS["churned"], COLORS["accent"], COLORS["retained"]],
        text=[f"${v:,.0f}" for v in [monthly_risk, monthly_risk * 0.25, savings]],
        textposition="outside", showlegend=False,
    ), row=2, col=2)

    style_figure(fig, "Revenue Impact Dashboard", h=700)
    fig.write_html(os.path.join(CHARTS_DIR, "15_revenue_impact.html"))
    print("  -> Saved 15_revenue_impact.html")


def _plot_churn_risk_segments(df):
    """Risk matrix: tenure vs charges colored by churn rate."""
    if "Tenure Group" not in df.columns or "Charge Level" not in df.columns:
        return
    pivot = df.pivot_table(values="Churn", index="Charge Level",
                           columns="Tenure Group", aggfunc="mean", observed=True) * 100
    fig = go.Figure(go.Heatmap(
        z=pivot.values, x=pivot.columns.astype(str), y=pivot.index.astype(str),
        colorscale=[[0, COLORS["retained"]], [0.5, COLORS["accent"]], [1, COLORS["churned"]]],
        text=np.round(pivot.values, 1), texttemplate="%{text}%",
        colorbar=dict(title="Churn %"),
    ))
    fig.update_layout(xaxis_title="Tenure Group", yaxis_title="Charge Level")
    style_figure(fig, "Churn Risk Matrix: Charge Level x Tenure", h=450)
    fig.write_html(os.path.join(CHARTS_DIR, "16_risk_matrix.html"))
    print("  -> Saved 16_risk_matrix.html")


def print_recommendations():
    """Print actionable business recommendations to console."""
    print("\n" + "=" * 60)
    print("ACTIONABLE RECOMMENDATIONS")
    print("=" * 60)
    recs = [
        "1. OFFER ANNUAL CONTRACTS: Month-to-month customers churn 3-4x more. "
        "Incentivize switching to yearly plans with 10-15% discounts.",
        "2. NEW CUSTOMER ONBOARDING: Customers in 0-6 month tenure are highest risk. "
        "Implement a 90-day engagement program with check-ins.",
        "3. SUPPORT EXPERIENCE: 'Attitude of support person' is the top individual churn reason. "
        "Improve support quality, callbacks, and complaint resolution.",
        "4. BUNDLE SERVICES: Customers with fewer services churn more. "
        "Offer discounted bundles (Internet + Security + Backup).",
        "5. ELECTRONIC CHECK RISK: Customers paying via electronic check churn most. "
        "Incentivize auto-pay or credit card payments.",
        "6. COMPETITIVE PRESSURE: Competitor-related reasons are a major churn theme. "
        "Use targeted loyalty offers where price, speed, or data is the issue.",
        "7. HIGH-VALUE RETENTION: Focus retention on high-CLTV customers first. "
        "A dedicated account manager for top 20% by CLTV.",
    ]
    for r in recs:
        print(f"  {r}")
