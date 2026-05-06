"""
eda.py - Exploratory Data Analysis with premium Plotly visualizations.

Generates 10 interactive HTML charts covering churn distribution, contract
analysis, tenure, charges, churn reasons, CLTV, services, payment methods,
correlations, and geographic patterns.
"""
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import pandas as pd
import numpy as np
from src.config import COLORS, CHURN_COLORS, PALETTE_SEQ, CHARTS_DIR, style_figure
import os


def _save(fig, name):
    """Write a Plotly figure to an interactive HTML file."""
    path = os.path.join(CHARTS_DIR, f"{name}.html")
    fig.write_html(path)
    print(f"  -> Saved {name}.html")


def plot_churn_distribution(df):
    """Donut chart showing churn vs retained."""
    counts = df["Churn Label"].value_counts()
    fig = go.Figure(go.Pie(
        labels=counts.index, values=counts.values,
        hole=0.55, marker=dict(colors=CHURN_COLORS),
        textinfo="label+percent", textfont=dict(size=14),
    ))
    fig.add_annotation(text=f"{counts.get('Yes',0)}", font=dict(size=28, color=COLORS["churned"]),
                       showarrow=False, y=0.55)
    fig.add_annotation(text="Churned", font=dict(size=12, color=COLORS["text"]),
                       showarrow=False, y=0.42)
    _save(style_figure(fig, "Customer Churn Distribution"), "01_churn_distribution")


def plot_churn_by_contract(df):
    """Stacked bar chart - churn rate by contract type."""
    ct = pd.crosstab(df["Contract"], df["Churn Label"], normalize="index") * 100
    fig = go.Figure()
    for i, col in enumerate(["No", "Yes"]):
        if col in ct.columns:
            fig.add_trace(go.Bar(
                name="Retained" if col == "No" else "Churned",
                x=ct.index, y=ct[col],
                marker_color=CHURN_COLORS[i],
                text=[f"{v:.1f}%" for v in ct[col]], textposition="inside",
            ))
    fig.update_layout(barmode="stack")
    _save(style_figure(fig, "Churn Rate by Contract Type"), "02_churn_by_contract")


def plot_tenure_distribution(df):
    """Histogram of tenure for churned vs retained."""
    fig = go.Figure()
    for label, color in zip(["No", "Yes"], CHURN_COLORS):
        subset = df[df["Churn Label"] == label]
        fig.add_trace(go.Histogram(
            x=subset["Tenure Months"], name="Retained" if label == "No" else "Churned",
            marker_color=color, opacity=0.7, nbinsx=30,
        ))
    fig.update_layout(barmode="overlay")
    _save(style_figure(fig, "Tenure Distribution by Churn Status"), "03_tenure_distribution")


def plot_monthly_charges(df):
    """Violin plot of monthly charges by churn status."""
    fig = go.Figure()
    for label, color, name in zip(["No", "Yes"], CHURN_COLORS, ["Retained", "Churned"]):
        fig.add_trace(go.Violin(
            y=df[df["Churn Label"] == label]["Monthly Charges"],
            name=name, marker_color=color, box_visible=True,
            meanline_visible=True, opacity=0.7,
        ))
    _save(style_figure(fig, "Monthly Charges Distribution by Churn"), "04_monthly_charges")


def plot_churn_reasons(df):
    """Horizontal bar chart of top churn reasons."""
    reasons = df[df["Churn Label"] == "Yes"]["Churn Reason"].value_counts().head(15)
    fig = go.Figure(go.Bar(
        y=reasons.index[::-1], x=reasons.values[::-1],
        orientation="h", marker=dict(
            color=reasons.values[::-1],
            colorscale=[[0, COLORS["primary"]], [1, COLORS["churned"]]],
        ),
        text=reasons.values[::-1], textposition="outside",
    ))
    _save(style_figure(fig, "Top 15 Reasons Customers Leave", h=600), "05_churn_reasons")


def plot_cltv_analysis(df):
    """Box plot of CLTV by churn status and segment distribution."""
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("CLTV by Churn Status", "Churn Rate by CLTV Segment"))
    for label, color, name in zip(["No", "Yes"], CHURN_COLORS, ["Retained", "Churned"]):
        fig.add_trace(go.Box(
            y=df[df["Churn Label"] == label]["CLTV"],
            name=name, marker_color=color,
        ), row=1, col=1)

    if "CLTV Segment" in df.columns:
        ct = pd.crosstab(df["CLTV Segment"], df["Churn Label"], normalize="index") * 100
        if "Yes" in ct.columns:
            fig.add_trace(go.Bar(
                x=ct.index.astype(str), y=ct["Yes"],
                marker_color=COLORS["accent"], name="Churn Rate %",
                text=[f"{v:.1f}%" for v in ct["Yes"]], textposition="outside",
            ), row=1, col=2)
    _save(style_figure(fig, "Customer Lifetime Value Analysis", h=450), "06_cltv_analysis")


def plot_services_impact(df):
    """Churn rate by number of services and internet type."""
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Churn Rate by # Services", "Churn Rate by Internet Type"))
    if "Num Services" in df.columns:
        ct = df.groupby("Num Services")["Churn"].mean() * 100
        fig.add_trace(go.Bar(
            x=ct.index, y=ct.values, marker_color=COLORS["primary"],
            text=[f"{v:.1f}%" for v in ct.values], textposition="outside", name="Churn %",
        ), row=1, col=1)

    ct2 = pd.crosstab(df["Internet Service"], df["Churn Label"], normalize="index") * 100
    if "Yes" in ct2.columns:
        fig.add_trace(go.Bar(
            x=ct2.index, y=ct2["Yes"], marker_color=COLORS["secondary"],
            text=[f"{v:.1f}%" for v in ct2["Yes"]], textposition="outside", name="Churn %",
        ), row=1, col=2)
    _save(style_figure(fig, "Service Impact on Churn"), "07_services_impact")


def plot_payment_analysis(df):
    """Churn rate by payment method."""
    ct = pd.crosstab(df["Payment Method"], df["Churn Label"], normalize="index") * 100
    if "Yes" in ct.columns:
        ct_sorted = ct.sort_values("Yes", ascending=True)
        fig = go.Figure(go.Bar(
            y=ct_sorted.index, x=ct_sorted["Yes"], orientation="h",
            marker=dict(color=ct_sorted["Yes"],
                        colorscale=[[0, COLORS["retained"]], [1, COLORS["churned"]]]),
            text=[f"{v:.1f}%" for v in ct_sorted["Yes"]], textposition="outside",
        ))
        _save(style_figure(fig, "Churn Rate by Payment Method"), "08_payment_analysis")


def plot_correlation_heatmap(df):
    """Correlation matrix of numeric features."""
    num_cols = ["Tenure Months", "Monthly Charges", "Total Charges", "CLTV", "Churn"]
    if "Num Services" in df.columns:
        num_cols.append("Num Services")
    corr = df[num_cols].corr()
    fig = go.Figure(go.Heatmap(
        z=corr.values, x=corr.columns, y=corr.columns,
        colorscale="RdBu_r", zmid=0, text=np.round(corr.values, 2),
        texttemplate="%{text}", textfont=dict(size=11),
    ))
    _save(style_figure(fig, "Feature Correlation Matrix"), "09_correlation_heatmap")


def plot_geographic_churn(df):
    """Churn rate by city (top 30 cities with >= 20 customers)."""
    city_stats = df.groupby("City").agg(
        churn_rate=("Churn", "mean"),
        total=("Churn", "count"),
        lat=("Latitude", "mean"),
        lon=("Longitude", "mean"),
    ).reset_index()
    city_stats["churn_pct"] = city_stats["churn_rate"] * 100
    top = city_stats[city_stats["total"] >= 20].nlargest(30, "churn_pct")
    fig = go.Figure(go.Bar(
        x=top["City"], y=top["churn_pct"],
        marker=dict(color=top["churn_pct"],
                    colorscale=[[0, COLORS["retained"]], [1, COLORS["churned"]]],
                    colorbar=dict(title="Churn %")),
        text=[f"{v:.1f}%" for v in top["churn_pct"]], textposition="outside",
    ))
    fig.update_xaxes(tickangle=45)
    _save(style_figure(fig, "Top 30 Cities by Churn Rate (min 20 customers)", h=550), "10_geographic_churn")


def run_all_eda(df):
    """Generate all EDA visualizations."""
    print("\n" + "="*60)
    print("EXPLORATORY DATA ANALYSIS")
    print("="*60)
    plot_churn_distribution(df)
    plot_churn_by_contract(df)
    plot_tenure_distribution(df)
    plot_monthly_charges(df)
    plot_churn_reasons(df)
    plot_cltv_analysis(df)
    plot_services_impact(df)
    plot_payment_analysis(df)
    plot_correlation_heatmap(df)
    plot_geographic_churn(df)
    print(f"\n[EDA] All 10 charts saved to outputs/charts/")
