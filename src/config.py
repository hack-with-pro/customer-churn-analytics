"""
config.py - Shared configuration, color palette, and plot styling for the entire project.
"""
import os
import warnings

# Suppress known non-critical warnings (convergence, future deprecations)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

# === Paths ===
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH = os.path.join(BASE_DIR, "Telco_customer_churn.xlsx")
CHARTS_DIR = os.path.join(BASE_DIR, "outputs", "charts")
MODELS_DIR = os.path.join(BASE_DIR, "outputs", "models")
os.makedirs(CHARTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# === Premium Color Palette ===
COLORS = {
    "churned": "#EF4444",
    "retained": "#10B981",
    "primary": "#667EEA",
    "secondary": "#764BA2",
    "accent": "#F59E0B",
    "bg_dark": "#0F172A",
    "bg_card": "#1E293B",
    "text": "#E2E8F0",
    "grid": "#334155",
}

CHURN_COLORS = [COLORS["retained"], COLORS["churned"]]

PALETTE_SEQ = [
    "#667EEA", "#764BA2", "#F59E0B", "#EF4444",
    "#10B981", "#06B6D4", "#EC4899", "#8B5CF6",
]

# === Plot template ===
PLOTLY_TEMPLATE = "plotly_dark"

# === Feature lists ===
CAT_FEATURES = [
    "Gender", "Senior Citizen", "Partner", "Dependents",
    "Phone Service", "Multiple Lines", "Internet Service",
    "Online Security", "Online Backup", "Device Protection",
    "Tech Support", "Streaming TV", "Streaming Movies",
    "Contract", "Paperless Billing", "Payment Method",
]

NUM_FEATURES = ["Tenure Months", "Monthly Charges", "Total Charges", "CLTV"]

TARGET = "Churn Label"


def style_figure(fig, title, h=500):
    """Apply consistent premium dark theme to any Plotly figure.

    Centralised styling ensures all charts across the pipeline
    and dashboard share the same visual language.
    """
    fig.update_layout(
        template=PLOTLY_TEMPLATE,
        title=dict(text=title, font=dict(size=20, color=COLORS["text"])),
        paper_bgcolor=COLORS["bg_dark"],
        plot_bgcolor=COLORS["bg_dark"],
        font=dict(color=COLORS["text"], family="Inter, sans-serif"),
        height=h,
        margin=dict(t=60, b=40, l=50, r=30),
    )
    return fig
