"""
modeling.py - Model training, evaluation, comparison, and persistence.

Trains four classifiers (Logistic Regression, Decision Tree, Random Forest,
XGBoost) on SMOTE-balanced data, evaluates with stratified cross-validation,
saves models and scaler to outputs/models/, and generates comparison charts.
"""
import os
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "1")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve, confusion_matrix,
)
from imblearn.over_sampling import SMOTE
import joblib
from src.config import COLORS, CHURN_COLORS, PALETTE_SEQ, CHARTS_DIR, MODELS_DIR, style_figure


def train_and_evaluate(X, y):
    """Full modeling pipeline: split, SMOTE, train 4 models, evaluate.

    Returns:
        results: dict of metric dicts per model
        models: dict of fitted model objects
        scaler: fitted StandardScaler
        feature_names: list of feature column names
    """
    print("\n" + "=" * 60)
    print("MODEL BUILDING & EVALUATION")
    print("=" * 60)

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n[SPLIT] Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")
    print(f"[SPLIT] Churn rate - Train: {y_train.mean():.1%}, Test: {y_test.mean():.1%}")

    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Apply SMOTE
    smote = SMOTE(random_state=42)
    X_train_sm, y_train_sm = smote.fit_resample(X_train_scaled, y_train)
    print(f"[SMOTE] Before: {len(y_train)} -> After: {len(y_train_sm)}")
    print(f"[SMOTE] Balanced: {pd.Series(y_train_sm).value_counts().to_dict()}")

    # Define models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=8, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=200, max_depth=12, random_state=42, n_jobs=1),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.1,
                                  random_state=42, eval_metric="logloss", verbosity=0, n_jobs=1),
    }

    results = {}
    roc_data = {}

    for name, model in models.items():
        print(f"\n--- {name} ---")
        model.fit(X_train_sm, y_train_sm)
        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred)
        rec = recall_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, y_prob)

        # Cross-validation
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(model, X_train_sm, y_train_sm, cv=cv, scoring="f1")

        results[name] = {
            "Accuracy": acc, "Precision": prec, "Recall": rec,
            "F1-Score": f1, "ROC-AUC": auc, "CV F1 Mean": cv_scores.mean(),
            "CV F1 Std": cv_scores.std(),
        }
        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_data[name] = (fpr, tpr, auc)

        cm = confusion_matrix(y_test, y_pred)
        print(f"  Accuracy:  {acc:.4f}")
        print(f"  Precision: {prec:.4f}")
        print(f"  Recall:    {rec:.4f}")
        print(f"  F1-Score:  {f1:.4f}")
        print(f"  ROC-AUC:   {auc:.4f}")
        print(f"  CV F1:     {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f})")
        print(f"  Confusion: TN={cm[0][0]}, FP={cm[0][1]}, FN={cm[1][0]}, TP={cm[1][1]}")

        # Save model
        joblib.dump(model, os.path.join(MODELS_DIR, f"{name.lower().replace(' ', '_')}.pkl"))

    # Save scaler and feature names for dashboard reuse
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))
    joblib.dump(X.columns.tolist(), os.path.join(MODELS_DIR, "feature_names.pkl"))

    # Generate comparison charts
    _plot_model_comparison(results)
    _plot_roc_curves(roc_data)
    _plot_confusion_matrices(models, X_test_scaled, y_test)
    _plot_feature_importance(models, X.columns)

    # Return best model info
    results_df = pd.DataFrame(results).T
    best_model = results_df["F1-Score"].idxmax()
    print(f"\n[BEST] Best model by F1-Score: {best_model}")

    return results, models, scaler, X.columns.tolist()


def _plot_model_comparison(results):
    """Bar chart comparing all models across metrics."""
    df = pd.DataFrame(results).T
    metrics = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    fig = go.Figure()
    for i, metric in enumerate(metrics):
        fig.add_trace(go.Bar(
            name=metric, x=df.index, y=df[metric],
            marker_color=PALETTE_SEQ[i],
            text=[f"{v:.3f}" for v in df[metric]], textposition="outside",
        ))
    fig.update_layout(barmode="group", yaxis=dict(range=[0, 1.15]))
    style_figure(fig, "Model Performance Comparison", h=500)
    fig.write_html(os.path.join(CHARTS_DIR, "11_model_comparison.html"))
    print("  -> Saved 11_model_comparison.html")


def _plot_roc_curves(roc_data):
    """ROC curves for all models."""
    fig = go.Figure()
    for i, (name, (fpr, tpr, auc)) in enumerate(roc_data.items()):
        fig.add_trace(go.Scatter(
            x=fpr, y=tpr, name=f"{name} (AUC={auc:.3f})",
            line=dict(color=PALETTE_SEQ[i], width=2),
        ))
    fig.add_trace(go.Scatter(
        x=[0, 1], y=[0, 1], name="Random",
        line=dict(color="gray", dash="dash", width=1), showlegend=False,
    ))
    fig.update_layout(xaxis_title="False Positive Rate", yaxis_title="True Positive Rate")
    style_figure(fig, "ROC Curves - All Models")
    fig.write_html(os.path.join(CHARTS_DIR, "12_roc_curves.html"))
    print("  -> Saved 12_roc_curves.html")


def _plot_confusion_matrices(models, X_test, y_test):
    """Confusion matrices for all models."""
    names = list(models.keys())
    fig = make_subplots(rows=1, cols=4, subplot_titles=names,
                        horizontal_spacing=0.08)
    for i, (name, model) in enumerate(models.items()):
        y_pred = model.predict(X_test)
        cm = confusion_matrix(y_test, y_pred)
        labels = [["TN", "FP"], ["FN", "TP"]]
        text = [[f"{labels[r][c]}<br>{cm[r][c]}" for c in range(2)] for r in range(2)]
        fig.add_trace(go.Heatmap(
            z=cm, text=text, texttemplate="%{text}",
            colorscale=[[0, COLORS["bg_card"]], [1, COLORS["primary"]]],
            showscale=False, x=["Pred No", "Pred Yes"], y=["Actual No", "Actual Yes"],
        ), row=1, col=i + 1)
    style_figure(fig, "Confusion Matrices", h=380)
    fig.write_html(os.path.join(CHARTS_DIR, "13_confusion_matrices.html"))
    print("  -> Saved 13_confusion_matrices.html")


def _plot_feature_importance(models, feature_names):
    """Feature importance from Random Forest and XGBoost."""
    fig = make_subplots(rows=1, cols=2,
                        subplot_titles=("Random Forest", "XGBoost"))
    for i, name in enumerate(["Random Forest", "XGBoost"]):
        model = models[name]
        imp = model.feature_importances_
        idx = np.argsort(imp)[-15:]
        fig.add_trace(go.Bar(
            y=[str(feature_names[j])[:25] for j in idx],
            x=imp[idx], orientation="h",
            marker_color=PALETTE_SEQ[i + 2], name=name,
            text=[f"{v:.3f}" for v in imp[idx]], textposition="outside",
        ), row=1, col=i + 1)
    style_figure(fig, "Top 15 Most Important Features", h=550)
    fig.write_html(os.path.join(CHARTS_DIR, "14_feature_importance.html"))
    print("  -> Saved 14_feature_importance.html")
