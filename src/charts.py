"""Interactive Plotly and Matplotlib visualizations with clear titles and legends."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, plot_tree

from src.config import LABEL_NEEDS_REVIEW, LABEL_PASS, STUDYTIME_LABELS
from src.modeling import get_clean_transformed_feature_names

# Accessible, non-stigmatizing color palette
CATEGORY_COLORS: dict[str, str] = {
    LABEL_PASS: "#2A7B88",
    LABEL_NEEDS_REVIEW: "#D97706",
}


def plot_confusion_matrix(cm: np.ndarray, model_name: str) -> go.Figure:
    """Create an annotated confusion matrix heatmap for Pass vs Needs review."""
    labels = [LABEL_PASS, LABEL_NEEDS_REVIEW]
    text_values = [[str(int(val)) for val in row] for row in cm]

    fig = go.Figure(
        data=go.Heatmap(
            z=cm,
            x=labels,
            y=labels,
            text=text_values,
            texttemplate="%{text}",
            textfont={"size": 16},
            colorscale="Blues",
            showscale=True,
            colorbar={"title": "Students"},
            hovertemplate=(
                "Actual: %{y}<br>Predicted: %{x}<br>Count: %{z}<extra></extra>"
            ),
        )
    )
    fig.update_layout(
        title=f"Test Set Confusion Matrix — {model_name}",
        xaxis_title="Predicted Category",
        yaxis_title="Actual Category",
        yaxis={"autorange": "reversed"},
        height=380,
        margin={"l": 60, "r": 30, "t": 55, "b": 55},
    )
    return fig


def plot_classification_comparison(comparison_df: pd.DataFrame) -> go.Figure:
    """Create a grouped bar chart comparing classification models on the test set."""
    melted = comparison_df.melt(
        id_vars=["Model"],
        value_vars=[
            "Accuracy",
            "Precision (Needs review)",
            "Recall (Needs review)",
            "F1 (Needs review)",
        ],
        var_name="Metric",
        value_name="Score",
    )
    fig = px.bar(
        melted,
        x="Model",
        y="Score",
        color="Metric",
        barmode="group",
        title="Classification Model Comparison (Test Set)",
        range_y=[0, 1.05],
    )
    fig.update_layout(
        xaxis_title="Algorithm",
        yaxis_title="Score (0 to 1)",
        legend_title="Evaluation Metric",
        height=400,
        margin={"l": 50, "r": 30, "t": 55, "b": 55},
    )
    return fig


def plot_predicted_vs_actual(
    y_actual: pd.Series, y_pred: np.ndarray, model_name: str
) -> go.Figure:
    """Create a Predicted vs Actual G3 scatter plot with ideal y = x reference line."""
    df_plot = pd.DataFrame(
        {
            "Actual G3": y_actual.values,
            "Predicted G3": np.round(y_pred, 2),
        }
    )
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=df_plot["Actual G3"],
            y=df_plot["Predicted G3"],
            mode="markers",
            name="Test students",
            marker={"size": 9, "color": "#2A7B88", "opacity": 0.78},
            hovertemplate="Actual G3: %{x}<br>Predicted G3: %{y:.2f}<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[0, 20],
            y=[0, 20],
            mode="lines",
            name="Ideal prediction (Actual = Predicted)",
            line={"color": "#475569", "dash": "dash", "width": 2},
        )
    )
    fig.update_layout(
        title=f"Predicted vs. Actual Final Grade (G3) — {model_name}",
        xaxis_title="Actual G3 Grade (0–20)",
        yaxis_title="Predicted G3 Grade (0–20)",
        xaxis={"range": [-0.5, 20.5]},
        yaxis={"range": [-1.0, 21.0]},
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        height=430,
        margin={"l": 55, "r": 30, "t": 75, "b": 55},
    )
    return fig


def plot_feature_importances(
    importances_df: pd.DataFrame, model_name: str, top_n: int = 12
) -> go.Figure:
    """Plot top Decision Tree feature importances."""
    top_df = importances_df.head(top_n).sort_values(by="Importance", ascending=True)
    fig = px.bar(
        top_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title=f"Top Feature Importances — {model_name}",
        color_discrete_sequence=["#2A7B88"],
    )
    fig.update_layout(
        xaxis_title="Relative Importance",
        yaxis_title="Input Feature",
        height=max(300, 32 * len(top_df) + 100),
        margin={"l": 60, "r": 30, "t": 55, "b": 45},
    )
    return fig


def plot_decision_tree_figure(pipeline: Pipeline) -> plt.Figure:
    """Render a readable Matplotlib tree diagram for a fitted Decision Tree pipeline."""
    model = pipeline.named_steps["model"]
    feature_names = get_clean_transformed_feature_names(pipeline)

    depth = model.get_depth()
    fig_width = max(14, min(26, 4.5 * (depth + 1)))
    fig_height = max(6, min(14, 2.2 * (depth + 1)))

    fig, ax = plt.subplots(figsize=(fig_width, fig_height), dpi=150)
    class_names = (
        [str(c) for c in model.classes_]
        if isinstance(model, DecisionTreeClassifier)
        else None
    )
    plot_tree(
        model,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        proportion=False,
        impurity=False,
        fontsize=9,
        ax=ax,
    )
    ax.set_title("Decision Tree Structure (Readable Original Units)", fontsize=13, pad=12)
    fig.tight_layout()
    return fig


def plot_grade_distribution(df: pd.DataFrame, pass_threshold: int) -> go.Figure:
    """Histogram of final grades (G3) with a Pass threshold marker."""
    fig = px.histogram(
        df,
        x="G3",
        nbins=21,
        color="Predicted Category" if "Predicted Category" in df.columns else None,
        color_discrete_map=CATEGORY_COLORS,
        title="Distribution of Final Grades (G3)",
        barmode="overlay",
    )
    fig.add_vline(
        x=pass_threshold - 0.5,
        line_dash="dash",
        line_color="#1E293B",
        annotation_text=f"Pass threshold (G3 ≥ {pass_threshold})",
        annotation_position="top right",
    )
    fig.update_layout(
        xaxis_title="Final Grade G3 (0–20)",
        yaxis_title="Number of Students",
        legend_title="Category",
        height=380,
        margin={"l": 50, "r": 30, "t": 60, "b": 50},
    )
    return fig


def plot_category_breakdown(df: pd.DataFrame) -> go.Figure:
    """Bar chart of student counts by predicted support category."""
    counts = (
        df["Predicted Category"]
        .value_counts()
        .reindex([LABEL_PASS, LABEL_NEEDS_REVIEW], fill_value=0)
        .reset_index()
    )
    counts.columns = ["Predicted Category", "Students"]
    fig = px.bar(
        counts,
        x="Predicted Category",
        y="Students",
        color="Predicted Category",
        color_discrete_map=CATEGORY_COLORS,
        text="Students",
        title="Predicted Student Support Categories",
    )
    fig.update_traces(textposition="outside")
    fig.update_layout(
        xaxis_title="Predicted Category",
        yaxis_title="Number of Students",
        legend_title="Category",
        height=380,
        margin={"l": 50, "r": 30, "t": 60, "b": 50},
    )
    return fig


def plot_absences_by_category(df: pd.DataFrame) -> go.Figure:
    """Box plot comparing school absences across predicted categories."""
    fig = px.box(
        df,
        x="Predicted Category",
        y="absences",
        color="Predicted Category",
        color_discrete_map=CATEGORY_COLORS,
        points="all",
        title="School Absences by Predicted Category",
    )
    fig.update_layout(
        xaxis_title="Predicted Category",
        yaxis_title="Number of Absences",
        legend_title="Category",
        height=380,
        margin={"l": 50, "r": 30, "t": 60, "b": 50},
    )
    return fig


def plot_studytime_by_category(df: pd.DataFrame) -> go.Figure:
    """Grouped bar chart of weekly study time vs predicted category."""
    temp = df.copy()
    temp["Study Time"] = temp["studytime"].map(
        lambda v: STUDYTIME_LABELS.get(int(v), str(v)) if pd.notna(v) else "Unknown"
    )
    grouped = (
        temp.groupby(["Study Time", "Predicted Category"], as_index=False)
        .size()
        .rename(columns={"size": "Students"})
    )
    ordered_labels = [STUDYTIME_LABELS[k] for k in sorted(STUDYTIME_LABELS)]
    fig = px.bar(
        grouped,
        x="Study Time",
        y="Students",
        color="Predicted Category",
        color_discrete_map=CATEGORY_COLORS,
        barmode="group",
        category_orders={"Study Time": ordered_labels},
        title="Weekly Study Time vs. Predicted Category",
    )
    fig.update_layout(
        xaxis_title="Weekly Study Time",
        yaxis_title="Number of Students",
        legend_title="Category",
        height=380,
        margin={"l": 50, "r": 30, "t": 60, "b": 50},
    )
    return fig
