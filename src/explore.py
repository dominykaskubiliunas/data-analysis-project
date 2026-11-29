"""Part 1: exploratory analysis. Plot functions return a matplotlib Figure."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from .config import CLASS_COLORS
from .dataset import TARGET, TARGET_CODE

SELECTED_FEATURES = ["radius_mean", "texture_mean", "perimeter_mean", "area_mean", "concavity_mean"]


def summary(raw):
    """Shape, missing values and label counts of the raw data."""
    return {
        "shape": raw.shape,
        "missing_values": int(raw.isna().sum().sum()),
        "labels": raw[TARGET].unique().tolist(),
        "counts": raw[TARGET].value_counts(),
    }


def print_summary(raw):
    info = summary(raw)
    print("Dataset shape:", info["shape"])
    print("Missing values:", info["missing_values"])
    print("Diagnosis labels:", info["labels"])
    print("\nDiagnosis counts:")
    print(info["counts"])


def class_counts(data):
    return data[TARGET].value_counts().reindex(["B", "M"])


def grouped_summary(data, features=SELECTED_FEATURES):
    """Mean and median of selected features, grouped by diagnosis."""
    return data.groupby(TARGET)[features].agg(["mean", "median"])


def correlations(data):
    """Absolute correlation of every numeric feature with the 0/1 diagnosis, highest first."""
    analysis_data = data.copy()
    analysis_data[TARGET_CODE] = analysis_data[TARGET].map({"B": 0, "M": 1})
    return (
        analysis_data.select_dtypes(include="number")
        .corr()[TARGET_CODE]
        .drop(TARGET_CODE)
        .abs()
        .sort_values(ascending=False)
    )


def plot_radius_histogram(data):
    fig, ax = plt.subplots()
    ax.hist(data["radius_mean"])
    ax.set_title("Distribution of mean radius")
    ax.set_xlabel("Mean radius")
    ax.set_ylabel("Number of samples")
    return fig


def plot_class_balance(data):
    fig, ax = plt.subplots()
    class_counts(data).plot(kind="bar", color=[CLASS_COLORS["B"], CLASS_COLORS["M"]], ax=ax)
    ax.set_title("Diagnosis counts")
    ax.set_xlabel("Diagnosis")
    ax.set_ylabel("Number of samples")
    ax.tick_params(axis="x", rotation=0)
    return fig


def plot_size_boxplots(data):
    """Compare the most interpretable size measurements by diagnosis."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    data.boxplot(column="radius_mean", by=TARGET, ax=axes[0])
    axes[0].set_title("Mean radius by diagnosis")
    axes[0].set_xlabel("Diagnosis")
    axes[0].set_ylabel("Radius")

    data.boxplot(column="area_worst", by=TARGET, ax=axes[1])
    axes[1].set_title("Worst area by diagnosis")
    axes[1].set_xlabel("Diagnosis")
    axes[1].set_ylabel("Area")
    fig.suptitle("")
    fig.tight_layout()
    return fig


def plot_radius_texture_scatter(data):
    """Mean radius vs mean texture, colored by diagnosis."""
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.scatter(
        data["radius_mean"],
        data["texture_mean"],
        c=data[TARGET].map(CLASS_COLORS),
        alpha=0.7,
        edgecolors="white",
        linewidths=0.4,
    )
    ax.set_xlabel("Mean radius")
    ax.set_ylabel("Mean texture")
    ax.set_title("Mean radius and texture by diagnosis")
    ax.legend(handles=[
        Line2D([], [], marker="o", linestyle="", color=CLASS_COLORS["B"], label="Benign"),
        Line2D([], [], marker="o", linestyle="", color=CLASS_COLORS["M"], label="Malignant"),
    ])
    return fig
