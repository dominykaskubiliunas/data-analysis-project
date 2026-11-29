"""Part 3: engineered features and PCA."""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import PCA_VARIANCE

ENGINEERED_FEATURES = [
    "radius_progression",
    "texture_progression",
    "concavity_progression",
    "compactness_progression",
    "size_irregularity",
]


def add_engineered_features(data):
    """Add tumor progression ratios (worst / mean) and a size-irregularity feature.

    Divisions by zero give NaN or infinity, which are replaced by 0.
    """
    data = data.copy()
    data["radius_progression"] = data["radius_worst"] / data["radius_mean"].replace(0, np.nan)
    data["texture_progression"] = data["texture_worst"] / data["texture_mean"].replace(0, np.nan)
    data["concavity_progression"] = data["concavity_worst"] / data["concavity_mean"].replace(0, np.nan)
    data["compactness_progression"] = data["compactness_worst"] / data["compactness_mean"].replace(0, np.nan)
    data["size_irregularity"] = data["area_worst"] / data["radius_worst"].pow(2).replace(0, np.nan)
    return data.replace([np.inf, -np.inf], np.nan).fillna(0)


def fit_pca(X_train, variance=PCA_VARIANCE):
    """Standardize and fit PCA on the training set only.

    Returns the fitted pipeline and the transformed training data.
    """
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("pca", PCA(n_components=variance)),
    ])
    X_train_pca = pipeline.fit_transform(X_train)
    return pipeline, X_train_pca


def pca_summary(pipeline, n_features):
    pca = pipeline.named_steps["pca"]
    return {
        "features_before": n_features,
        "components_after": pca.n_components_,
        "features_reduced": n_features - pca.n_components_,
        "percentage_reduction": round((1 - pca.n_components_ / n_features) * 100, 2),
        "explained_variance": round(pca.explained_variance_ratio_.sum() * 100, 2),
    }


def print_pca_summary(pipeline, n_features):
    info = pca_summary(pipeline, n_features)
    print("Features before PCA:", info["features_before"])
    print("Components after PCA:", info["components_after"])
    print("Features reduced:", info["features_reduced"])
    print("Percentage reduction:", info["percentage_reduction"], "%")
    print("Explained variance:", info["explained_variance"], "%")


def pca_loadings(pipeline, feature_names):
    """Loadings table: one row per feature, one column per principal component."""
    pca = pipeline.named_steps["pca"]
    return pd.DataFrame(
        pca.components_.T,
        index=feature_names,
        columns=[f"PC{i + 1}" for i in range(pca.n_components_)],
    )


def print_top_loadings(loadings, components=("PC1", "PC2", "PC3"), n=10):
    for component in components:
        print(f"Top features for {component}:")
        print(loadings[component].abs().sort_values(ascending=False).head(n))
        print()
