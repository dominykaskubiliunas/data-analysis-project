"""Part 2: logistic regression classifier."""
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def train_logistic(X_train, y_train, scale=True):
    """Fit logistic regression, by default with feature standardization in front of it.

    Use scale=False for inputs that are already standardized, such as PCA components.
    """
    steps = [("scaler", StandardScaler())] if scale else []
    steps.append(("classifier", LogisticRegression(max_iter=5000)))
    model = Pipeline(steps)
    model.fit(X_train, y_train)
    return model
