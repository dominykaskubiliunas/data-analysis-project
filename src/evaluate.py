"""Metrics and evaluation plots shared by Parts 2 and 4. Plot functions return a Figure."""
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from .config import CLASS_NAMES


def print_classification_results(y_true, y_pred):
    print("Accuracy:", round(accuracy_score(y_true, y_pred), 3))
    print("\nConfusion matrix:\n", confusion_matrix(y_true, y_pred))
    print("\nClassification report:\n", classification_report(y_true, y_pred, target_names=CLASS_NAMES))


def test_metrics(y_true, proba, threshold=0.5):
    """Threshold-based and ranking metrics for one model's malignant probabilities."""
    pred = (proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred).ravel()
    return {
        "Accuracy": accuracy_score(y_true, pred),
        "Precision (malignant)": precision_score(y_true, pred),
        "Recall (malignant)": recall_score(y_true, pred),
        "F1 (malignant)": f1_score(y_true, pred),
        "ROC-AUC": roc_auc_score(y_true, proba),
        "Average precision": average_precision_score(y_true, proba),
        "Log loss": log_loss(y_true, proba),
        "False negatives": fn,
        "False positives": fp,
    }


def compare_models(y_true, probabilities):
    """Metrics table with one column per model. `probabilities` maps model name -> probabilities."""
    return pd.DataFrame({name: test_metrics(y_true, proba) for name, proba in probabilities.items()})


def plot_roc_pr(y_true, probabilities, title_suffix=""):
    """ROC and precision-recall curves for one or more models."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    for name, proba in probabilities.items():
        fpr, tpr, _ = roc_curve(y_true, proba)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC = {roc_auc_score(y_true, proba):.3f})")
        precision, recall, _ = precision_recall_curve(y_true, proba)
        axes[1].plot(recall, precision, label=f"{name} (AP = {average_precision_score(y_true, proba):.3f})")

    axes[0].plot([0, 1], [0, 1], "k--", label="Random classifier")
    axes[0].set_title(f"ROC curve{title_suffix}")
    axes[0].set_xlabel("False positive rate")
    axes[0].set_ylabel("True positive rate (recall)")
    axes[0].legend()

    axes[1].set_title(f"Precision-recall curve{title_suffix}")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend()

    fig.tight_layout()
    return fig


def plot_confusion_matrices(y_true, probabilities, threshold=0.5):
    """One confusion matrix per model, side by side."""
    fig, axes = plt.subplots(1, len(probabilities), figsize=(6 * len(probabilities), 5), squeeze=False)

    for ax, (name, proba) in zip(axes[0], probabilities.items()):
        cm = confusion_matrix(y_true, proba >= threshold)
        ax.imshow(cm, cmap="Blues")
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=16,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks([0, 1], CLASS_NAMES)
        ax.set_yticks([0, 1], CLASS_NAMES)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(name)

    fig.suptitle("Confusion matrices on the test set")
    fig.tight_layout()
    return fig


def plot_training_history(history, best_epoch):
    """Loss and accuracy per epoch for the training and validation sets."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history["epoch"], history["train_loss"], label="Train loss")
    axes[0].plot(history["epoch"], history["val_loss"], label="Validation loss")
    axes[0].axvline(best_epoch, color="grey", linestyle="--", label=f"Best epoch ({best_epoch})")
    axes[0].set_title("Loss during training")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Binary cross-entropy")
    axes[0].legend()

    axes[1].plot(history["epoch"], history["train_accuracy"], label="Train accuracy")
    axes[1].plot(history["epoch"], history["val_accuracy"], label="Validation accuracy")
    axes[1].axvline(best_epoch, color="grey", linestyle="--", label=f"Best epoch ({best_epoch})")
    axes[1].set_title("Accuracy during training")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Accuracy")
    axes[1].set_ylim(0.5, 1.02)
    axes[1].legend()

    fig.tight_layout()
    return fig
