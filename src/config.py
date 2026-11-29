"""Shared paths and settings used by every part of the analysis."""
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "breast_cancer" / "data.csv"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# Reproducibility and data splits
SEED = 42
TEST_SIZE = 0.2  # share of all samples held out for the final test
VAL_SIZE = 0.2   # share of the training set used for validation in Part 4

# Part 3: PCA keeps enough components to explain this share of the variance
PCA_VARIANCE = 0.95

# Part 4: neural network (best settings found on the validation set)
N_HIDDEN = 4
LEARNING_RATE = 0.01
WEIGHT_DECAY = 0.001
BATCH_SIZE = 32
MAX_EPOCHS = 300
PATIENCE = 30

# Plotting
FIGURE_SIZE = (12, 8)
CLASS_COLORS = {"B": "#4C78A8", "M": "#E45756"}
CLASS_NAMES = ["Benign", "Malignant"]
