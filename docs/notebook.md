# Using the notebook

`data_analysis_project.ipynb` walks through the analysis step by step, with explanations between the code cells. The code itself lives in the `src/` package; the notebook calls it and shows the tables and figures inline.

Set up the environment first, as described in the [README](../README.md).

## Opening the notebook

The notebook imports `src`, so it must be started **from the project folder** (the folder that contains `src/` and `main.py`).

### In the browser (Jupyter)

With the virtual environment activated:

```powershell
jupyter notebook data_analysis_project.ipynb
```

Jupyter opens in your browser. The kernel uses the Python of the active virtual environment, so all packages from `requirements.txt` are available.

### In VS Code

1. Open the project folder in VS Code.
2. Open `data_analysis_project.ipynb`.
3. Click **Select Kernel** (top right) and choose the `.venv` Python environment.

## Running it

Use **Run All** (or run the cells from top to bottom). The cells depend on variables created earlier, so running a cell out of order raises a `NameError`; in that case, run all cells from the top again.

## What the notebook contains

| Section | What it does | `src` modules used |
|---|---|---|
| **Part 1** – data exploration | Loads `breast_cancer/data.csv`, checks for missing values, drops the `id` and empty `Unnamed: 32` columns, and compares benign and malignant samples (class balance, box plots, grouped statistics, correlations, radius/texture scatter plot). | `dataset`, `explore` |
| **Part 2** – logistic regression | Splits the data into train and test sets (80/20, stratified) and trains a logistic regression on the 30 original features. Reports accuracy, confusion matrix, classification report, ROC-AUC and average precision, with ROC and precision-recall curves. | `dataset`, `logistic`, `evaluate` |
| **Part 3** – feature engineering and PCA | Adds engineered "progression" features, fits PCA on the training set (keeping 95% of the variance), and shows the largest loadings per component. | `features` |
| **Part 4** – neural network | Trains a small PyTorch network (one hidden layer with 4 neurons) on the PCA components, using a validation set for early stopping. Compares it with two logistic regressions on the same test set (confusion matrices, ROC and precision-recall curves, summary table). | `neural_net`, `logistic`, `evaluate` |

## Changing settings

Shared settings (random seed, test and validation sizes, PCA variance, network size, learning rate, number of epochs, figure size and colors) are in `src/config.py`. After editing it, **restart the kernel** and run all cells again, because Python only loads the module once per kernel session.

The same applies to any change in the `src/` code.

## Figures

The notebook only displays figures; it does not save them. To save every figure as a PNG in `outputs/`, run the pipeline from the command line instead (see [Using main.py](main.md)).
