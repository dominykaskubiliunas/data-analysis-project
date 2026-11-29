# Using main.py

`main.py` runs the same analysis as the notebook from the command line. It prints the results to the terminal and saves the figures and the final comparison table to `outputs/`.

Set up the environment first, as described in the [README](../README.md), and run the commands below from the project folder with the virtual environment activated.

## Quick start

Run all four parts and save the figures:

```powershell
python main.py
```

## Options

| Option | Default | Description |
|---|---|---|
| `--part {1,2,3,4,all}` | `all` | Which part to report on. |
| `--no-plots` | off | Do not save figures or the comparison table; only print results. |
| `--show` | off | Also open each figure in a window. The script pauses until you close the window. |
| `--output-dir PATH` | `outputs` | Folder where figures and the table are saved. It is created if it does not exist. |
| `-h`, `--help` | | Show the help text and exit. |

## Examples

Run only Part 1 (data exploration):

```powershell
python main.py --part 1
```

Run only Part 4 (neural network). Part 4 needs the results of Parts 2 and 3, so those run first without printing anything or saving their figures:

```powershell
python main.py --part 4
```

Print the results without writing any files:

```powershell
python main.py --no-plots
```

Look at the figures on screen while they are also saved:

```powershell
python main.py --show
```

Save the output somewhere else:

```powershell
python main.py --output-dir results\run1
```

## What each part prints and saves

| Part | Printed | Saved to the output folder |
|---|---|---|
| 1 – data exploration | Data summary, class balance, grouped statistics, top 10 correlations with the diagnosis | `part1_radius_histogram.png`, `part1_class_balance.png`, `part1_size_boxplots.png`, `part1_radius_texture_scatter.png` |
| 2 – logistic regression | Accuracy, confusion matrix, classification report, ROC-AUC, average precision | `part2_roc_pr_curves.png` |
| 3 – feature engineering and PCA | First rows of the engineered features, PCA summary, top loadings for PC1–PC3 | – |
| 4 – neural network | Split sizes, network architecture, number of parameters, comparison table on the test set | `part4_training_history.png`, `part4_comparison.csv`, `part4_confusion_matrices.png`, `part4_roc_pr_curves.png` |

Running the script again overwrites the files in the output folder.

## Changing settings

The random seed, split sizes, PCA variance threshold and neural network settings are in `src/config.py`. Edit that file and run `main.py` again; there are no command-line options for them.

## How it is organised

`main.py` only coordinates the run. Each part has a `run_part*` function that calls the `src/` package:

| Module | Responsibility |
|---|---|
| `src/config.py` | Paths and settings |
| `src/dataset.py` | Loading and cleaning the data, train/test split |
| `src/explore.py` | Summary statistics and Part 1 plots |
| `src/logistic.py` | Logistic regression model |
| `src/features.py` | Engineered features and PCA |
| `src/neural_net.py` | PyTorch network, training loop, predictions |
| `src/evaluate.py` | Metrics, model comparison and evaluation plots |
