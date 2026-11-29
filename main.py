"""Entry point: run the breast cancer analysis from the command line.

Examples:
    python main.py                # run all four parts, save figures to outputs/
    python main.py --part 4       # run Part 4 only (Parts 2 and 3 run quietly first)
    python main.py --no-plots     # print results without saving figures
    python main.py --show         # also open each figure in a window
"""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt

from src import config, dataset, evaluate, explore, features, logistic, neural_net


def parse_args():
    parser = argparse.ArgumentParser(description="Breast cancer diagnosis analysis (Parts 1-4).")
    parser.add_argument(
        "--part", choices=["1", "2", "3", "4", "all"], default="all",
        help="which part to report on (default: all)",
    )
    parser.add_argument("--no-plots", action="store_true", help="do not save figures")
    parser.add_argument("--show", action="store_true", help="open each figure in a window")
    parser.add_argument(
        "--output-dir", type=Path, default=config.OUTPUT_DIR,
        help=f"where figures and tables are saved (default: {config.OUTPUT_DIR})",
    )
    return parser.parse_args()


class Figures:
    """Saves and/or shows figures depending on the command-line options."""

    def __init__(self, output_dir, save, show):
        self.output_dir = Path(output_dir)
        self.save = save
        self.show = show
        if save:
            self.output_dir.mkdir(parents=True, exist_ok=True)

    def handle(self, fig, name):
        if self.save:
            path = self.output_dir / f"{name}.png"
            fig.savefig(path, dpi=150, bbox_inches="tight")
            print(f"  [figure saved: {path}]")
        if self.show:
            plt.show()
        plt.close(fig)


def heading(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def run_part1(raw, data, figures):
    heading("Part 1: data exploration")
    explore.print_summary(raw)
    print("\nClass balance:\n", explore.class_counts(data))
    print("\nMean and median of selected features by diagnosis:\n", explore.grouped_summary(data))
    print("\nTop 10 features by absolute correlation with diagnosis:\n", explore.correlations(data).head(10))

    figures.handle(explore.plot_radius_histogram(data), "part1_radius_histogram")
    figures.handle(explore.plot_class_balance(data), "part1_class_balance")
    figures.handle(explore.plot_size_boxplots(data), "part1_size_boxplots")
    figures.handle(explore.plot_radius_texture_scatter(data), "part1_radius_texture_scatter")


def run_part2(data, figures, report=True):
    X, y = dataset.features_and_target(data)
    X_train, X_test, y_train, y_test = dataset.train_test(X, y)
    model = logistic.train_logistic(X_train, y_train)
    y_pred = model.predict(X_test)
    y_score = model.predict_proba(X_test)[:, 1]

    if report:
        heading("Part 2: logistic regression on the 30 original features")
        print("Evaluation on the held-out test set:\n")
        evaluate.print_classification_results(y_test, y_pred)
        metrics = evaluate.test_metrics(y_test, y_score)
        print("ROC-AUC:", round(metrics["ROC-AUC"], 3))
        print("Average precision:", round(metrics["Average precision"], 3))
        figures.handle(
            evaluate.plot_roc_pr(y_test, {"Logistic regression": y_score}),
            "part2_roc_pr_curves",
        )

    return {"y_test": y_test, "y_score": y_score}


def run_part3(data, report=True):
    data = features.add_engineered_features(data)
    X, y = dataset.features_and_target(data)
    X_train, X_test, y_train, y_test = dataset.train_test(X, y)
    pca_pipeline, X_train_pca = features.fit_pca(X_train)

    if report:
        heading("Part 3: engineered features and PCA")
        print("Engineered features (first rows):\n", data[features.ENGINEERED_FEATURES].head(), "\n")
        features.print_pca_summary(pca_pipeline, X_train.shape[1])
        print()
        features.print_top_loadings(features.pca_loadings(pca_pipeline, X_train.columns))

    return {
        "pca_pipeline": pca_pipeline,
        "X_train_pca": X_train_pca,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test,
    }


def run_part4(part2, part3, figures, output_dir, save_tables):
    heading("Part 4: neural network on the PCA components")

    X_test_pca = part3["pca_pipeline"].transform(part3["X_test"])
    X_train_nn, X_val_nn, y_train_nn, y_val_nn = neural_net.validation_split(
        part3["X_train_pca"], part3["y_train"]
    )
    y_test_nn = part3["y_test"].to_numpy()

    print("Train samples:     ", X_train_nn.shape[0])
    print("Validation samples:", X_val_nn.shape[0])
    print("Test samples:      ", X_test_pca.shape[0])
    print("Network inputs (principal components):", X_train_nn.shape[1], "\n")

    nn_model, history, best_epoch = neural_net.train_network(X_train_nn, y_train_nn, X_val_nn, y_val_nn)
    print(nn_model)
    print("Trainable parameters:", neural_net.count_parameters(nn_model))
    figures.handle(evaluate.plot_training_history(history, best_epoch), "part4_training_history")

    # Logistic regression on the same PCA components, to separate the effect of
    # the inputs (engineered features + PCA) from the effect of the hidden layer.
    logreg_pca = logistic.train_logistic(X_train_nn, y_train_nn, scale=False)

    test_probabilities = {
        "Neural network (PCA)": neural_net.predict_proba(nn_model, X_test_pca),
        "Logistic regression (Part 2)": part2["y_score"],
        "Logistic regression (PCA)": logreg_pca.predict_proba(X_test_pca)[:, 1],
    }
    comparison = evaluate.compare_models(y_test_nn, test_probabilities)
    print("\nComparison on the test set:\n")
    print(comparison.round(3).to_string())

    if save_tables:
        path = Path(output_dir) / "part4_comparison.csv"
        comparison.round(4).to_csv(path)
        print(f"  [table saved: {path}]")

    figures.handle(evaluate.plot_confusion_matrices(y_test_nn, test_probabilities), "part4_confusion_matrices")
    figures.handle(
        evaluate.plot_roc_pr(y_test_nn, test_probabilities, title_suffix=" (test set)"),
        "part4_roc_pr_curves",
    )


def main():
    args = parse_args()
    if not args.show:
        plt.switch_backend("Agg")  # no windows; figures are only saved
    plt.rcParams["figure.figsize"] = config.FIGURE_SIZE

    figures = Figures(args.output_dir, save=not args.no_plots, show=args.show)
    selected = {"1", "2", "3", "4"} if args.part == "all" else {args.part}

    raw = dataset.load_raw()
    data = dataset.clean(raw)

    if "1" in selected:
        run_part1(raw, data, figures)

    # Part 4 builds on the results of Parts 2 and 3, so they run (quietly) when needed.
    part2 = part3 = None
    if selected & {"2", "4"}:
        part2 = run_part2(data, figures, report="2" in selected)
    if selected & {"3", "4"}:
        part3 = run_part3(data, report="3" in selected)
    if "4" in selected:
        run_part4(part2, part3, figures, args.output_dir, save_tables=not args.no_plots)


if __name__ == "__main__":
    main()
