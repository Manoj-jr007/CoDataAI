
import json
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path


def visualize_results(
    dataset_path,
    importance_path="reports/feature_importance.csv",
    evaluation_path="reports/cv_model_evaluation.json",
    output_dir="reports/visualizations"
):

    dataset_path = Path(dataset_path)
    importance_path = Path(importance_path)
    evaluation_path = Path(evaluation_path)
    output_dir = Path(output_dir)

    print("\n========== VISUALIZATION AGENT ==========")

    # 1. Validate input files
    required_files = [
        dataset_path,
        importance_path,
        evaluation_path
    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    # 2. Create output directory
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 3. Load datasets and reports
    df = pd.read_csv(dataset_path)

    importance_df = pd.read_csv(
        importance_path
    )

    with open(
        evaluation_path,
        "r",
        encoding="utf-8"
    ) as report_file:

        evaluation_report = json.load(
            report_file
        )

    print("\nDataset shape:", df.shape)

    # 4. Identify churn target
    if "Churn" in df.columns:
        target_column = "Churn"

    elif "churn" in df.columns:
        target_column = "churn"

    else:
        raise ValueError(
            "Churn target column not found."
        )

    churn_values = (
        df[target_column]
        .astype(str)
        .str.strip()
        .str.lower()
    )

    valid_targets = {"yes", "no"}

    if not set(churn_values.unique()).issubset(
        valid_targets
    ):
        raise ValueError(
            "Unexpected values found in Churn column."
        )

    # Convert churn into binary values
    churn_binary = churn_values.eq("yes").astype(int)

    df["_churn_binary"] = churn_binary

    # Store generated chart paths
    chart_paths = {}

    # Helper function to save charts
    def save_chart(fig, filename):

        chart_path = (
            output_dir / filename
        )

        fig.savefig(
            chart_path,
            dpi=300,
            bbox_inches="tight"
        )

        plt.close(fig)

        chart_paths[filename] = str(
            chart_path
        )

        print("Chart saved:", chart_path)

    # -------------------------------------------------
    # CHART 1: CHURN DISTRIBUTION
    # -------------------------------------------------

    print("\nCreating churn distribution chart...")

    churn_counts = (
        churn_values.value_counts()
        .reindex(["no", "yes"], fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(8, 5))

    bars = ax.bar(
        ["No Churn", "Churn"],
        churn_counts.values
    )

    ax.set_title("Customer Churn Distribution")

    ax.set_xlabel("Customer Status")

    ax.set_ylabel("Number of Customers")

    ax.bar_label(
        bars,
        padding=3
    )

    save_chart(
        fig,
        "churn_distribution.png"
    )

    # -------------------------------------------------
    # CHART 2: CHURN BY CONTRACT
    # -------------------------------------------------

    print("\nCreating contract churn chart...")

    if "Contract" in df.columns:

        contract_rates = (
            df.groupby(
                "Contract",
                dropna=False
            )["_churn_binary"]
            .mean()
            .mul(100)
            .sort_values(ascending=False)
        )

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        bars = ax.bar(
            contract_rates.index.astype(str),
            contract_rates.values
        )

        ax.set_title(
            "Customer Churn Rate by Contract"
        )

        ax.set_xlabel("Contract Type")

        ax.set_ylabel("Churn Rate (%)")

        ax.bar_label(
            bars,
            fmt="%.1f%%",
            padding=3
        )

        ax.set_ylim(
            0,
            min(
                100,
                float(contract_rates.max()) + 12
            )
        )

        save_chart(
            fig,
            "churn_by_contract.png"
        )

    # -------------------------------------------------
    # CHART 3: CHURN BY TENURE GROUP
    # -------------------------------------------------

    print("\nCreating tenure churn chart...")

    if "tenure_group" in df.columns:

        tenure_rates = (
            df.groupby(
                "tenure_group",
                observed=False
            )["_churn_binary"]
            .mean()
            .mul(100)
        )

        tenure_order = [
            "New",
            "Short-term",
            "Medium-term",
            "Long-term"
        ]

        tenure_rates = tenure_rates.reindex(
            tenure_order
        ).dropna()

        fig, ax = plt.subplots(
            figsize=(9, 5)
        )

        bars = ax.bar(
            tenure_rates.index.astype(str),
            tenure_rates.values
        )

        ax.set_title(
            "Customer Churn Rate by Tenure Group"
        )

        ax.set_xlabel("Tenure Group")

        ax.set_ylabel("Churn Rate (%)")

        ax.bar_label(
            bars,
            fmt="%.1f%%",
            padding=3
        )

        ax.set_ylim(
            0,
            min(
                100,
                float(tenure_rates.max()) + 12
            )
        )

        save_chart(
            fig,
            "churn_by_tenure_group.png"
        )

    # -------------------------------------------------
    # CHART 4: FEATURE IMPORTANCE
    # -------------------------------------------------

    print("\nCreating feature importance chart...")

    required_importance_columns = [
        "feature",
        "f1_importance_mean"
    ]

    for column in required_importance_columns:

        if column not in importance_df.columns:

            raise ValueError(
                f"Missing importance column: {column}"
            )

    importance_df["f1_importance_mean"] = (
        pd.to_numeric(
            importance_df["f1_importance_mean"],
            errors="coerce"
        )
    )

    importance_df = importance_df.dropna(
        subset=["f1_importance_mean"]
    )

    top_features = (
        importance_df
        .nlargest(
            10,
            "f1_importance_mean"
        )
        .sort_values(
            "f1_importance_mean",
            ascending=True
        )
    )

    fig, ax = plt.subplots(
        figsize=(10, 7)
    )

    bars = ax.barh(
        top_features["feature"],
        top_features["f1_importance_mean"]
    )

    ax.set_title(
        "Top 10 Features - Permutation Importance"
    )

    ax.set_xlabel(
        "Mean Decrease in F1-score"
    )

    ax.set_ylabel(
        "Feature"
    )

    ax.bar_label(
        bars,
        fmt="%.4f",
        padding=3
    )

    save_chart(
        fig,
        "feature_importance.png"
    )

    # -------------------------------------------------
    # CHART 5: CROSS-VALIDATION MODEL COMPARISON
    # -------------------------------------------------

    print("\nCreating model comparison chart...")

    cv_results = evaluation_report.get(
        "cross_validation_results",
        {}
    )

    if not cv_results:

        raise ValueError(
            "Cross-validation results not found."
        )

    model_names = []
    f1_means = []
    f1_stds = []

    for model_name, metrics in cv_results.items():

        if "f1" not in metrics:
            continue

        model_names.append(
            model_name
        )

        f1_means.append(
            metrics["f1"]["mean"]
        )

        f1_stds.append(
            metrics["f1"]["standard_deviation"]
        )

    if not model_names:

        raise ValueError(
            "No F1-score results available."
        )

    comparison_df = pd.DataFrame({

        "model": model_names,

        "f1_mean": f1_means,

        "f1_std": f1_stds

    }).sort_values(
        "f1_mean",
        ascending=True
    )

    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    bars = ax.barh(
        comparison_df["model"],
        comparison_df["f1_mean"],
        xerr=comparison_df["f1_std"],
        capsize=4
    )

    ax.set_title(
        "Model Comparison - 5-Fold Cross-Validation"
    )

    ax.set_xlabel(
        "Mean F1-score"
    )

    ax.set_ylabel(
        "Machine Learning Model"
    )

    ax.set_xlim(
        0,
        min(
            1,
            float(
                (
                    comparison_df["f1_mean"]
                    + comparison_df["f1_std"]
                ).max()
            ) + 0.10
        )
    )

    ax.bar_label(
        bars,
        fmt="%.3f",
        padding=3
    )

    save_chart(
        fig,
        "cv_model_comparison.png"
    )

    # -------------------------------------------------
    # CHART 6: CONFUSION MATRIX
    # -------------------------------------------------

    print("\nCreating confusion matrix chart...")

    final_metrics = evaluation_report.get(
        "final_test_metrics",
        {}
    )

    matrix = final_metrics.get(
        "confusion_matrix"
    )

    if matrix is None:

        raise ValueError(
            "Confusion matrix not found in evaluation report."
        )

    matrix = pd.DataFrame(matrix).values

    if matrix.shape != (2, 2):

        raise ValueError(
            "Expected a 2x2 confusion matrix."
        )

    fig, ax = plt.subplots(
        figsize=(7, 6)
    )

    image = ax.imshow(matrix)

    ax.set_title(
        "Confusion Matrix - Churn Prediction"
    )

    ax.set_xlabel(
        "Predicted Class"
    )

    ax.set_ylabel(
        "Actual Class"
    )

    ax.set_xticks(
        [0, 1],
        labels=["No Churn", "Churn"]
    )

    ax.set_yticks(
        [0, 1],
        labels=["No Churn", "Churn"]
    )

    for row in range(2):

        for column in range(2):

            ax.text(
                column,
                row,
                str(matrix[row, column]),
                ha="center",
                va="center"
            )

    fig.colorbar(
        image,
        ax=ax,
        label="Number of Customers"
    )

    save_chart(
        fig,
        "confusion_matrix.png"
    )

    # -------------------------------------------------
    # FINAL REPORT
    # -------------------------------------------------

    print("\n========== VISUALIZATION COMPLETED ==========")

    print("\nTotal charts generated:", len(chart_paths))

    for filename, path in chart_paths.items():

        print(f"{filename}: {path}")

    print("\nOutput directory:", output_dir)

    return chart_paths
