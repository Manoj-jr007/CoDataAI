
import json
import re
import pandas as pd
import matplotlib.pyplot as plt

from pathlib import Path

from src.agents.generic_data_understanding import (
    load_tabular_dataset,
    identify_identifier_columns,
    infer_numeric_columns
)


def safe_filename(value):

    return re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        str(value)
    ).strip("_").lower()


def visualize_tabular_dataset(
    input_path,
    target_column=None,
    model_comparison_path=None,
    evaluation_path=None,
    output_dir="reports/generic_visualizations"
):

    input_path = Path(input_path)
    output_dir = Path(output_dir)

    print(
        "\n========== GENERIC VISUALIZATION AGENT =========="
    )

    # 1. Validate input dataset
    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}"
        )

    # 2. Load dataset
    df, _ = load_tabular_dataset(
        input_path
    )

    print("\nDataset shape:", df.shape)

    # 3. Validate optional target
    if target_column is not None:

        if target_column not in df.columns:
            raise ValueError(
                f"Target column not found: {target_column}"
            )

    # 4. Identify identifiers
    identifier_columns = (
        identify_identifier_columns(df)
    )

    # 5. Detect numbers stored as text
    df, numeric_like_columns = (
        infer_numeric_columns(
            df,
            identifier_columns + (
                [target_column]
                if target_column else []
            )
        )
    )

    # 6. Identify feature types
    numeric_columns = [
        column
        for column in df.select_dtypes(
            include="number"
        ).columns
        if column not in identifier_columns
        and column != target_column
    ]

    categorical_columns = [
        column
        for column in df.select_dtypes(
            include=["object", "category", "bool", "string"]
        ).columns
        if column not in identifier_columns
        and column != target_column
    ]

    # Exclude very high-cardinality categorical columns
    visual_categorical_columns = [
        column
        for column in categorical_columns
        if df[column].nunique(dropna=True) <= 30
    ]

    # 7. Prepare output directory
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    chart_paths = {}

    # 8. Save chart helper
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

    # --------------------------------------------------
    # CHART 1: NUMERICAL DISTRIBUTIONS
    # --------------------------------------------------

    print("\nCreating numerical distribution charts...")

    selected_numeric = numeric_columns[:6]

    if selected_numeric:

        count = len(selected_numeric)

        rows = (count + 1) // 2

        fig, axes = plt.subplots(
            rows,
            2,
            figsize=(12, 4 * rows),
            squeeze=False
        )

        for index, column in enumerate(selected_numeric):

            ax = axes.flat[index]

            values = df[column].dropna()

            ax.hist(
                values,
                bins=25,
                edgecolor="black"
            )

            ax.set_title(
                f"Distribution of {column}"
            )

            ax.set_xlabel(column)

            ax.set_ylabel("Frequency")

        # Hide unused subplots
        for index in range(count, rows * 2):

            axes.flat[index].set_visible(False)

        fig.tight_layout()

        save_chart(
            fig,
            "numerical_distributions.png"
        )

    # --------------------------------------------------
    # CHART 2: CATEGORICAL DISTRIBUTIONS
    # --------------------------------------------------

    print("\nCreating categorical distribution charts...")

    selected_categorical = (
        visual_categorical_columns[:4]
    )

    if selected_categorical:

        count = len(selected_categorical)

        rows = (count + 1) // 2

        fig, axes = plt.subplots(
            rows,
            2,
            figsize=(13, 5 * rows),
            squeeze=False
        )

        for index, column in enumerate(selected_categorical):

            ax = axes.flat[index]

            value_counts = (
                df[column]
                .astype("string")
                .fillna("Missing")
                .value_counts()
                .head(10)
            )

            value_counts.sort_values().plot(
                kind="barh",
                ax=ax
            )

            ax.set_title(
                f"Distribution of {column}"
            )

            ax.set_xlabel("Number of Records")

            ax.set_ylabel(column)

        for index in range(count, rows * 2):

            axes.flat[index].set_visible(False)

        fig.tight_layout()

        save_chart(
            fig,
            "categorical_distributions.png"
        )

    # --------------------------------------------------
    # CHART 3: MISSING VALUES
    # --------------------------------------------------

    print("\nCreating missing-value chart...")

    missing_values = (
        df.isnull()
        .sum()
        .sort_values(ascending=False)
    )

    missing_values = missing_values[
        missing_values > 0
    ]

    if not missing_values.empty:

        fig, ax = plt.subplots(
            figsize=(10, 5)
        )

        missing_values.plot(
            kind="bar",
            ax=ax
        )

        ax.set_title(
            "Missing Values by Column"
        )

        ax.set_xlabel("Column")

        ax.set_ylabel("Missing Records")

        ax.tick_params(
            axis="x",
            rotation=45
        )

        fig.tight_layout()

        save_chart(
            fig,
            "missing_values.png"
        )

    # --------------------------------------------------
    # CHART 4: CORRELATION HEATMAP
    # --------------------------------------------------

    print("\nCreating correlation heatmap...")

    if len(numeric_columns) >= 2:

        correlation = df[
            numeric_columns
        ].corr()

        fig, ax = plt.subplots(
            figsize=(
                max(8, len(numeric_columns)),
                max(6, len(numeric_columns))
            )
        )

        image = ax.imshow(
            correlation.values,
            aspect="auto",
            vmin=-1,
            vmax=1
        )

        ax.set_xticks(
            range(len(numeric_columns))
        )

        ax.set_yticks(
            range(len(numeric_columns))
        )

        ax.set_xticklabels(
            numeric_columns,
            rotation=45,
            ha="right"
        )

        ax.set_yticklabels(
            numeric_columns
        )

        ax.set_title(
            "Numerical Feature Correlation"
        )

        for row in range(len(numeric_columns)):

            for column in range(len(numeric_columns)):

                value = correlation.iloc[
                    row,
                    column
                ]

                ax.text(
                    column,
                    row,
                    f"{value:.2f}",
                    ha="center",
                    va="center"
                )

        fig.colorbar(
            image,
            ax=ax,
            label="Pearson Correlation"
        )

        fig.tight_layout()

        save_chart(
            fig,
            "correlation_heatmap.png"
        )

    # --------------------------------------------------
    # CHART 5: TARGET DISTRIBUTION
    # --------------------------------------------------

    print("\nCreating target distribution chart...")

    target_type = None

    if target_column is not None:

        target = df[target_column].dropna()

        if target.empty:

            print(
                "Target has no valid values. "
                "Target chart skipped."
            )

        elif (
            not pd.api.types.is_numeric_dtype(target)
            or target.nunique() <= 20
        ):

            target_type = "classification"

            counts = (
                target.astype("string")
                .value_counts()
                .sort_values(ascending=False)
                .head(20)
            )

            fig, ax = plt.subplots(
                figsize=(9, 5)
            )

            bars = ax.bar(
                counts.index.astype(str),
                counts.values
            )

            ax.set_title(
                f"Target Distribution: {target_column}"
            )

            ax.set_xlabel(target_column)

            ax.set_ylabel("Number of Records")

            ax.tick_params(
                axis="x",
                rotation=35
            )

            ax.bar_label(
                bars,
                padding=3
            )

            fig.tight_layout()

            save_chart(
                fig,
                "target_distribution.png"
            )

        else:

            target_type = "regression"

            fig, ax = plt.subplots(
                figsize=(9, 5)
            )

            ax.hist(
                target,
                bins=25,
                edgecolor="black"
            )

            ax.set_title(
                f"Target Distribution: {target_column}"
            )

            ax.set_xlabel(target_column)

            ax.set_ylabel("Frequency")

            fig.tight_layout()

            save_chart(
                fig,
                "target_distribution.png"
            )

    # --------------------------------------------------
    # CHART 6: MODEL COMPARISON
    # --------------------------------------------------

    print("\nCreating model comparison chart...")

    model_metric = None

    if model_comparison_path is not None:

        comparison_path = Path(
            model_comparison_path
        )

        if comparison_path.exists():

            comparison_df = pd.read_csv(
                comparison_path
            )

            if "model" not in comparison_df.columns:

                raise ValueError(
                    "Model comparison file requires a model column."
                )

            if (
                target_type == "classification"
                and "cv_f1_mean" in comparison_df.columns
            ):

                model_metric = "cv_f1_mean"

                comparison_df = comparison_df.sort_values(
                    model_metric,
                    ascending=True
                )

            elif (
                target_type == "regression"
                and "cv_rmse_mean" in comparison_df.columns
            ):

                model_metric = "cv_rmse_mean"

                comparison_df = comparison_df.sort_values(
                    model_metric,
                    ascending=False
                )

            elif "cv_f1_mean" in comparison_df.columns:

                model_metric = "cv_f1_mean"

                comparison_df = comparison_df.sort_values(
                    model_metric,
                    ascending=True
                )

            elif "cv_rmse_mean" in comparison_df.columns:

                model_metric = "cv_rmse_mean"

                comparison_df = comparison_df.sort_values(
                    model_metric,
                    ascending=False
                )

            if model_metric is not None:

                fig, ax = plt.subplots(
                    figsize=(9, 5)
                )

                bars = ax.barh(
                    comparison_df["model"],
                    comparison_df[model_metric]
                )

                ax.set_title(
                    f"Model Comparison: {model_metric}"
                )

                ax.set_xlabel(
                    model_metric
                )

                ax.set_ylabel("Model")

                ax.bar_label(
                    bars,
                    fmt="%.3f",
                    padding=3
                )

                fig.tight_layout()

                save_chart(
                    fig,
                    "model_comparison.png"
                )

    # --------------------------------------------------
    # CHART 7: CONFUSION MATRIX
    # --------------------------------------------------

    print("\nChecking classification evaluation...")

    if evaluation_path is not None:

        evaluation_file = Path(
            evaluation_path
        )

        if evaluation_file.exists():

            with open(
                evaluation_file,
                "r",
                encoding="utf-8"
            ) as file:

                evaluation = json.load(file)

            metrics = evaluation.get(
                "final_test_metrics",
                {}
            )

            matrix = metrics.get(
                "confusion_matrix"
            )

            if matrix is not None:

                matrix_df = pd.DataFrame(
                    matrix
                )

                if matrix_df.shape[0] == matrix_df.shape[1]:

                    fig, ax = plt.subplots(
                        figsize=(7, 6)
                    )

                    image = ax.imshow(
                        matrix_df.values
                    )

                    class_count = len(matrix)

                    labels = [
                        f"Class {index}"
                        for index in range(class_count)
                    ]

                    ax.set_xticks(
                        range(class_count),
                        labels=labels
                    )

                    ax.set_yticks(
                        range(class_count),
                        labels=labels
                    )

                    ax.set_xlabel(
                        "Predicted Class"
                    )

                    ax.set_ylabel(
                        "Actual Class"
                    )

                    ax.set_title(
                        "Model Confusion Matrix"
                    )

                    for row in range(class_count):

                        for column in range(class_count):

                            ax.text(
                                column,
                                row,
                                str(matrix[row][column]),
                                ha="center",
                                va="center"
                            )

                    fig.colorbar(
                        image,
                        ax=ax
                    )

                    fig.tight_layout()

                    save_chart(
                        fig,
                        "confusion_matrix.png"
                    )

    # --------------------------------------------------
    # FINAL REPORT
    # --------------------------------------------------

    report = {

        "input_file": input_path.name,

        "total_records": int(len(df)),

        "total_columns": int(len(df.columns)),

        "numeric_columns": numeric_columns,

        "numeric_like_columns_detected": numeric_like_columns,

        "categorical_columns": categorical_columns,

        "identifier_columns": identifier_columns,

        "target_column": target_column,

        "target_type": target_type,

        "total_charts_generated": len(chart_paths),

        "generated_charts": chart_paths
    }

    report_path = (
        output_dir / "visualization_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=4
        )

    print("\n========== VISUALIZATION COMPLETED ==========")

    print("\nCharts generated:", len(chart_paths))

    print("\nOutput directory:", output_dir)

    print("Visualization report:", report_path)

    return chart_paths, report
