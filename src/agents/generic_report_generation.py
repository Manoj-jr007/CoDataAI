
import json
import pandas as pd

from pathlib import Path

from src.agents.generic_data_understanding import (
    load_tabular_dataset
)


def load_json_report(file_path):

    if file_path is None:
        return {}

    file_path = Path(file_path)

    if not file_path.exists():
        return {}

    with open(
        file_path,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def format_percentage(value):

    if value is None:
        return "Not available"

    return f"{float(value) * 100:.2f}%"


def markdown_table(headers, rows):

    lines = []

    def clean(value):

        return str(value).replace("|", "\\|").replace("\n", " ")

    lines.append(
        "| " + " | ".join(clean(item) for item in headers) + " |"
    )

    lines.append(
        "| " + " | ".join(["---"] * len(headers)) + " |"
    )

    for row in rows:

        lines.append(
            "| " + " | ".join(clean(item) for item in row) + " |"
        )

    return "\n".join(lines)


def determine_target_type(
    df,
    target_column,
    ml_report
):

    if ml_report.get("task_type"):

        return ml_report["task_type"]

    if target_column is None:
        return None

    target = df[target_column].dropna()

    if (
        pd.api.types.is_numeric_dtype(target)
        and target.nunique() > max(
            20,
            int(0.05 * len(target))
        )
    ):

        return "regression"

    return "classification"


def generate_generic_report(

    input_path,

    target_column=None,

    cleaning_report_path=None,

    statistical_report_path=None,

    feature_report_path=None,

    model_evaluation_path=None,

    visualization_report_path=None,

    output_path="reports/generic_reports/analytics_report.md"

):

    input_path = Path(input_path)
    output_path = Path(output_path)

    print(
        "\n========== GENERIC REPORT GENERATION AGENT =========="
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

    print("\nDataset:", input_path.name)

    print("Dataset shape:", df.shape)

    # 3. Validate optional target
    if target_column is not None:

        if target_column not in df.columns:

            raise ValueError(
                f"Target column not found: {target_column}"
            )

    # 4. Load existing agent reports
    cleaning_report = load_json_report(
        cleaning_report_path
    )

    statistical_report = load_json_report(
        statistical_report_path
    )

    feature_report = load_json_report(
        feature_report_path
    )

    ml_report = load_json_report(
        model_evaluation_path
    )

    visualization_report = load_json_report(
        visualization_report_path
    )

    # 5. Identify dataset characteristics
    numerical_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    datetime_columns = df.select_dtypes(
        include=["datetime"]
    ).columns.tolist()

    missing_values = int(
        df.isnull().sum().sum()
    )

    duplicate_rows = int(
        df.duplicated().sum()
    )

    # 6. Determine the ML task
    target_type = determine_target_type(
        df,
        target_column,
        ml_report
    )

    # 7. Extract target summary
    target_summary = {}

    if target_column is not None:

        target = df[target_column]

        if target_type == "classification":

            counts = target.value_counts(
                dropna=False
            )

            percentages = (
                target.value_counts(
                    normalize=True,
                    dropna=False
                )
                .mul(100)
                .round(2)
            )

            target_summary = {
                "counts": {
                    str(key): int(value)
                    for key, value in counts.items()
                },

                "percentages": {
                    str(key): float(value)
                    for key, value in percentages.items()
                }
            }

        elif target_type == "regression":

            numeric_target = pd.to_numeric(
                target,
                errors="coerce"
            )

            target_summary = {

                "mean": (
                    float(numeric_target.mean())
                    if pd.notna(numeric_target.mean())
                    else None
                ),

                "median": (
                    float(numeric_target.median())
                    if pd.notna(numeric_target.median())
                    else None
                ),

                "minimum": (
                    float(numeric_target.min())
                    if pd.notna(numeric_target.min())
                    else None
                ),

                "maximum": (
                    float(numeric_target.max())
                    if pd.notna(numeric_target.max())
                    else None
                )
            }

    # 8. Extract model evaluation results
    cv_results = ml_report.get(
        "cross_validation_results",
        {}
    )

    test_metrics = ml_report.get(
        "final_test_metrics",
        {}
    )

    best_model = ml_report.get(
        "best_model"
    )

    # 9. Extract feature engineering results
    generated_features = feature_report.get(
        "generated_features",
        []
    )

    # 10. Resolve chart paths
    generated_charts = visualization_report.get(
        "generated_charts",
        {}
    )

    existing_charts = {}

    for filename, chart_location in generated_charts.items():

        chart_path = Path(chart_location)

        if not chart_path.is_absolute():

            chart_path = Path.cwd() / chart_path

        if chart_path.exists():

            chart_path = chart_path.resolve()

            relative_path = pd.io.common.stringify_path(
                chart_path.relative_to(
                    output_path.parent.resolve()
                )
                if chart_path.is_relative_to(
                    output_path.parent.resolve()
                )
                else Path(
                    __import__("os").path.relpath(
                        chart_path,
                        output_path.parent.resolve()
                    )
                )
            )

            existing_charts[filename] = (
                relative_path.replace("\\", "/")
            )

    # 11. Start report
    lines = []

    lines.append(
        "# CoDataAI - Automated Data Analytics Report"
    )

    lines.append("")

    lines.append(
        "**Framework:** Collaborative Multi-Agent AI "
        "Framework for Automated Data Analytics and "
        "Insight Generation"
    )

    lines.append("")

    lines.append(
        f"**Dataset:** {input_path.name}"
    )

    lines.append("")

    lines.append("---")

    # 12. Executive summary
    lines.append("")

    lines.append("## 1. Executive Summary")

    lines.append("")

    lines.append(
        f"CoDataAI analysed **{len(df):,} records** "
        f"and **{len(df.columns)} columns**."
    )

    lines.append("")

    lines.append(
        f"- Numerical columns: {len(numerical_columns)}"
    )

    lines.append(
        f"- Categorical columns: {len(categorical_columns)}"
    )

    lines.append(
        f"- Datetime columns: {len(datetime_columns)}"
    )

    lines.append(
        f"- Missing values in report input: {missing_values}"
    )

    lines.append(
        f"- Duplicate records in report input: {duplicate_rows}"
    )

    if target_column:

        lines.append(
            f"- Selected prediction target: {target_column}"
        )

        lines.append(
            f"- Detected ML task: {target_type}"
        )

    if best_model:

        lines.append(
            f"- Selected ML model: {best_model}"
        )

    lines.append("")

    # 13. Dataset profile
    lines.append("## 2. Dataset Profile")

    lines.append("")

    column_rows = []

    for column in df.columns:

        column_rows.append([
            column,
            str(df[column].dtype),
            int(df[column].isnull().sum()),
            int(df[column].nunique(dropna=True))
        ])

    lines.append(
        markdown_table(
            [
                "Column",
                "Data Type",
                "Missing Values",
                "Unique Values"
            ],
            column_rows
        )
    )

    lines.append("")

    # 14. Data cleaning
    lines.append("## 3. Data Cleaning")

    lines.append("")

    if cleaning_report:

        lines.append(
            f"- Rows before cleaning: "
            f"{cleaning_report.get('rows_before', 'N/A')}"
        )

        lines.append(
            f"- Rows after cleaning: "
            f"{cleaning_report.get('rows_after', 'N/A')}"
        )

        lines.append(
            f"- Duplicates removed: "
            f"{cleaning_report.get('duplicates_removed', 'N/A')}"
        )

        lines.append(
            f"- Missing values before cleaning: "
            f"{cleaning_report.get('total_missing_values_before', 'N/A')}"
        )

        lines.append(
            f"- Missing values after cleaning: "
            f"{cleaning_report.get('total_missing_values_after', 'N/A')}"
        )

        lines.append("")

        lines.append(
            "Numerical imputations: "
            + str(
                cleaning_report.get(
                    "numeric_imputations",
                    {}
                )
            )
        )

        lines.append("")

        lines.append(
            "Categorical imputations: "
            + str(
                cleaning_report.get(
                    "categorical_imputations",
                    {}
                )
            )
        )

    else:

        lines.append(
            "A separate generic cleaning report was not supplied."
        )

    lines.append("")

    # 15. Statistical analysis
    lines.append("## 4. Statistical Analysis")

    lines.append("")

    if statistical_report:

        statistical_results = (
            statistical_report.get(
                "numerical_statistics",
                {}
            )
        )

        statistic_rows = []

        for column, values in statistical_results.items():

            statistic_rows.append([

                column,

                values.get("mean"),

                values.get("median"),

                values.get("minimum"),

                values.get("maximum"),

                values.get("standard_deviation")

            ])

        if statistic_rows:

            lines.append(
                markdown_table(
                    [
                        "Feature",
                        "Mean",
                        "Median",
                        "Minimum",
                        "Maximum",
                        "Std. Deviation"
                    ],
                    statistic_rows
                )
            )

        lines.append("")

        lines.append(
            f"- Potential duplicate records: "
            f"{statistical_report.get('duplicate_rows', 'N/A')}"
        )

        lines.append(
            f"- Total missing values: "
            f"{statistical_report.get('total_missing_values', 'N/A')}"
        )

        lines.append("")

        lines.append("### Categorical Distributions")

        lines.append("")

        categorical_results = (
            statistical_report.get(
                "categorical_statistics",
                {}
            )
        )

        for column, values in categorical_results.items():

            lines.append(
                f"**{column}:**"
            )

            lines.append("")

            lines.append(
                str(
                    values.get(
                        "top_frequencies",
                        {}
                    )
                )
            )

            lines.append("")

    else:

        lines.append(
            "A separate generic statistical report was not supplied."
        )

    # 16. Feature engineering
    lines.append("## 5. Feature Engineering")

    lines.append("")

    if feature_report:

        lines.append(
            f"- Original columns: "
            f"{feature_report.get('columns_before', 'N/A')}"
        )

        lines.append(
            f"- Final columns: "
            f"{feature_report.get('columns_after', 'N/A')}"
        )

        lines.append(
            f"- New features generated: "
            f"{feature_report.get('total_features_created', 0)}"
        )

        if generated_features:

            lines.append("")

            lines.append("Generated features:")

            for feature in generated_features:

                lines.append(
                    f"- {feature}"
                )

        else:

            lines.append("")

            lines.append(
                "No additional features were generated "
                "from the detected column types."
            )

    else:

        lines.append(
            "A separate feature engineering report was not supplied."
        )

    lines.append("")

    # 17. Target analysis
    lines.append("## 6. Prediction Target Analysis")

    lines.append("")

    if target_column is None:

        lines.append(
            "No prediction target was selected. "
            "This report contains descriptive analytics only."
        )

    elif target_summary:

        lines.append(
            f"**Target column:** {target_column}"
        )

        lines.append("")

        lines.append(
            f"**Detected task:** {target_type}"
        )

        lines.append("")

        if target_type == "classification":

            target_rows = [
                [
                    key,
                    value,
                    f"{target_summary['percentages'].get(key, 0):.2f}%"
                ]
                for key, value in target_summary["counts"].items()
            ]

            lines.append(
                markdown_table(
                    [
                        "Target Class",
                        "Record Count",
                        "Percentage"
                    ],
                    target_rows
                )
            )

        else:

            lines.append(
                markdown_table(
                    ["Metric", "Value"],
                    [
                        ["Mean", target_summary.get("mean")],
                        ["Median", target_summary.get("median")],
                        ["Minimum", target_summary.get("minimum")],
                        ["Maximum", target_summary.get("maximum")]
                    ]
                )
            )

    lines.append("")

    # 18. Model evaluation
    lines.append("## 7. Machine Learning Evaluation")

    lines.append("")

    if best_model:

        lines.append(
            f"**Selected model:** {best_model}"
        )

        lines.append("")

    if cv_results:

        lines.append("### Cross-Validation Results")

        lines.append("")

        cv_rows = []

        for model_name, values in cv_results.items():

            if target_type == "classification":

                cv_rows.append([
                    model_name,
                    values.get("accuracy", {}).get("mean"),
                    values.get("precision", {}).get("mean"),
                    values.get("recall", {}).get("mean"),
                    values.get("f1", {}).get("mean"),
                    values.get("roc_auc", {}).get("mean")
                ])

            elif target_type == "regression":

                cv_rows.append([
                    model_name,
                    values.get("rmse", {}).get("mean"),
                    values.get("mae", {}).get("mean"),
                    values.get("r2", {}).get("mean")
                ])

        if target_type == "classification":

            lines.append(
                markdown_table(
                    [
                        "Model",
                        "Accuracy",
                        "Precision",
                        "Recall",
                        "F1-score",
                        "ROC-AUC"
                    ],
                    cv_rows
                )
            )

        elif target_type == "regression":

            lines.append(
                markdown_table(
                    [
                        "Model",
                        "RMSE",
                        "MAE",
                        "R²"
                    ],
                    cv_rows
                )
            )

        lines.append("")

    if test_metrics:

        lines.append("### Final Test Evaluation")

        lines.append("")

        metric_rows = []

        if target_type == "classification":

            selected_metrics = [
                "accuracy",
                "precision",
                "recall",
                "f1_score",
                "roc_auc",
                "average_precision",
                "specificity"
            ]

        else:

            selected_metrics = [
                "mae",
                "rmse",
                "r2_score"
            ]

        for metric in selected_metrics:

            value = test_metrics.get(metric)

            if value is not None:

                metric_rows.append([
                    metric,
                    f"{float(value):.5f}"
                ])

        if metric_rows:

            lines.append(
                markdown_table(
                    ["Metric", "Result"],
                    metric_rows
                )
            )

        lines.append("")

    else:

        lines.append(
            "No machine-learning evaluation report was supplied."
        )

    # 19. Visualizations
    lines.append("## 8. Visualizations")

    lines.append("")

    if existing_charts:

        for filename, relative_path in existing_charts.items():

            lines.append(
                f"### {filename.replace('_', ' ').replace('.png', '').title()}"
            )

            lines.append("")

            lines.append(
                f"![{filename}]({relative_path})"
            )

            lines.append("")

    else:

        lines.append(
            "No generated visualization files were found."
        )

    # 20. Research limitations
    lines.append("## 9. Limitations")

    lines.append("")

    lines.append(
        "- Results depend on the quality and representativeness "
        "of the supplied dataset."
    )

    lines.append(
        "- Imputation and preprocessing choices may affect "
        "the analytical results."
    )

    lines.append(
        "- Predictive performance does not establish "
        "causal relationships."
    )

    lines.append(
        "- A single train/test split does not prove "
        "performance on future or external datasets."
    )

    lines.append(
        "- Automatically detected identifiers, date columns "
        "and text columns should be reviewed by the user."
    )

    lines.append("")

    # 21. Conclusion
    lines.append("## 10. Conclusion")

    lines.append("")

    lines.append(
        "CoDataAI completed the available generic analytics "
        "workflow for the supplied dataset."
    )

    if target_column:

        lines.append(
            f"The selected target was {target_column}, "
            f"and the detected task was {target_type}."
        )

    if best_model:

        lines.append(
            f"The selected machine-learning model was {best_model}."
        )

    lines.append("")

    lines.append(
        "The results provide a structured overview of the "
        "dataset, statistical characteristics and predictive "
        "evaluation where available."
    )

    lines.append("")

    lines.append("---")

    lines.append("")

    lines.append(
        "**Generated by CoDataAI - Generic Analytics Framework**"
    )

    # 22. Save report
    report_content = "\n".join(lines)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path.write_text(
        report_content,
        encoding="utf-8"
    )

    # 23. Completion summary
    result = {

        "dataset": input_path.name,

        "records": int(len(df)),

        "columns": int(len(df.columns)),

        "target_column": target_column,

        "task_type": target_type,

        "best_model": best_model,

        "charts_included": len(existing_charts),

        "report_path": str(output_path),

        "report_characters": len(report_content)
    }

    print("\n========== GENERIC REPORT COMPLETED ==========")

    print("\nDataset:", input_path.name)

    print("Records:", len(df))

    print("Target:", target_column)

    print("ML task:", target_type)

    print("Selected model:", best_model)

    print("Charts included:", len(existing_charts))

    print("\nReport saved:", output_path)

    return result
