
import json
from pathlib import Path

import pandas as pd


def markdown_table(headers, rows):

    lines = []

    lines.append(
        "| " + " | ".join(headers) + " |"
    )

    lines.append(
        "| " + " | ".join(["---"] * len(headers)) + " |"
    )

    for row in rows:

        lines.append(
            "| " + " | ".join(str(value) for value in row) + " |"
        )

    return "\n".join(lines)


def get_target_column(df):

    if "Churn" in df.columns:
        return "Churn"

    if "churn" in df.columns:
        return "churn"

    raise ValueError(
        "Churn target column not found."
    )


def calculate_churn_rates(df, column, target_column):

    churn_values = (
        df[target_column]
        .astype("string")
        .str.strip()
        .str.lower()
        .map({
            "no": 0,
            "yes": 1
        })
    )

    if churn_values.isnull().any():
        raise ValueError(
            "Invalid values found in churn target."
        )

    temporary_df = df[[column]].copy()

    temporary_df["_churn"] = churn_values

    rates = (
        temporary_df.groupby(
            column,
            dropna=False
        )["_churn"]
        .mean()
        .mul(100)
        .sort_values(ascending=False)
    )

    return rates


def generate_report(

    raw_dataset_path="data/raw/Telco-Customer-Churn.csv",

    cleaned_dataset_path="data/processed/telco_cleaned.csv",

    engineered_dataset_path="data/processed/telco_engineered.csv",

    evaluation_path="reports/cv_model_evaluation.json",

    importance_path="reports/feature_importance.csv",

    output_path="reports/codatai_analytics_report.md"

):

    print("\n========== REPORT GENERATION AGENT ==========")

    # 1. Prepare file paths
    raw_dataset_path = Path(raw_dataset_path)

    cleaned_dataset_path = Path(cleaned_dataset_path)

    engineered_dataset_path = Path(engineered_dataset_path)

    evaluation_path = Path(evaluation_path)

    importance_path = Path(importance_path)

    output_path = Path(output_path)

    # 2. Validate required files
    required_files = [
        raw_dataset_path,
        cleaned_dataset_path,
        engineered_dataset_path,
        evaluation_path,
        importance_path
    ]

    for file_path in required_files:

        if not file_path.exists():

            raise FileNotFoundError(
                f"Required file not found: {file_path}"
            )

    # 3. Load datasets
    raw_df = pd.read_csv(raw_dataset_path)

    cleaned_df = pd.read_csv(cleaned_dataset_path)

    engineered_df = pd.read_csv(engineered_dataset_path)

    print("\nRaw dataset shape:", raw_df.shape)

    print("Cleaned dataset shape:", cleaned_df.shape)

    print("Engineered dataset shape:", engineered_df.shape)

    # 4. Load machine learning evaluation
    with open(
        evaluation_path,
        "r",
        encoding="utf-8"
    ) as file:

        evaluation = json.load(file)

    # 5. Load feature importance
    importance_df = pd.read_csv(
        importance_path
    )

    # 6. Identify churn target
    target_column = get_target_column(
        cleaned_df
    )

    # 7. Calculate dataset statistics
    total_customers = int(
        len(cleaned_df)
    )

    total_columns = int(
        len(cleaned_df.columns)
    )

    numerical_columns = cleaned_df.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_columns = cleaned_df.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    missing_after_cleaning = int(
        cleaned_df.isnull().sum().sum()
    )

    duplicate_rows_before = int(
        raw_df.duplicated().sum()
    )

    duplicate_rows_after = int(
        cleaned_df.duplicated().sum()
    )

    # 8. Investigate original TotalCharges missing values
    if "TotalCharges" in raw_df.columns:

        raw_total_charges = pd.to_numeric(
            raw_df["TotalCharges"].astype(str).str.strip(),
            errors="coerce"
        )

        original_missing_total_charges = int(
            raw_total_charges.isnull().sum()
        )

    else:

        original_missing_total_charges = 0

    if (
        "TotalCharges" in raw_df.columns
        and "tenure" in raw_df.columns
    ):

        raw_tenure = pd.to_numeric(
            raw_df["tenure"],
            errors="coerce"
        )

        zero_tenure_missing_charges = int(
            (
                raw_total_charges.isnull()
                & raw_tenure.eq(0)
            ).sum()
        )

    else:

        zero_tenure_missing_charges = 0

    # 9. Calculate churn distribution
    churn_values = (
        cleaned_df[target_column]
        .astype("string")
        .str.strip()
        .str.lower()
        .map({
            "no": 0,
            "yes": 1
        })
    )

    if churn_values.isnull().any():
        raise ValueError(
            "Unexpected values in churn target."
        )

    churn_count = churn_values.value_counts()

    churned_customers = int(
        churn_count.get(1, 0)
    )

    retained_customers = int(
        churn_count.get(0, 0)
    )

    churn_percentage = (
        churned_customers / total_customers * 100
        if total_customers > 0
        else 0
    )

    retention_percentage = (
        retained_customers / total_customers * 100
        if total_customers > 0
        else 0
    )

    # 10. Calculate important churn patterns
    important_categories = [
        "Contract",
        "InternetService",
        "PaymentMethod",
        "TechSupport",
        "OnlineSecurity",
        "PaperlessBilling"
    ]

    churn_patterns = {}

    for column in important_categories:

        if column in cleaned_df.columns:

            churn_patterns[column] = calculate_churn_rates(
                cleaned_df,
                column,
                target_column
            )

    # 11. Extract cross-validation results
    cv_results = evaluation.get(
        "cross_validation_results",
        {}
    )

    cv_rows = []

    for model_name, metrics in cv_results.items():

        accuracy = metrics.get(
            "accuracy", {}
        ).get("mean", 0)

        precision = metrics.get(
            "precision", {}
        ).get("mean", 0)

        recall = metrics.get(
            "recall", {}
        ).get("mean", 0)

        f1 = metrics.get(
            "f1", {}
        ).get("mean", 0)

        roc_auc = metrics.get(
            "roc_auc", {}
        ).get("mean", 0)

        average_precision = metrics.get(
            "average_precision", {}
        ).get("mean", 0)

        cv_rows.append({

            "model": model_name,

            "accuracy": accuracy,

            "precision": precision,

            "recall": recall,

            "f1_score": f1,

            "roc_auc": roc_auc,

            "average_precision": average_precision
        })

    # Sort models by cross-validation F1-score
    cv_rows.sort(
        key=lambda item: item["f1_score"],
        reverse=True
    )

    # 12. Extract final test metrics
    final_metrics = evaluation.get(
        "final_test_metrics",
        {}
    )

    best_model = evaluation.get(
        "best_model",
        "Not available"
    )

    test_accuracy = final_metrics.get(
        "accuracy", 0
    )

    test_precision = final_metrics.get(
        "precision", 0
    )

    test_recall = final_metrics.get(
        "recall", 0
    )

    test_f1 = final_metrics.get(
        "f1_score", 0
    )

    test_roc_auc = final_metrics.get(
        "roc_auc", 0
    )

    test_average_precision = final_metrics.get(
        "average_precision", 0
    )

    test_specificity = final_metrics.get(
        "specificity", 0
    )

    confusion = final_metrics.get(
        "confusion_matrix",
        []
    )

    # 13. Extract feature importance
    required_importance_columns = [
        "feature",
        "f1_importance_mean"
    ]

    for column in required_importance_columns:

        if column not in importance_df.columns:

            raise ValueError(
                f"Missing feature importance column: {column}"
            )

    top_features_df = (
        importance_df
        .sort_values(
            "f1_importance_mean",
            ascending=False
        )
        .head(10)
    )

    # 14. Build report content
    report_lines = []

    report_lines.append(
        "# CoDataAI - Automated Customer Churn Analytics Report"
    )

    report_lines.append("")

    report_lines.append(
        "**Project:** Collaborative Multi-Agent AI Framework "
        "for Automated Data Analytics and Insight Generation"
    )

    report_lines.append("")

    report_lines.append(
        "**Dataset:** Telco Customer Churn"
    )

    report_lines.append("")

    report_lines.append("---")

    # Executive summary
    report_lines.append("")

    report_lines.append("## 1. Executive Summary")

    report_lines.append("")

    report_lines.append(
        "CoDataAI processed the customer dataset through "
        "data understanding, data cleaning, statistical "
        "analysis, feature engineering, machine learning, "
        "model explainability and visualization components."
    )

    report_lines.append("")

    report_lines.append(
        f"- Total customers analysed: {total_customers:,}"
    )

    report_lines.append(
        f"- Overall churn rate: {churn_percentage:.2f}%"
    )

    report_lines.append(
        f"- Customer retention rate: {retention_percentage:.2f}%"
    )

    report_lines.append(
        f"- Selected machine-learning model: {best_model}"
    )

    report_lines.append(
        f"- Final test F1-score: {test_f1 * 100:.2f}%"
    )

    report_lines.append("")

    # Dataset profile
    report_lines.append("## 2. Dataset Understanding")

    report_lines.append("")

    report_lines.append(
        f"- Number of records: {total_customers:,}"
    )

    report_lines.append(
        f"- Original dataset columns: {total_columns}"
    )

    report_lines.append(
        f"- Numerical columns: {len(numerical_columns)}"
    )

    report_lines.append(
        f"- Categorical columns: {len(categorical_columns)}"
    )

    report_lines.append(
        f"- Identifier column: customerID"
    )

    report_lines.append("")

    # Cleaning
    report_lines.append("## 3. Data Cleaning")

    report_lines.append("")

    report_lines.append(
        f"- Duplicate records before cleaning: {duplicate_rows_before}"
    )

    report_lines.append(
        f"- Duplicate records after cleaning: {duplicate_rows_after}"
    )

    report_lines.append(
        f"- Original missing TotalCharges values: "
        f"{original_missing_total_charges}"
    )

    report_lines.append(
        f"- Missing TotalCharges records with zero tenure: "
        f"{zero_tenure_missing_charges}"
    )

    report_lines.append(
        f"- Remaining missing values after cleaning: "
        f"{missing_after_cleaning}"
    )

    report_lines.append("")

    report_lines.append(
        "The missing TotalCharges values for zero-tenure "
        "customers were replaced with 0 rather than the "
        "dataset median. This preserves the logical meaning "
        "of accumulated charges for customers with zero months "
        "of tenure."
    )

    report_lines.append("")

    # Feature engineering
    report_lines.append("## 4. Feature Engineering")

    report_lines.append("")

    report_lines.append(
        f"- Cleaned dataset columns: {cleaned_df.shape[1]}"
    )

    report_lines.append(
        f"- Engineered dataset columns: {engineered_df.shape[1]}"
    )

    report_lines.append(
        f"- Additional engineered columns: "
        f"{engineered_df.shape[1] - cleaned_df.shape[1]}"
    )

    report_lines.append("")

    report_lines.append(
        "New features include tenure groups, monthly charge "
        "categories, service indicators, total subscribed "
        "services and average monthly spend."
    )

    report_lines.append("")

    # Statistical analysis
    report_lines.append("## 5. Statistical Analysis")

    report_lines.append("")

    report_lines.append("### Churn Distribution")

    report_lines.append("")

    report_lines.append(
        markdown_table(
            [
                "Customer Status",
                "Number of Customers",
                "Percentage"
            ],
            [
                [
                    "Retained",
                    f"{retained_customers:,}",
                    f"{retention_percentage:.2f}%"
                ],
                [
                    "Churned",
                    f"{churned_customers:,}",
                    f"{churn_percentage:.2f}%"
                ]
            ]
        )
    )

    report_lines.append("")

    report_lines.append("### Churn Patterns by Customer Category")

    report_lines.append("")

    for column, rates in churn_patterns.items():

        report_lines.append(
            f"#### {column}"
        )

        report_lines.append("")

        pattern_rows = [
            [
                str(category),
                f"{rate:.2f}%"
            ]
            for category, rate in rates.items()
        ]

        report_lines.append(
            markdown_table(
                ["Category", "Churn Rate"],
                pattern_rows
            )
        )

        report_lines.append("")

    report_lines.append(
        "These results describe associations in the dataset. "
        "They do not establish that any customer characteristic "
        "causes churn."
    )

    report_lines.append("")

    # Machine learning
    report_lines.append("## 6. Machine Learning Evaluation")

    report_lines.append("")

    report_lines.append(
        "The machine-learning experiment used a stratified "
        "75:25 training and testing split. Model selection "
        "was based on mean F1-score from five-fold stratified "
        "cross-validation on the training data."
    )

    report_lines.append("")

    report_lines.append("### Cross-Validation Comparison")

    report_lines.append("")

    cv_table_rows = []

    for result in cv_rows:

        cv_table_rows.append([
            result["model"],
            f'{result["accuracy"] * 100:.2f}%',
            f'{result["precision"] * 100:.2f}%',
            f'{result["recall"] * 100:.2f}%',
            f'{result["f1_score"] * 100:.2f}%',
            f'{result["roc_auc"] * 100:.2f}%'
        ])

    report_lines.append(
        markdown_table(
            [
                "Model",
                "Accuracy",
                "Precision",
                "Recall",
                "F1-score",
                "ROC-AUC"
            ],
            cv_table_rows
        )
    )

    report_lines.append("")

    report_lines.append("### Final Independent Test Results")

    report_lines.append("")

    report_lines.append(
        markdown_table(
            [
                "Metric",
                "Test Result"
            ],
            [
                ["Selected model", best_model],
                ["Accuracy", f"{test_accuracy * 100:.2f}%"],
                ["Precision", f"{test_precision * 100:.2f}%"],
                ["Recall", f"{test_recall * 100:.2f}%"],
                ["F1-score", f"{test_f1 * 100:.2f}%"],
                ["ROC-AUC", f"{test_roc_auc * 100:.2f}%"],
                [
                    "Average Precision",
                    f"{test_average_precision * 100:.2f}%"
                ],
                ["Specificity", f"{test_specificity * 100:.2f}%"]
            ]
        )
    )

    report_lines.append("")

    report_lines.append(
        f"The selected model was **{best_model}**, "
        "chosen using cross-validation F1-score."
    )

    report_lines.append("")

    if len(confusion) == 2:

        tn, fp = confusion[0]

        fn, tp = confusion[1]

        report_lines.append(
            "### Confusion Matrix"
        )

        report_lines.append("")

        report_lines.append(
            markdown_table(
                [
                    "Actual / Predicted",
                    "No Churn",
                    "Churn"
                ],
                [
                    [
                        "No Churn",
                        tn,
                        fp
                    ],
                    [
                        "Churn",
                        fn,
                        tp
                    ]
                ]
            )
        )

        report_lines.append("")

    # Explainability
    report_lines.append("## 7. Model Explainability")

    report_lines.append("")

    report_lines.append(
        "Permutation Feature Importance was used to estimate "
        "how much the model's predictive performance changes "
        "when individual features are shuffled."
    )

    report_lines.append("")

    feature_rows = []

    for _, row in top_features_df.iterrows():

        feature_rows.append([
            str(row["feature"]),
            f'{row["f1_importance_mean"]:.5f}',
            (
                f'{row["roc_auc_importance_mean"]:.5f}'
                if "roc_auc_importance_mean" in row
                and pd.notna(row["roc_auc_importance_mean"])
                else "N/A"
            )
        ])

    report_lines.append(
        markdown_table(
            [
                "Feature",
                "F1 Importance",
                "ROC-AUC Importance"
            ],
            feature_rows
        )
    )

    report_lines.append("")

    report_lines.append(
        "Feature importance indicates predictive reliance, "
        "not causation. Correlated and duplicated engineered "
        "features can influence the importance values."
    )

    report_lines.append("")

    # Visualizations
    report_lines.append("## 8. Data Visualizations")

    report_lines.append("")

    chart_files = [
        (
            "churn_distribution.png",
            "Customer Churn Distribution"
        ),
        (
            "churn_by_contract.png",
            "Churn Rate by Contract"
        ),
        (
            "churn_by_tenure_group.png",
            "Churn Rate by Tenure Group"
        ),
        (
            "feature_importance.png",
            "Permutation Feature Importance"
        ),
        (
            "cv_model_comparison.png",
            "Cross-Validation Model Comparison"
        ),
        (
            "confusion_matrix.png",
            "Confusion Matrix"
        )
    ]

    for filename, description in chart_files:

        chart_path = (
            output_path.parent
            / "visualizations"
            / filename
        )

        if chart_path.exists():

            report_lines.append(
                f"### {description}"
            )

            report_lines.append("")

            report_lines.append(
                f"![{description}]"
                f"(visualizations/{filename})"
            )

            report_lines.append("")

        else:

            report_lines.append(
                f"- {description}: Chart file not found."
            )

    # Limitations
    report_lines.append("## 9. Limitations")

    report_lines.append("")

    report_lines.append(
        "1. Results are based on one customer churn dataset."
    )

    report_lines.append(
        "2. The final test evaluation uses one stratified holdout split."
    )

    report_lines.append(
        "3. Cross-validation results reflect the training portion "
        "of the dataset."
    )

    report_lines.append(
        "4. Model performance may change on other datasets "
        "or future customer populations."
    )

    report_lines.append(
        "5. Permutation importance measures predictive reliance, "
        "not causal relationships."
    )

    report_lines.append(
        "6. Some engineered variables are redundant with original "
        "or other engineered columns."
    )

    report_lines.append("")

    # Conclusion
    report_lines.append("## 10. Conclusion")

    report_lines.append("")

    report_lines.append(
        "The CoDataAI analytical workflow successfully processed "
        "the Telco Customer Churn dataset through multiple "
        "specialized analytical components."
    )

    report_lines.append("")

    report_lines.append(
        f"The experiment selected {best_model} based on "
        f"cross-validation F1-score. Its independent test "
        f"F1-score was {test_f1 * 100:.2f}% and its test "
        f"ROC-AUC was {test_roc_auc * 100:.2f}%."
    )

    report_lines.append("")

    report_lines.append(
        "The findings demonstrate how coordinated data "
        "understanding, cleaning, statistical analysis, "
        "feature engineering, machine learning, explainability "
        "and visualization can support an automated analytics "
        "workflow."
    )

    report_lines.append("")

    report_lines.append("---")

    report_lines.append("")

    report_lines.append(
        "**Generated by CoDataAI - Automated Analytics Framework**"
    )

    report_lines.append("")

    # 15. Save Markdown report
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    report_content = "\n".join(
        report_lines
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as report_file:

        report_file.write(
            report_content
        )

    # 16. Display completion details
    print("\n========== REPORT GENERATION COMPLETED ==========")

    print("\nTotal customers:", total_customers)

    print("Overall churn rate:", round(churn_percentage, 2), "%")

    print("Selected model:", best_model)

    print("Final test F1-score:", round(test_f1, 4))

    print("\nReport saved:", output_path)

    print("\nReport size:", len(report_content), "characters")

    return {
        "report_path": str(output_path),
        "total_customers": total_customers,
        "churn_percentage": churn_percentage,
        "selected_model": best_model,
        "test_f1_score": test_f1,
        "report_characters": len(report_content)
    }
