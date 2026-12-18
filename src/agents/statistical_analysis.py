
import pandas as pd
from pathlib import Path


def analyze_dataset(file_path):

    file_path = Path(file_path)

    # 1. Check whether the dataset exists
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    # 2. Load cleaned dataset
    df = pd.read_csv(file_path)

    print("\n========== STATISTICAL ANALYSIS AGENT ==========")

    print("\nDataset shape:", df.shape)

    # 3. Identify identifier columns
    identifier_columns = [
        column
        for column in df.columns
        if column.lower() in [
            "customerid",
            "customer_id",
            "id"
        ]
    ]

    # 4. Identify numerical columns
    numeric_df = df.select_dtypes(
        include="number"
    )

    # 5. Calculate numerical statistics
    numerical_statistics = {}

    for column in numeric_df.columns:

        numerical_statistics[column] = {
            "mean": round(float(numeric_df[column].mean()), 2),

            "median": round(float(numeric_df[column].median()), 2),

            "standard_deviation": round(
                float(numeric_df[column].std()), 2
            ),

            "minimum": float(numeric_df[column].min()),

            "maximum": float(numeric_df[column].max())
        }

    # 6. Analyse categorical columns
    categorical_statistics = {}

    categorical_columns = [
        column
        for column in df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns
        if column not in identifier_columns
    ]

    for column in categorical_columns:

        categorical_statistics[column] = {
            str(key): int(value)
            for key, value in (
                df[column].value_counts(dropna=False).items()
            )
        }

    # 7. Calculate numerical correlations
    correlation = numeric_df.corr().round(4).to_dict()

    # 8. Calculate churn distribution
    churn_distribution = {}

    churn_column = None

    if "Churn" in df.columns:
        churn_column = "Churn"

    elif "churn" in df.columns:
        churn_column = "churn"

    if churn_column:

        churn_counts = df[churn_column].value_counts()

        churn_percentages = (
            df[churn_column].value_counts(normalize=True) * 100
        ).round(2)

        churn_distribution = {
            "counts": {
                str(key): int(value)
                for key, value in churn_counts.items()
            },

            "percentages": {
                str(key): float(value)
                for key, value in churn_percentages.items()
            }
        }

    # 9. Analyse churn across important customer categories
    churn_patterns = {}

    important_categories = [
        "Contract",
        "InternetService",
        "PaymentMethod",
        "TechSupport",
        "OnlineSecurity",
        "PaperlessBilling"
    ]

    if churn_column:

        for column in important_categories:

            if column in df.columns:

                churn_rate = (
                    df.groupby(column, dropna=False)[churn_column]
                    .apply(
                        lambda values: (
                            values.astype(str).str.lower() == "yes"
                        ).mean() * 100
                    )
                    .round(2)
                )

                churn_patterns[column] = {
                    str(key): float(value)
                    for key, value in churn_rate.items()
                }

    # 10. Generate final statistical report
    report = {

        "total_records": int(len(df)),

        "total_columns": int(len(df.columns)),

        "numerical_statistics": numerical_statistics,

        "categorical_statistics": categorical_statistics,

        "correlation": correlation,

        "churn_percentage": churn_distribution,

        "churn_patterns": churn_patterns
    }

    # 11. Display results
    print("\nNumerical Statistics:")

    for column, statistics in numerical_statistics.items():

        print(f"\n{column}:")
        for metric, value in statistics.items():
            print(f"  {metric}: {value}")

    print("\nChurn Distribution:")

    print(churn_distribution)

    print("\nChurn Patterns:")

    for column, values in churn_patterns.items():

        print(f"\n{column}:")

        for category, percentage in values.items():

            print(
                f"  {category}: {percentage}% churn"
            )

    print("\nCorrelation Analysis:")

    print(
        pd.DataFrame(correlation).round(4)
    )

    print("\n========== STATISTICAL ANALYSIS COMPLETED ==========")

    return report
