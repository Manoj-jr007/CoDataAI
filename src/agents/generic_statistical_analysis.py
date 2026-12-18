
import json
import pandas as pd

from pathlib import Path

from src.agents.generic_data_understanding import (
    load_tabular_dataset,
    identify_identifier_columns
)


def safe_number(value):

    if pd.isna(value):
        return None

    return float(value)


def detect_target_type(series):

    """
    Automatically identify whether a target is suitable
    for classification or regression.
    """

    non_missing = series.dropna()

    if non_missing.empty:
        return "unknown"

    # Non-numeric targets are classification targets.
    if not pd.api.types.is_numeric_dtype(series):

        return "classification"

    unique_count = non_missing.nunique()

    row_count = len(non_missing)

    # Small-cardinality numerical targets are treated
    # as classification targets.
    threshold = max(20, int(row_count * 0.05))

    if unique_count <= threshold:

        return "classification"

    return "regression"


def analyze_tabular_dataset(
    file_path,
    target_column=None,
    identifier_columns=None,
    output_path="reports/generic_statistical_report.json"
):

    file_path = Path(file_path)
    output_path = Path(output_path)

    print(
        "\n========== GENERIC STATISTICAL ANALYSIS AGENT =========="
    )

    # 1. Load dataset
    df, _ = load_tabular_dataset(file_path)

    print("\nDataset shape:", df.shape)

    # 2. Validate target column
    if target_column is not None:

        if target_column not in df.columns:

            raise ValueError(
                f"Target column not found: {target_column}"
            )

    # 3. Detect identifiers
    detected_identifiers = identify_identifier_columns(df)

    if identifier_columns is None:

        final_identifiers = detected_identifiers

    else:

        invalid = [
            column for column in identifier_columns
            if column not in df.columns
        ]

        if invalid:

            raise ValueError(
                f"Identifier columns not found: {invalid}"
            )

        final_identifiers = list(
            dict.fromkeys(
                detected_identifiers + identifier_columns
            )
        )

    # Do not exclude the selected target as an identifier.
    if target_column in final_identifiers:

        final_identifiers.remove(target_column)

    # 4. Identify numerical and categorical columns
    numeric_columns = [
        column
        for column in df.select_dtypes(include="number").columns
        if column not in final_identifiers
    ]

    categorical_columns = [
        column
        for column in df.select_dtypes(
            include=["object", "category", "bool", "string"]
        ).columns
        if column not in final_identifiers
    ]

    datetime_columns = [
        column
        for column in df.columns
        if pd.api.types.is_datetime64_any_dtype(df[column])
    ]

    # 5. Separate binary and continuous numerical columns
    binary_numeric_columns = []
    continuous_numeric_columns = []

    for column in numeric_columns:

        unique_values = df[column].dropna().nunique()

        if unique_values <= 2:

            binary_numeric_columns.append(column)

        else:

            continuous_numeric_columns.append(column)

    # 6. Numerical statistics
    numerical_statistics = {}

    for column in numeric_columns:

        series = df[column]

        numerical_statistics[column] = {

            "count": int(series.count()),

            "missing_values": int(series.isnull().sum()),

            "mean": safe_number(series.mean()),

            "median": safe_number(series.median()),

            "standard_deviation": safe_number(series.std()),

            "minimum": safe_number(series.min()),

            "maximum": safe_number(series.max()),

            "q1": safe_number(series.quantile(0.25)),

            "q3": safe_number(series.quantile(0.75)),

            "skewness": safe_number(series.skew()),

            "variable_type": (
                "binary"
                if column in binary_numeric_columns
                else "continuous"
            )
        }

    # 7. Categorical statistics
    categorical_statistics = {}

    for column in categorical_columns:

        value_counts = (
            df[column]
            .value_counts(dropna=False)
            .head(10)
        )

        categorical_statistics[column] = {

            "unique_values": int(
                df[column].nunique(dropna=True)
            ),

            "most_frequent_value": (
                str(value_counts.index[0])
                if not value_counts.empty
                else None
            ),

            "top_frequencies": {
                str(key): int(value)
                for key, value in value_counts.items()
            }
        }

    # 8. Correlation analysis
    correlation_matrix = {}

    if len(numeric_columns) >= 2:

        correlation_df = df[
            numeric_columns
        ].corr(method="pearson")

        correlation_matrix = {
            column: {
                other_column: safe_number(value)
                for other_column, value in values.items()
            }
            for column, values in correlation_df.to_dict().items()
        }

    # 9. Outlier detection for continuous numerical variables
    outlier_statistics = {}

    for column in continuous_numeric_columns:

        series = df[column].dropna()

        if len(series) < 4:
            continue

        q1 = series.quantile(0.25)
        q3 = series.quantile(0.75)

        iqr = q3 - q1

        lower_limit = q1 - 1.5 * iqr
        upper_limit = q3 + 1.5 * iqr

        outlier_count = int(
            (
                (series < lower_limit)
                | (series > upper_limit)
            ).sum()
        )

        outlier_statistics[column] = {

            "lower_limit": safe_number(lower_limit),

            "upper_limit": safe_number(upper_limit),

            "outlier_count": outlier_count
        }

    # 10. Target analysis
    target_statistics = {}

    if target_column is not None:

        target_series = df[target_column]

        target_type = detect_target_type(target_series)

        target_statistics = {

            "target_column": target_column,

            "target_type": target_type,

            "total_records": int(len(target_series)),

            "missing_values": int(
                target_series.isnull().sum()
            )
        }

        if target_type == "classification":

            target_counts = (
                target_series
                .value_counts(dropna=False)
            )

            target_percentages = (
                target_series
                .value_counts(normalize=True, dropna=False)
                .mul(100)
                .round(2)
            )

            target_statistics["counts"] = {

                str(key): int(value)
                for key, value in target_counts.items()
            }

            target_statistics["percentages"] = {

                str(key): float(value)
                for key, value in target_percentages.items()
            }

            target_statistics["unique_classes"] = int(
                target_series.nunique(dropna=True)
            )

        elif target_type == "regression":

            target_statistics["descriptive_statistics"] = {

                "count": int(target_series.count()),

                "mean": safe_number(target_series.mean()),

                "median": safe_number(target_series.median()),

                "standard_deviation": safe_number(
                    target_series.std()
                ),

                "minimum": safe_number(target_series.min()),

                "maximum": safe_number(target_series.max()),

                "q1": safe_number(
                    target_series.quantile(0.25)
                ),

                "q3": safe_number(
                    target_series.quantile(0.75)
                ),

                "skewness": safe_number(
                    target_series.skew()
                )
            }

    # 11. Generate statistical report
    report = {

        "file_name": file_path.name,

        "total_records": int(len(df)),

        "total_columns": int(len(df.columns)),

        "identifier_columns": final_identifiers,

        "numeric_columns": numeric_columns,

        "binary_numeric_columns": binary_numeric_columns,

        "continuous_numeric_columns": continuous_numeric_columns,

        "categorical_columns": categorical_columns,

        "datetime_columns": datetime_columns,

        "total_missing_values": int(
            df.isnull().sum().sum()
        ),

        "duplicate_rows": int(df.duplicated().sum()),

        "numerical_statistics": numerical_statistics,

        "categorical_statistics": categorical_statistics,

        "correlation_matrix": correlation_matrix,

        "outlier_statistics": outlier_statistics,

        "target_statistics": target_statistics
    }

    # 12. Save JSON report
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as report_file:

        json.dump(
            report,
            report_file,
            indent=4
        )

    # 13. Display results
    print("\nBinary numerical columns:")
    print(binary_numeric_columns)

    print("\nContinuous numerical columns:")
    print(continuous_numeric_columns)

    print("\nCategorical columns:")
    print(categorical_columns)

    print("\nPotential continuous numerical outliers:")

    for column, statistics in outlier_statistics.items():

        print(
            f"{column}: "
            f"{statistics['outlier_count']} potential outliers"
        )

    print("\nTarget analysis:")

    if target_statistics:

        print("Target:", target_statistics["target_column"])

        print("Detected task:", target_statistics["target_type"])

        if target_statistics["target_type"] == "classification":

            print("Class distribution:")
            print(target_statistics["counts"])

        elif target_statistics["target_type"] == "regression":

            print("Regression descriptive statistics:")
            print(
                target_statistics["descriptive_statistics"]
            )

    print("\nReport saved:", output_path)

    print(
        "\n========== GENERIC STATISTICAL ANALYSIS COMPLETED =========="
    )

    return report
