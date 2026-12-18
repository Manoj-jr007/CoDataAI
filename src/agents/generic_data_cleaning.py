
import json
import pandas as pd

from pathlib import Path

from src.agents.generic_data_understanding import (
    load_tabular_dataset,
    identify_identifier_columns
)


def convert_numeric_like_columns(df, excluded_columns):

    numeric_like_columns = []

    for column in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        if column in excluded_columns:
            continue

        values = (
            df[column]
            .astype("string")
            .str.strip()
            .replace("", pd.NA)
        )

        valid_count = int(
            values.notna().sum()
        )

        if valid_count == 0:
            continue

        converted = pd.to_numeric(
            values,
            errors="coerce"
        )

        successful_count = int(
            converted.notna().sum()
        )

        conversion_ratio = (
            successful_count / valid_count
        )

        if conversion_ratio >= 0.95:

            df[column] = converted

            numeric_like_columns.append(column)

    return df, numeric_like_columns


def clean_tabular_dataset(
    input_path,
    output_path,
    target_column=None,
    identifier_columns=None,
    drop_duplicates=True
):

    input_path = Path(input_path)
    output_path = Path(output_path)

    print(
        "\n========== GENERIC DATA CLEANING AGENT =========="
    )

    # 1. Validate input file
    if not input_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {input_path}"
        )

    # 2. Load dataset
    df, load_report = load_tabular_dataset(
        input_path
    )

    rows_before = len(df)

    columns_before = len(df.columns)

    print("\nOriginal dataset shape:", df.shape)

    # 3. Validate target column
    if target_column is not None:

        if target_column not in df.columns:

            raise ValueError(
                f"Target column not found: {target_column}"
            )

    # 4. Identify possible identifier columns
    automatic_identifiers = (
        identify_identifier_columns(df)
    )

    if identifier_columns is None:

        final_identifiers = automatic_identifiers

    else:

        invalid_identifiers = [
            column
            for column in identifier_columns
            if column not in df.columns
        ]

        if invalid_identifiers:

            raise ValueError(
                f"Identifier columns not found: "
                f"{invalid_identifiers}"
            )

        final_identifiers = list(
            dict.fromkeys(
                automatic_identifiers + identifier_columns
            )
        )

    # Target must not be treated as an identifier
    if target_column in final_identifiers:

        final_identifiers.remove(
            target_column
        )

    # 5. Identify numeric-like columns
    df, numeric_like_columns = (
        convert_numeric_like_columns(
            df,
            final_identifiers + (
                [target_column]
                if target_column else []
            )
        )
    )

    # 6. Identify completely empty columns
    empty_columns = df.columns[
        df.isnull().all()
    ].tolist()

    # Do not silently remove an empty target
    if target_column in empty_columns:

        raise ValueError(
            f"Target column '{target_column}' is completely empty."
        )

    # Remove completely empty non-target columns
    df = df.drop(
        columns=empty_columns
    ).copy()

    # 7. Record missing values before cleaning
    missing_before = {
        column: int(count)
        for column, count in df.isnull().sum().items()
    }

    total_missing_before = int(
        df.isnull().sum().sum()
    )

    duplicates_before = int(
        df.duplicated().sum()
    )

    print("\nMissing values before cleaning:")

    print(
        pd.Series(missing_before)
    )

    print("\nDuplicate rows before cleaning:")

    print(duplicates_before)

    # 8. Remove duplicate rows
    if drop_duplicates:

        df = df.drop_duplicates().copy()

    duplicates_removed = (
        duplicates_before
        if drop_duplicates
        else 0
    )

    # 9. Handle missing target values
    rows_removed_target = 0

    if target_column is not None:

        missing_target = df[target_column].isnull()

        rows_removed_target = int(
            missing_target.sum()
        )

        df = df.loc[
            ~missing_target
        ].copy()

        print(
            "\nRows removed due to missing target:",
            rows_removed_target
        )

    # 10. Handle missing identifier values
    rows_removed_identifiers = 0

    for column in final_identifiers:

        if column not in df.columns:
            continue

        missing_identifier = df[column].isnull()

        removed_count = int(
            missing_identifier.sum()
        )

        rows_removed_identifiers += removed_count

        if removed_count > 0:

            df = df.loc[
                ~missing_identifier
            ].copy()

            print(
                f"\nRemoved {removed_count} rows "
                f"with missing identifier: {column}"
            )

    if df.empty:

        raise ValueError(
            "No records remain after cleaning."
        )

    # 11. Identify numerical columns
    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    # 12. Impute missing numerical values
    numeric_imputations = {}

    protected_columns = (
        final_identifiers
        + ([target_column] if target_column else [])
    )

    for column in numeric_columns:

        if column in protected_columns:
            continue

        if df[column].isnull().any():

            median_value = df[column].median()

            if pd.isna(median_value):

                raise ValueError(
                    f"Cannot calculate median for {column}"
                )

            df[column] = df[column].fillna(
                median_value
            )

            numeric_imputations[column] = float(
                median_value
            )

    # 13. Identify categorical columns
    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    # 14. Impute missing categorical values
    categorical_imputations = {}

    for column in categorical_columns:

        if column in protected_columns:
            continue

        if df[column].isnull().any():

            mode_values = df[column].mode(
                dropna=True
            )

            if not mode_values.empty:

                fill_value = mode_values.iloc[0]

            else:

                fill_value = "Unknown"

            df[column] = df[column].fillna(
                fill_value
            )

            categorical_imputations[column] = str(
                fill_value
            )

    # 15. Verify remaining missing values
    missing_after = {
        column: int(count)
        for column, count in df.isnull().sum().items()
    }

    remaining_missing = {
        column: count
        for column, count in missing_after.items()
        if count > 0
    }

    if remaining_missing:

        raise ValueError(
            f"Missing values remain after cleaning: "
            f"{remaining_missing}"
        )

    # 16. Create output directory
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # 17. Save cleaned dataset
    extension = output_path.suffix.lower()

    if extension == ".csv":

        df.to_csv(
            output_path,
            index=False
        )

    elif extension == ".xlsx":

        df.to_excel(
            output_path,
            index=False
        )

    else:

        raise ValueError(
            "Output format must be CSV or XLSX."
        )

    # 18. Generate cleaning report
    report = {

        "input_file": input_path.name,

        "output_file": str(output_path),

        "rows_before": int(rows_before),

        "rows_after": int(len(df)),

        "columns_before": int(columns_before),

        "columns_after": int(len(df.columns)),

        "duplicates_before": int(duplicates_before),

        "duplicates_removed": int(duplicates_removed),

        "empty_columns_removed": empty_columns,

        "numeric_like_columns_detected": numeric_like_columns,

        "identifier_columns": final_identifiers,

        "target_column": target_column,

        "rows_removed_due_to_missing_target": int(
            rows_removed_target
        ),

        "rows_removed_due_to_missing_identifiers": int(
            rows_removed_identifiers
        ),

        "missing_values_before": missing_before,

        "total_missing_values_before": total_missing_before,

        "numeric_imputations": numeric_imputations,

        "categorical_imputations": categorical_imputations,

        "missing_values_after": missing_after,

        "total_missing_values_after": int(
            df.isnull().sum().sum()
        )
    }

    # 19. Save report as JSON
    report_path = output_path.with_name(
        output_path.stem + "_cleaning_report.json"
    )

    with open(
        report_path,
        "w",
        encoding="utf-8"
    ) as report_file:

        json.dump(
            report,
            report_file,
            indent=4
        )

    # 20. Display results
    print("\n========== CLEANING RESULTS ==========")

    print("\nRows before:", rows_before)

    print("Rows after:", len(df))

    print("Duplicates removed:", duplicates_removed)

    print("Empty columns removed:", empty_columns)

    print(
        "Numeric-like columns detected:",
        numeric_like_columns
    )

    print(
        "\nNumerical imputations:",
        numeric_imputations
    )

    print(
        "Categorical imputations:",
        categorical_imputations
    )

    print(
        "\nRemaining missing values:",
        report["total_missing_values_after"]
    )

    print("\nCleaned dataset shape:", df.shape)

    print("\nCleaned dataset saved:", output_path)

    print("Cleaning report saved:", report_path)

    print(
        "\n========== GENERIC DATA CLEANING COMPLETED =========="
    )

    return df, report
