
import pandas as pd
from pathlib import Path


def clean_dataset(input_path, output_path):

    input_path = Path(input_path)
    output_path = Path(output_path)

    # 1. Check input file
    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}"
        )

    # 2. Load dataset
    df = pd.read_csv(input_path)

    print("\n========== DATA CLEANING AGENT ==========")

    rows_before = len(df)

    print("\nOriginal dataset shape:")
    print(df.shape)

    # 3. Convert TotalCharges into numeric format
    if "TotalCharges" in df.columns:

        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"]
            .astype("string")
            .str.strip()
            .replace("", pd.NA),
            errors="coerce"
        )

    # 4. Convert tenure into numeric format
    if "tenure" in df.columns:

        df["tenure"] = pd.to_numeric(
            df["tenure"],
            errors="coerce"
        )

    # 5. Record missing values before cleaning
    missing_before = {
        column: int(count)
        for column, count in df.isnull().sum().items()
    }

    print("\nMissing values before cleaning:")
    print(df.isnull().sum())

    # 6. Check and remove duplicate rows
    duplicates_before = int(df.duplicated().sum())

    print("\nDuplicate rows before cleaning:")
    print(duplicates_before)

    df = df.drop_duplicates().copy()

    # 7. Identify identifier columns
    identifier_columns = [
        column
        for column in df.columns
        if column.lower() in [
            "customerid",
            "customer_id",
            "id"
        ]
    ]

    # 8. Handle missing target values
    target_columns = [
        column
        for column in df.columns
        if column.lower() == "churn"
    ]

    for column in target_columns:

        if df[column].isnull().any():

            raise ValueError(
                f"Missing values found in target column: {column}. "
                "Target values must not be imputed."
            )

    # 9. Handle missing identifier values
    for column in identifier_columns:

        if df[column].isnull().any():

            raise ValueError(
                f"Missing values found in identifier column: {column}"
            )

    # 10. Special handling for zero-tenure customers
    zero_tenure_corrections = 0

    if "TotalCharges" in df.columns and "tenure" in df.columns:

        zero_tenure_missing = (
            df["TotalCharges"].isnull()
            & df["tenure"].eq(0)
        )

        zero_tenure_corrections = int(
            zero_tenure_missing.sum()
        )

        df.loc[
            zero_tenure_missing,
            "TotalCharges"
        ] = 0.0

        print(
            "\nTotalCharges values corrected to 0 "
            "for zero-tenure customers:",
            zero_tenure_corrections
        )

    # 11. Identify numerical columns
    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    # 12. Handle remaining numerical missing values
    for column in numeric_columns:

        if df[column].isnull().any():

            median_value = df[column].median()

            if pd.isna(median_value):

                raise ValueError(
                    f"Cannot calculate median for {column}"
                )

            df[column] = df[column].fillna(
                median_value
            )

            print(
                f"Filled missing values in {column} "
                f"using median: {median_value}"
            )

    # 13. Identify non-numerical columns
    categorical_columns = df.select_dtypes(
        exclude="number"
    ).columns.tolist()

    # 14. Handle categorical missing values
    for column in categorical_columns:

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

            print(
                f"Filled missing values in {column} "
                f"using: {fill_value}"
            )

    # 15. Verify missing values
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
            f"Missing values remain: {remaining_missing}"
        )

    # 16. Save cleaned dataset
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False
    )

    # 17. Generate cleaning report
    report = {

        "rows_before": int(rows_before),

        "rows_after": int(len(df)),

        "columns": int(len(df.columns)),

        "duplicates_removed": duplicates_before,

        "missing_values_before": missing_before,

        "zero_tenure_corrections": zero_tenure_corrections,

        "missing_values_after": missing_after,

        "identifier_columns": identifier_columns,

        "cleaned_file": str(output_path)
    }

    # 18. Display results
    print("\n========== CLEANING RESULTS ==========")

    print("\nRows before cleaning:", rows_before)

    print("Rows after cleaning:", len(df))

    print("Duplicates removed:", duplicates_before)

    print(
        "Zero-tenure corrections:",
        zero_tenure_corrections
    )

    print("\nMissing values after cleaning:")
    print(df.isnull().sum())

    print("\nFinal dataset shape:")
    print(df.shape)

    print("\nCleaning report:")
    print(report)

    return report
