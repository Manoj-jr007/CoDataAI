
import pandas as pd
from pathlib import Path


def load_tabular_dataset(file_path):

    file_path = Path(file_path)

    # 1. Validate file
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    extension = file_path.suffix.lower()

    # 2. Load CSV
    if extension == ".csv":

        try:
            df = pd.read_csv(
                file_path,
                encoding="utf-8-sig",
                low_memory=False
            )

        except UnicodeDecodeError:

            df = pd.read_csv(
                file_path,
                encoding="cp1252",
                low_memory=False
            )

    # 3. Load Excel
    elif extension in [".xlsx", ".xls"]:

        df = pd.read_excel(file_path)

    else:
        raise ValueError(
            "Supported formats are CSV, XLSX and XLS."
        )

    # 4. Validate dataset
    if df.empty:
        raise ValueError(
            "The uploaded dataset is empty."
        )

    # 5. Clean column names
    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    # 6. Check duplicate column names
    if not df.columns.is_unique:

        duplicates = df.columns[
            df.columns.duplicated()
        ].tolist()

        raise ValueError(
            f"Duplicate column names found: {duplicates}"
        )

    # 7. Identify completely empty columns
    empty_columns = df.columns[
        df.isnull().all()
    ].tolist()

    return df, {
        "empty_columns": empty_columns
    }


def identify_identifier_columns(df):

    identifier_candidates = []

    for column in df.columns:

        column_name = str(column).lower().replace(
            " ",
            ""
        )

        unique_ratio = (
            df[column].nunique(dropna=True)
            / len(df)
        )

        looks_like_id = (
            column_name == "id"
            or column_name.endswith("id")
            or column_name.startswith("id")
        )

        high_cardinality = (
            unique_ratio >= 0.95
            and df[column].dtype == "object"
        )

        if looks_like_id or high_cardinality:

            identifier_candidates.append(column)

    return identifier_candidates


def infer_numeric_columns(df, identifier_columns):

    numeric_like_columns = []

    for column in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        # Do not convert identifier columns
        if column in identifier_columns:
            continue

        # Remove unnecessary spaces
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

        # Try numeric conversion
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

        # Convert if at least 95% of existing values are numeric
        if conversion_ratio >= 0.95:

            df[column] = converted

            numeric_like_columns.append(column)

    return df, numeric_like_columns


def understand_tabular_dataset(file_path):

    print(
        "\n========== GENERIC DATA UNDERSTANDING AGENT =========="
    )

    # 1. Load dataset
    df, load_report = load_tabular_dataset(
        file_path
    )

    # 2. Detect possible identifier columns
    identifier_candidates = identify_identifier_columns(
        df
    )

    # 3. Detect numbers stored as text
    df, numeric_like_columns = infer_numeric_columns(
        df,
        identifier_candidates
    )

    # 4. Identify numerical columns
    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    # 5. Identify categorical columns
    categorical_columns = df.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    # 6. Identify datetime columns
    datetime_columns = df.select_dtypes(
        include=["datetime"]
    ).columns.tolist()

    # 7. Calculate missing values
    missing_values = {
        column: int(count)
        for column, count in df.isnull().sum().items()
    }

    # 8. Calculate duplicate rows
    duplicate_rows = int(
        df.duplicated().sum()
    )

    # 9. Calculate numerical summary
    numerical_summary = {}

    for column in numeric_columns:

        numerical_summary[column] = {

            "mean": (
                float(df[column].mean())
                if pd.notna(df[column].mean())
                else None
            ),

            "median": (
                float(df[column].median())
                if pd.notna(df[column].median())
                else None
            ),

            "minimum": (
                float(df[column].min())
                if pd.notna(df[column].min())
                else None
            ),

            "maximum": (
                float(df[column].max())
                if pd.notna(df[column].max())
                else None
            )
        }

    # 10. Calculate categorical summary
    categorical_summary = {}

    for column in categorical_columns:

        categorical_summary[column] = {

            "unique_values": int(
                df[column].nunique(dropna=True)
            ),

            "top_values": {
                str(key): int(value)
                for key, value in (
                    df[column]
                    .value_counts()
                    .head(5)
                    .items()
                )
            }
        }

    # 11. Generate complete report
    report = {

        "file_name": Path(file_path).name,

        "total_rows": int(df.shape[0]),

        "total_columns": int(df.shape[1]),

        "column_names": df.columns.tolist(),

        "data_types": {
            column: str(dtype)
            for column, dtype in df.dtypes.items()
        },

        "numeric_columns": numeric_columns,

        "numeric_like_columns_detected": numeric_like_columns,

        "categorical_columns": categorical_columns,

        "datetime_columns": datetime_columns,

        "identifier_candidates": identifier_candidates,

        "missing_values": missing_values,

        "total_missing_values": int(
            df.isnull().sum().sum()
        ),

        "duplicate_rows": duplicate_rows,

        "empty_columns": load_report["empty_columns"],

        "numerical_summary": numerical_summary,

        "categorical_summary": categorical_summary,

        "memory_usage_mb": round(
            df.memory_usage(deep=True).sum()
            / (1024 * 1024),
            2
        )
    }

    # 12. Display results
    print("\nFile:", report["file_name"])

    print("\nTotal rows:", report["total_rows"])

    print("Total columns:", report["total_columns"])

    print("\nNumerical columns:")
    print(numeric_columns)

    print("\nNumbers detected from text columns:")
    print(numeric_like_columns)

    print("\nCategorical columns:")
    print(categorical_columns)

    print("\nDatetime columns:")
    print(datetime_columns)

    print("\nPossible identifier columns:")
    print(identifier_candidates)

    print("\nTotal missing values:")
    print(report["total_missing_values"])

    print("\nDuplicate rows:")
    print(duplicate_rows)

    print("\nNumerical summary:")

    for column, values in numerical_summary.items():

        print(f"\n{column}:")

        for metric, value in values.items():

            print(f"  {metric}: {value}")

    print(
        "\n========== DATA UNDERSTANDING COMPLETED =========="
    )

    return df, report
