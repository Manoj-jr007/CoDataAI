
import pandas as pd
from pathlib import Path


def load_dataset(file_path):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    extension = file_path.suffix.lower()

    if extension == ".csv":
        df = pd.read_csv(file_path)

    elif extension in [".xlsx", ".xls"]:
        df = pd.read_excel(file_path)

    else:
        raise ValueError(
            "Only CSV and Excel files are supported."
        )

    return df


def understand_dataset(file_path):

    # Step 1: Load dataset
    df = load_dataset(file_path)

    # Step 2: Convert TotalCharges into numeric format
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(
            df["TotalCharges"].astype(str).str.strip(),
            errors="coerce"
        )

    # Step 3: Identify identifier columns
    identifier_columns = [
        column
        for column in df.columns
        if column.lower() in [
            "customerid",
            "customer_id",
            "id"
        ]
    ]

    # Step 4: Identify numeric columns
    numeric_columns = df.select_dtypes(
        include="number"
    ).columns.tolist()

    # Step 5: Identify categorical columns
    categorical_columns = [
        column
        for column in df.select_dtypes(
            include=["object", "category", "bool"]
        ).columns.tolist()
        if column not in identifier_columns
    ]

    # Step 6: Generate dataset report
    report = {

        "total_rows": int(df.shape[0]),

        "total_columns": int(df.shape[1]),

        "column_names": df.columns.tolist(),

        "identifier_columns": identifier_columns,

        "data_types": {
            column: str(dtype)
            for column, dtype in df.dtypes.items()
        },

        "missing_values": {
            column: int(count)
            for column, count in df.isnull().sum().items()
        },

        "duplicate_rows": int(df.duplicated().sum()),

        "numeric_columns": numeric_columns,

        "categorical_columns": categorical_columns,

        "statistical_summary": df.describe(
            include="all"
        ).to_dict()
    }

    return report
