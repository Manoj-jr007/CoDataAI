
import json
import re
import pandas as pd

from pathlib import Path

from src.agents.generic_data_understanding import (
    load_tabular_dataset,
    identify_identifier_columns,
    infer_numeric_columns
)


def parse_datetime_values(series, dayfirst=False):

    try:
        return pd.to_datetime(
            series,
            errors="coerce",
            format="mixed",
            dayfirst=dayfirst
        )

    except (TypeError, ValueError):

        return pd.to_datetime(
            series,
            errors="coerce",
            dayfirst=dayfirst
        )


def detect_datetime_columns(
    df,
    identifier_columns,
    excluded_columns,
    requested_columns=None,
    dayfirst=False
):

    if requested_columns is not None:

        invalid = [
            column
            for column in requested_columns
            if column not in df.columns
        ]

        if invalid:
            raise ValueError(
                f"Datetime columns not found: {invalid}"
            )

        return list(requested_columns)

    detected = []

    date_name_hints = [
        "date",
        "time",
        "timestamp",
        "created_at",
        "updated_at",
        "datetime"
    ]

    for column in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        if column in identifier_columns:
            continue

        if column in excluded_columns:
            continue

        values = df[column].dropna().astype(str)

        if len(values) < 3:
            continue

        if values.nunique() < 3:
            continue

        column_name = column.lower()

        name_suggests_date = any(
            hint in column_name
            for hint in date_name_hints
        )

        average_length = values.str.len().mean()

        if not name_suggests_date and average_length < 6:
            continue

        parsed = parse_datetime_values(
            values,
            dayfirst=dayfirst
        )

        conversion_ratio = (
            parsed.notna().sum() / len(values)
        )

        if (
            name_suggests_date
            and conversion_ratio >= 0.70
        ) or (
            conversion_ratio >= 0.95
            and average_length >= 6
        ):

            detected.append(column)

    return detected


def detect_text_columns(
    df,
    identifier_columns,
    excluded_columns,
    requested_columns=None
):

    if requested_columns is not None:

        invalid = [
            column
            for column in requested_columns
            if column not in df.columns
        ]

        if invalid:
            raise ValueError(
                f"Text columns not found: {invalid}"
            )

        return list(requested_columns)

    text_name_hints = [
        "description",
        "review",
        "comment",
        "message",
        "feedback",
        "content",
        "notes",
        "summary"
    ]

    detected = []

    for column in df.select_dtypes(
        include=["object", "string"]
    ).columns:

        if column in identifier_columns:
            continue

        if column in excluded_columns:
            continue

        values = df[column].dropna().astype(str)

        if values.empty:
            continue

        median_length = values.str.len().median()

        unique_ratio = (
            values.nunique() / len(values)
        )

        name_suggests_text = any(
            hint in column.lower()
            for hint in text_name_hints
        )

        is_long_text = (
            median_length >= 30
            and unique_ratio >= 0.20
            and values.nunique() >= 10
        )

        is_named_text = (
            name_suggests_text
            and median_length >= 10
        )

        if is_long_text or is_named_text:

            detected.append(column)

    return detected


def make_feature_name(column, suffix, existing_columns):

    base_name = re.sub(
        r"[^A-Za-z0-9_]+",
        "_",
        str(column).strip()
    ).strip("_")

    if not base_name:
        base_name = "column"

    feature_name = f"{base_name}_{suffix}"

    if feature_name not in existing_columns:
        return feature_name

    counter = 2

    while True:

        candidate = (
            f"{base_name}_{suffix}_{counter}"
        )

        if candidate not in existing_columns:
            return candidate

        counter += 1


def engineer_tabular_features(
    input_path,
    output_path,
    target_column=None,
    datetime_columns=None,
    text_columns=None,
    dayfirst=False,
    include_text_features=True
):

    input_path = Path(input_path)
    output_path = Path(output_path)

    print(
        "\n========== GENERIC FEATURE ENGINEERING AGENT =========="
    )

    # 1. Validate input
    if not input_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {input_path}"
        )

    # 2. Load dataset
    df, _ = load_tabular_dataset(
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
    identifier_columns = (
        identify_identifier_columns(df)
    )

    if target_column in identifier_columns:
        identifier_columns.remove(target_column)

    # 5. Convert numeric values stored as text
    df, numeric_like_columns = (
        infer_numeric_columns(
            df,
            identifier_columns + (
                [target_column]
                if target_column else []
            )
        )
    )

    # 6. Detect datetime columns
    excluded_columns = (
        [target_column]
        if target_column
        else []
    )

    detected_datetime_columns = (
        detect_datetime_columns(
            df,
            identifier_columns,
            excluded_columns,
            datetime_columns,
            dayfirst
        )
    )

    # 7. Detect free-text columns
    detected_text_columns = []

    if include_text_features:

        detected_text_columns = detect_text_columns(
            df,
            identifier_columns,
            excluded_columns + detected_datetime_columns,
            text_columns
        )

    elif text_columns is not None:

        raise ValueError(
            "Text feature generation is disabled."
        )

    # 8. Track generated features
    original_columns = set(df.columns)

    generated_features = []

    datetime_feature_details = {}

    text_feature_details = {}

    # 9. Create datetime features
    for column in detected_datetime_columns:

        parsed_dates = parse_datetime_values(
            df[column],
            dayfirst=dayfirst
        )

        valid_count = int(
            parsed_dates.notna().sum()
        )

        if valid_count == 0:

            if datetime_columns is not None:
                raise ValueError(
                    f"No valid dates found in {column}"
                )

            continue

        date_components = {

            "year": parsed_dates.dt.year,

            "month": parsed_dates.dt.month,

            "day": parsed_dates.dt.day,

            "dayofweek": parsed_dates.dt.dayofweek,

            "quarter": parsed_dates.dt.quarter,

            "is_weekend": (
                parsed_dates.dt.dayofweek
                .isin([5, 6])
                .astype("Int64")
            )
        }

        # Add hour only when actual time information exists
        has_time_component = (
            (parsed_dates.dt.hour != 0)
            | (parsed_dates.dt.minute != 0)
            | (parsed_dates.dt.second != 0)
        ).any()

        if has_time_component:

            date_components["hour"] = (
                parsed_dates.dt.hour
            )

        datetime_feature_details[column] = []

        for component_name, component_values in (
            date_components.items()
        ):

            feature_name = make_feature_name(
                column,
                component_name,
                set(df.columns)
            )

            df[feature_name] = component_values

            generated_features.append(
                feature_name
            )

            datetime_feature_details[column].append(
                feature_name
            )

    # 10. Create free-text features
    if include_text_features:

        for column in detected_text_columns:

            values = (
                df[column]
                .astype("string")
                .fillna("")
            )

            character_length = values.str.len()

            word_count = values.str.split().str.len()

            length_feature = make_feature_name(
                column,
                "character_count",
                set(df.columns)
            )

            words_feature = make_feature_name(
                column,
                "word_count",
                set(df.columns)
            )

            df[length_feature] = (
                character_length.astype("Int64")
            )

            df[words_feature] = (
                word_count.astype("Int64")
            )

            generated_features.extend([
                length_feature,
                words_feature
            ])

            text_feature_details[column] = [
                length_feature,
                words_feature
            ]

    # 11. Validate generated features
    if df.columns.duplicated().any():

        raise ValueError(
            "Duplicate feature names were generated."
        )

    # 12. Determine newly generated columns
    new_columns = [
        column
        for column in df.columns
        if column not in original_columns
    ]

    # 13. Save engineered dataset
    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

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

    # 14. Generate report
    report = {

        "input_file": input_path.name,

        "output_file": str(output_path),

        "rows": int(len(df)),

        "columns_before": int(columns_before),

        "columns_after": int(df.shape[1]),

        "identifier_columns": identifier_columns,

        "target_column": target_column,

        "numeric_like_columns_detected": numeric_like_columns,

        "datetime_columns_detected": detected_datetime_columns,

        "text_columns_detected": detected_text_columns,

        "datetime_features": datetime_feature_details,

        "text_features": text_feature_details,

        "generated_features": generated_features,

        "total_features_created": len(generated_features),

        "missing_values_after": int(
            df.isnull().sum().sum()
        )
    }

    # 15. Save feature engineering report
    report_path = output_path.with_name(
        output_path.stem + "_feature_report.json"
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

    # 16. Display results
    print("\nIdentifier columns:")
    print(identifier_columns)

    print("\nNumeric-like columns detected:")
    print(numeric_like_columns)

    print("\nDatetime columns detected:")
    print(detected_datetime_columns)

    print("\nText columns detected:")
    print(detected_text_columns)

    print("\nNew features created:")

    if generated_features:

        for feature in generated_features:
            print(" -", feature)

    else:

        print(
            "No additional features were appropriate "
            "for the detected column types."
        )

    print("\nRows before:", rows_before)

    print("Rows after:", len(df))

    print("Columns before:", columns_before)

    print("Columns after:", df.shape[1])

    print(
        "\nTotal new features:",
        len(generated_features)
    )

    print(
        "\nMissing values after:",
        report["missing_values_after"]
    )

    print("\nEngineered dataset saved:", output_path)

    print("Feature report saved:", report_path)

    print(
        "\n========== GENERIC FEATURE ENGINEERING COMPLETED =========="
    )

    return df, report
