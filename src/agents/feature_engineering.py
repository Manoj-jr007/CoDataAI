
import pandas as pd
from pathlib import Path


def engineer_features(file_path):

    file_path = Path(file_path)

    # 1. Check input file
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    # 2. Load cleaned dataset
    df = pd.read_csv(file_path)

    print("\n========== FEATURE ENGINEERING AGENT ==========")

    print("\nOriginal dataset shape:", df.shape)

    # 3. Validate required columns
    required_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
        "PhoneService",
        "InternetService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    # 4. Convert numerical columns
    numeric_columns = [
        "tenure",
        "MonthlyCharges",
        "TotalCharges"
    ]

    for column in numeric_columns:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    if df[numeric_columns].isnull().any().any():
        raise ValueError(
            "Missing or invalid numerical values found. "
            "Clean the dataset before feature engineering."
        )

    # 5. Create customer tenure groups
    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, float("inf")],
        labels=[
            "New",
            "Short-term",
            "Medium-term",
            "Long-term"
        ]
    )

    # 6. Create monthly charge categories
    def classify_monthly_charge(amount):

        if amount <= 35:
            return "Low"

        elif amount <= 70:
            return "Medium"

        else:
            return "High"

    df["monthly_charge_category"] = (
        df["MonthlyCharges"].apply(
            classify_monthly_charge
        )
    )

    # 7. Create service indicators
    service_columns = [
        "PhoneService",
        "InternetService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies"
    ]

    flag_columns = []

    for column in service_columns:

        values = (
            df[column]
            .astype(str)
            .str.strip()
            .str.lower()
        )

        # InternetService uses DSL, Fiber optic and No
        if column == "InternetService":
            df[column + "_flag"] = (
                values.ne("no").astype(int)
            )

        else:
            df[column + "_flag"] = (
                values.eq("yes").astype(int)
            )

        flag_columns.append(column + "_flag")

    # 8. Calculate total subscribed services
    df["total_services"] = df[
        flag_columns
    ].sum(axis=1)

    # 9. Create online security indicator
    df["has_online_security"] = (
        df["OnlineSecurity_flag"]
    )

    # 10. Create technical support indicator
    df["has_tech_support"] = (
        df["TechSupport_flag"]
    )

    # 11. Create internet service indicator
    df["has_internet_service"] = (
        df["InternetService_flag"]
    )

    # 12. Calculate average monthly spend
    df["average_monthly_spend"] = 0.0

    nonzero_tenure = df["tenure"] > 0

    df.loc[
        nonzero_tenure,
        "average_monthly_spend"
    ] = (
        df.loc[nonzero_tenure, "TotalCharges"]
        / df.loc[nonzero_tenure, "tenure"]
    )

    df["average_monthly_spend"] = (
        df["average_monthly_spend"].round(2)
    )

    # 13. Verify engineered features
    new_features = [
        "tenure_group",
        "monthly_charge_category",
        *flag_columns,
        "total_services",
        "has_online_security",
        "has_tech_support",
        "has_internet_service",
        "average_monthly_spend"
    ]

    if len(new_features) != 16:
        raise ValueError(
            "Unexpected number of engineered features."
        )

    # Verify binary indicators
    binary_columns = [
        *flag_columns,
        "has_online_security",
        "has_tech_support",
        "has_internet_service"
    ]

    for column in binary_columns:
        if not df[column].isin([0, 1]).all():
            raise ValueError(
                f"Invalid binary values in {column}"
            )

    # 14. Display results
    print("\nNew features created:")

    for feature in new_features:
        print(" -", feature)

    print("\nTenure group distribution:")
    print(df["tenure_group"].value_counts())

    print("\nMonthly charge category distribution:")
    print(df["monthly_charge_category"].value_counts())

    print("\nTotal services distribution:")
    print(df["total_services"].value_counts().sort_index())

    print("\nInternet service distribution:")
    print(df["has_internet_service"].value_counts())

    print("\nEngineered dataset shape:", df.shape)

    print("\n========== FEATURE ENGINEERING COMPLETED ==========")

    return df


def save_engineered_dataset(df, output_path):

    output_path = Path(output_path)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(
        output_path,
        index=False
    )

    print("\nEngineered dataset saved:", output_path)
