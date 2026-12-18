
from pathlib import Path

from src.agents.feature_engineering import (
    engineer_features,
    save_engineered_dataset
)


project_root = Path(__file__).resolve().parents[1]

input_path = (
    project_root
    / "data"
    / "processed"
    / "cleaned_customers.csv"
)

output_path = (
    project_root
    / "data"
    / "processed"
    / "engineered_customers.csv"
)

df = engineer_features(input_path)

save_engineered_dataset(df, output_path)

print("\nFEATURE ENGINEERING AGENT")
print("============================")

print("\nNew Columns:")
print(df.columns.tolist())

print("\nCustomer Feature Details:")
print(
    df[
        [
            "customer_id",
            "age_group",
            "spending_level",
            "annual_spend_estimate"
        ]
    ]
)
