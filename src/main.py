
from pathlib import Path

from src.agents.data_understanding import understand_dataset
from src.agents.data_cleaning import clean_dataset
from src.agents.statistical_analysis import analyze_dataset


def main():

    project_root = Path(__file__).resolve().parents[1]

    dataset_path = (
        project_root
        / "data"
        / "raw"
        / "sample_customers.csv"
    )

    cleaned_path = (
        project_root
        / "data"
        / "processed"
        / "cleaned_customers.csv"
    )

    print("\n========== CoDataAI ==========")

    # AGENT 1: DATA UNDERSTANDING
    print("\nDATA UNDERSTANDING AGENT")
    print("=============================\n")

    report = understand_dataset(dataset_path)

    print("Total Rows:", report["total_rows"])
    print("Total Columns:", report["total_columns"])
    print("Column Names:", report["column_names"])
    print("Data Types:", report["data_types"])
    print("Missing Values:", report["missing_values"])
    print("Duplicate Rows:", report["duplicate_rows"])
    print("Numeric Columns:", report["numeric_columns"])
    print("Categorical Columns:", report["categorical_columns"])

    # AGENT 2: DATA CLEANING
    print("\nDATA CLEANING AGENT")
    print("=============================\n")

    clean_report = clean_dataset(
        dataset_path,
        cleaned_path
    )

    print("\nCleaning completed successfully!")
    print("Cleaning Report:", clean_report)

    # AGENT 3: STATISTICAL ANALYSIS
    print("\nSTATISTICAL ANALYSIS AGENT")
    print("=============================\n")

    statistical_report = analyze_dataset(cleaned_path)

    print("Total Records:", statistical_report["total_records"])

    print("\nNumerical Statistics:")
    print(statistical_report["numerical_statistics"])

    print("\nCategorical Statistics:")
    print(statistical_report["categorical_statistics"])

    print("\nCorrelation:")
    print(statistical_report["correlation"])

    print("\nChurn Percentage:")
    print(statistical_report["churn_percentage"])


if __name__ == "__main__":
    main()
