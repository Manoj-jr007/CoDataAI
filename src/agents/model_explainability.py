
import json
import joblib
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance


def explain_model(
    dataset_path,
    model_path="reports/churn_model_cv.joblib",
    output_dir="reports"
):

    dataset_path = Path(dataset_path)
    model_path = Path(model_path)
    output_dir = Path(output_dir)

    print("\n========== MODEL EXPLAINABILITY AGENT ==========")

    # 1. Validate dataset
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    # 2. Validate trained model
    if not model_path.exists():
        raise FileNotFoundError(
            f"Trained model not found: {model_path}. "
            "Run the Machine Learning Agent first."
        )

    # 3. Load engineered dataset
    df = pd.read_csv(dataset_path)

    print("\nDataset shape:", df.shape)

    # 4. Identify churn target
    if "Churn" in df.columns:
        target_column = "Churn"

    elif "churn" in df.columns:
        target_column = "churn"

    else:
        raise ValueError(
            "Churn target column not found."
        )

    # 5. Convert target into binary values
    y = (
        df[target_column]
        .astype("string")
        .str.strip()
        .str.lower()
        .map({
            "no": 0,
            "yes": 1
        })
    )

    if y.isnull().any():
        raise ValueError(
            "Invalid or missing churn target values."
        )

    # 6. Identify identifier columns
    identifier_columns = [
        column
        for column in df.columns
        if column.lower() in [
            "customerid",
            "customer_id",
            "id"
        ]
    ]

    # 7. Separate features and target
    X = df.drop(
        columns=[
            target_column,
            *identifier_columns
        ]
    ).copy()

    # 8. Apply the same data preparation used during training
    if "TotalCharges" in X.columns:

        X["TotalCharges"] = pd.to_numeric(
            X["TotalCharges"],
            errors="coerce"
        )

    for column in X.select_dtypes(
        include=["object", "string"]
    ).columns:

        X[column] = X[column].apply(
            lambda value: (
                value.strip()
                if isinstance(value, str)
                else value
            )
        )

    # 9. Reproduce the original train/test split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))

    # 10. Load the previously trained model
    model = joblib.load(model_path)

    print("\nLoaded model:", model_path)

    # 11. Validate feature compatibility
    if hasattr(model, "feature_names_in_"):

        expected_features = list(
            model.feature_names_in_
        )

        if list(X_test.columns) != expected_features:
            raise ValueError(
                "Dataset features do not match "
                "the trained model's expected features."
            )

    # 12. Calculate permutation importance
    print("\nCalculating permutation importance...")
    print("Repeats per feature: 10")

    importance_results = permutation_importance(
        estimator=model,
        X=X_test,
        y=y_test,
        scoring={
            "f1": "f1",
            "roc_auc": "roc_auc"
        },
        n_repeats=10,
        random_state=42,
        n_jobs=1
    )

    # 13. Extract F1 importance
    f1_result = importance_results["f1"]

    # 14. Extract ROC-AUC importance
    roc_result = importance_results["roc_auc"]

    # 15. Create feature importance report
    importance_df = pd.DataFrame({

        "feature": X_test.columns,

        "f1_importance_mean": (
            f1_result.importances_mean
        ),

        "f1_importance_std": (
            f1_result.importances_std
        ),

        "roc_auc_importance_mean": (
            roc_result.importances_mean
        ),

        "roc_auc_importance_std": (
            roc_result.importances_std
        )
    })

    # 16. Sort features by F1 importance
    importance_df = importance_df.sort_values(
        by="f1_importance_mean",
        ascending=False
    ).reset_index(drop=True)

    # 17. Create output directory
    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # 18. Save feature importance CSV
    csv_path = (
        output_dir
        / "feature_importance.csv"
    )

    importance_df.to_csv(
        csv_path,
        index=False
    )

    # 19. Prepare JSON report
    top_features = []

    for _, row in importance_df.head(10).iterrows():

        top_features.append({

            "feature": str(row["feature"]),

            "f1_importance_mean": float(
                row["f1_importance_mean"]
            ),

            "f1_importance_std": float(
                row["f1_importance_std"]
            ),

            "roc_auc_importance_mean": float(
                row["roc_auc_importance_mean"]
            ),

            "roc_auc_importance_std": float(
                row["roc_auc_importance_std"]
            )
        })

    report = {

        "agent": "Model Explainability Agent",

        "method": "Permutation Feature Importance",

        "model": str(model_path),

        "test_records": int(len(X_test)),

        "features_analyzed": int(X_test.shape[1]),

        "repeats_per_feature": 10,

        "scoring_metrics": [
            "F1-score",
            "ROC-AUC"
        ],

        "top_features": top_features,

        "full_report": str(csv_path)
    }

    # 20. Save JSON report
    json_path = (
        output_dir
        / "feature_importance_report.json"
    )

    with open(
        json_path,
        "w",
        encoding="utf-8"
    ) as report_file:

        json.dump(
            report,
            report_file,
            indent=4
        )

    # 21. Display results
    print("\n========== FEATURE IMPORTANCE RESULTS ==========")

    print("\nTop 15 important features:")

    print(
        importance_df.head(15).to_string(
            index=False
        )
    )

    print("\nFeatures analyzed:", len(importance_df))

    print("\nSaved CSV:", csv_path)

    print("Saved JSON:", json_path)

    print("\n========== EXPLAINABILITY COMPLETED ==========")

    return importance_df, report
