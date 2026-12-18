
import json
import warnings

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from pathlib import Path


def _save_json(data, path):
    """Save JSON-compatible explanation results."""

    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, indent=4, ensure_ascii=False)


def explain_generic_model(
    model,
    engineered_path,
    ml_report,
    output_dir="reports/generic_explainability",
    max_explain_rows=100,
    background_rows=50,
    random_state=42
):
    """
    Generate generic SHAP explanations for a fitted
    Scikit-learn preprocessing + model pipeline.

    Supports compatible tree-based and linear estimators.
    """

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n========== CODATAAI EXPLAINABILITY AGENT ==========")

    result = {
        "status": "FAILED",
        "method": "SHAP",
        "model": ml_report.get("best_model"),
        "task_type": ml_report.get("task_type"),
        "target_column": ml_report.get("target_column"),
        "global_feature_importance": [],
        "explanation_rows": 0,
        "plots": {},
        "error": None
    }

    try:
        # ------------------------------------------------
        # STEP 1: VALIDATE MODEL PIPELINE
        # ------------------------------------------------

        if not hasattr(model, "named_steps"):
            raise ValueError(
                "The supplied model is not a Scikit-learn Pipeline."
            )

        if "preprocessing" not in model.named_steps:
            raise ValueError(
                "Preprocessing step was not found."
            )

        if "model" not in model.named_steps:
            raise ValueError(
                "Estimator step was not found."
            )

        preprocessor = model.named_steps["preprocessing"]
        estimator = model.named_steps["model"]

        # ------------------------------------------------
        # STEP 2: LOAD ENGINEERED DATASET
        # ------------------------------------------------

        data_path = Path(engineered_path)

        if not data_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {data_path}"
            )

        df = pd.read_csv(data_path)

        target = ml_report["target_column"]

        if target not in df.columns:
            raise ValueError(
                f"Target column '{target}' was not found."
            )

        # Use the exact features selected by the ML agent.
        numeric_features = ml_report["numeric_features"]
        categorical_features = ml_report["categorical_features"]

        feature_columns = (
            numeric_features + categorical_features
        )

        missing_columns = [
            column
            for column in feature_columns
            if column not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing model features: {missing_columns}"
            )

        X = df[feature_columns].copy()

        # ------------------------------------------------
        # STEP 3: REPRODUCE FEATURE PREPARATION
        # ------------------------------------------------

        for column in numeric_features:
            X[column] = pd.to_numeric(
                X[column],
                errors="coerce"
            )

        for column in categorical_features:
            X[column] = X[column].map(
                lambda value: (
                    str(value).strip()
                    if pd.notna(value)
                    else np.nan
                )
            )

        X = X.replace(
            [np.inf, -np.inf],
            np.nan
        )

        if X.empty:
            raise ValueError(
                "No records available for explanation."
            )

        # ------------------------------------------------
        # STEP 4: SAMPLE DATA
        # ------------------------------------------------

        rng = np.random.default_rng(random_state)

        explain_count = min(
            max_explain_rows,
            len(X)
        )

        background_count = min(
            background_rows,
            len(X)
        )

        explain_indices = rng.choice(
            len(X),
            size=explain_count,
            replace=False
        )

        background_indices = rng.choice(
            len(X),
            size=background_count,
            replace=False
        )

        X_explain = X.iloc[explain_indices].copy()
        X_background = X.iloc[background_indices].copy()

        # ------------------------------------------------
        # STEP 5: TRANSFORM FEATURES
        # ------------------------------------------------

        transformed_background = preprocessor.transform(
            X_background
        )

        transformed_explain = preprocessor.transform(
            X_explain
        )

        # Convert sparse matrices to dense arrays
        if hasattr(transformed_background, "toarray"):
            transformed_background = (
                transformed_background.toarray()
            )

        if hasattr(transformed_explain, "toarray"):
            transformed_explain = (
                transformed_explain.toarray()
            )

        transformed_background = np.asarray(
            transformed_background
        )

        transformed_explain = np.asarray(
            transformed_explain
        )

        # Get names after one-hot encoding
        feature_names = list(
            preprocessor.get_feature_names_out()
        )

        # ------------------------------------------------
        # STEP 6: CREATE SHAP EXPLAINER
        # ------------------------------------------------

        print("\nCreating SHAP explainer...")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            explainer = shap.Explainer(
                estimator,
                transformed_background,
                feature_names=feature_names
            )

            shap_explanation = explainer(
                transformed_explain
            )

        shap_values = np.asarray(
            shap_explanation.values
        )

        # ------------------------------------------------
        # STEP 7: HANDLE MODEL OUTPUT DIMENSIONS
        # ------------------------------------------------

        if shap_values.ndim == 2:

            values_for_plot = shap_values

            global_values = np.mean(
                np.abs(shap_values),
                axis=0
            )

        elif shap_values.ndim == 3:

            # Multiclass classification:
            # Average feature importance across classes.
            global_values = np.mean(
                np.abs(shap_values),
                axis=(0, 2)
            )

            # Select the second class for binary output,
            # otherwise use the first output for the plot.
            selected_class = (
                1 if shap_values.shape[2] == 2 else 0
            )

            values_for_plot = shap_values[
                :, :, selected_class
            ]

        else:

            raise ValueError(
                "Unsupported SHAP output dimensions: "
                f"{shap_values.shape}"
            )

        if len(feature_names) != len(global_values):
            raise ValueError(
                "SHAP feature count does not match feature names."
            )

        # ------------------------------------------------
        # STEP 8: GLOBAL FEATURE IMPORTANCE
        # ------------------------------------------------

        importance_df = pd.DataFrame({
            "feature": feature_names,
            "mean_absolute_shap": global_values
        })

        importance_df = importance_df.sort_values(
            "mean_absolute_shap",
            ascending=False
        ).reset_index(drop=True)

        importance_path = (
            output_dir / "shap_feature_importance.csv"
        )

        importance_df.to_csv(
            importance_path,
            index=False
        )

        # ------------------------------------------------
        # STEP 9: FEATURE IMPORTANCE PLOT
        # ------------------------------------------------

        top_features = importance_df.head(20).sort_values(
            "mean_absolute_shap",
            ascending=True
        )

        plt.figure(figsize=(10, 7))

        plt.barh(
            top_features["feature"],
            top_features["mean_absolute_shap"]
        )

        plt.xlabel("Mean Absolute SHAP Value")
        plt.ylabel("Features")

        plt.title(
            "Global Feature Importance - SHAP"
        )

        plt.tight_layout()

        importance_plot_path = (
            output_dir / "shap_feature_importance.png"
        )

        plt.savefig(
            importance_plot_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close()

        # ------------------------------------------------
        # STEP 10: SHAP SUMMARY PLOT
        # ------------------------------------------------

        plt.figure(figsize=(11, 8))

        shap.summary_plot(
            values_for_plot,
            transformed_explain,
            feature_names=feature_names,
            max_display=20,
            show=False
        )

        plt.title(
            "SHAP Summary Plot"
        )

        plt.tight_layout()

        summary_plot_path = (
            output_dir / "shap_summary_plot.png"
        )

        plt.savefig(
            summary_plot_path,
            dpi=200,
            bbox_inches="tight"
        )

        plt.close()

        # ------------------------------------------------
        # STEP 11: SAVE EXPLANATION SUMMARY
        # ------------------------------------------------

        result.update({
            "status": "COMPLETED",
            "shap_version": shap.__version__,
            "model": ml_report.get("best_model"),
            "task_type": ml_report.get("task_type"),
            "target_column": target,
            "original_feature_count": len(feature_columns),
            "transformed_feature_count": len(feature_names),
            "explanation_rows": int(len(X_explain)),
            "background_rows": int(len(X_background)),
            "global_feature_importance": (
                importance_df.head(20).to_dict(
                    orient="records"
                )
            ),
            "plots": {
                "feature_importance": str(
                    importance_plot_path
                ),
                "summary_plot": str(
                    summary_plot_path
                )
            },
            "importance_csv": str(importance_path)
        })

        result_path = (
            output_dir / "shap_explanation_report.json"
        )

        result["explanation_report"] = str(result_path)

        _save_json(
            result,
            result_path
        )

        print("\nSHAP explanation completed.")
        print("Explained records:", len(X_explain))
        print("Transformed features:", len(feature_names))
        print("Importance CSV:", importance_path)
        print("Summary plot:", summary_plot_path)

        return result

    except Exception as error:

        result["error"] = str(error)

        result_path = (
            output_dir / "shap_explanation_report.json"
        )

        result["explanation_report"] = str(result_path)

        _save_json(
            result,
            result_path
        )

        print("\nSHAP explanation could not be completed.")
        print("Reason:", error)

        return result
