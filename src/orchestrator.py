
import json
from pathlib import Path

from src.agents.data_understanding import understand_dataset
from src.agents.data_cleaning import clean_dataset
from src.agents.statistical_analysis import analyze_dataset
from src.agents.feature_engineering import (
    engineer_features,
    save_engineered_dataset
)
from src.agents.machine_learning import train_churn_model
from src.agents.model_explainability import explain_model
from src.agents.visualization import visualize_results
from src.agents.report_generation import generate_report


def run_step(step_name, function, *args, **kwargs):

    print("\n" + "=" * 65)
    print(f"RUNNING AGENT: {step_name}")
    print("=" * 65)

    try:

        result = function(*args, **kwargs)

        print(f"\nSUCCESS: {step_name} completed.")

        return result

    except Exception as error:

        print(f"\nFAILED: {step_name}")

        raise RuntimeError(
            f"CoDataAI pipeline stopped at {step_name}: {error}"
        ) from error


def run_codatai_pipeline(
    raw_dataset_path="data/raw/Telco-Customer-Churn.csv"
):

    print("\n")
    print("*" * 65)
    print("             CoDataAI MULTI-AGENT SYSTEM")
    print("  Collaborative AI Framework for Automated Analytics")
    print("*" * 65)

    # -------------------------------------------------
    # 1. DEFINE PROJECT PATHS
    # -------------------------------------------------

    raw_path = Path(raw_dataset_path)

    cleaned_path = Path(
        "data/processed/telco_cleaned.csv"
    )

    engineered_path = Path(
        "data/processed/telco_engineered.csv"
    )

    reports_dir = Path("reports")

    visualizations_dir = (
        reports_dir / "visualizations"
    )

    report_path = (
        reports_dir / "codatai_analytics_report.md"
    )

    if not raw_path.exists():

        raise FileNotFoundError(
            f"Raw dataset not found: {raw_path}"
        )

    reports_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # -------------------------------------------------
    # 2. DATA UNDERSTANDING AGENT
    # -------------------------------------------------

    understanding_report = run_step(
        "Data Understanding Agent",
        understand_dataset,
        raw_path
    )

    print("\nDataset overview:")

    print(
        "Total records:",
        understanding_report["total_rows"]
    )

    print(
        "Total columns:",
        understanding_report["total_columns"]
    )

    print(
        "Duplicate rows:",
        understanding_report["duplicate_rows"]
    )

    # -------------------------------------------------
    # 3. DATA CLEANING AGENT
    # -------------------------------------------------

    cleaning_report = run_step(
        "Data Cleaning Agent",
        clean_dataset,
        raw_path,
        cleaned_path
    )

    # -------------------------------------------------
    # 4. STATISTICAL ANALYSIS AGENT
    # -------------------------------------------------

    statistical_report = run_step(
        "Statistical Analysis Agent",
        analyze_dataset,
        cleaned_path
    )

    # -------------------------------------------------
    # 5. FEATURE ENGINEERING AGENT
    # -------------------------------------------------

    engineered_df = run_step(
        "Feature Engineering Agent",
        engineer_features,
        cleaned_path
    )

    run_step(
        "Save Engineered Dataset",
        save_engineered_dataset,
        engineered_df,
        engineered_path
    )

    # -------------------------------------------------
    # 6. MACHINE LEARNING AGENT
    # -------------------------------------------------

    model, ml_report = run_step(
        "Machine Learning Agent",
        train_churn_model,
        engineered_path
    )

    model_path = ml_report["saved_model"]

    # -------------------------------------------------
    # 7. MODEL EXPLAINABILITY AGENT
    # -------------------------------------------------

    importance_df, explainability_report = run_step(
        "Model Explainability Agent",
        explain_model,
        engineered_path,
        model_path,
        reports_dir
    )

    # -------------------------------------------------
    # 8. VISUALIZATION AGENT
    # -------------------------------------------------

    chart_paths = run_step(
        "Visualization Agent",
        visualize_results,
        engineered_path,
        reports_dir / "feature_importance.csv",
        reports_dir / "cv_model_evaluation.json",
        visualizations_dir
    )

    # -------------------------------------------------
    # 9. REPORT GENERATION AGENT
    # -------------------------------------------------

    final_report = run_step(
        "Report Generation Agent",
        generate_report,
        raw_path,
        cleaned_path,
        engineered_path,
        reports_dir / "cv_model_evaluation.json",
        reports_dir / "feature_importance.csv",
        report_path
    )

    # -------------------------------------------------
    # 10. GENERATE PIPELINE SUMMARY
    # -------------------------------------------------

    final_metrics = ml_report[
        "final_test_metrics"
    ]

    pipeline_summary = {

        "project": "CoDataAI",

        "pipeline_status": "COMPLETED",

        "agents_completed": [
            "Data Understanding",
            "Data Cleaning",
            "Statistical Analysis",
            "Feature Engineering",
            "Machine Learning",
            "Model Explainability",
            "Visualization",
            "Report Generation"
        ],

        "dataset": {

            "original_records": understanding_report[
                "total_rows"
            ],

            "cleaned_records": cleaning_report[
                "rows_after"
            ],

            "engineered_records": int(
                engineered_df.shape[0]
            ),

            "engineered_columns": int(
                engineered_df.shape[1]
            ),

            "missing_values_after_cleaning": sum(
                cleaning_report[
                    "missing_values_after"
                ].values()
            )
        },

        "machine_learning": {

            "selected_model": ml_report[
                "best_model"
            ],

            "test_accuracy": final_metrics[
                "accuracy"
            ],

            "test_precision": final_metrics[
                "precision"
            ],

            "test_recall": final_metrics[
                "recall"
            ],

            "test_f1_score": final_metrics[
                "f1_score"
            ],

            "test_roc_auc": final_metrics[
                "roc_auc"
            ]
        },

        "explainability": {

            "features_analyzed": int(
                importance_df.shape[0]
            ),

            "top_feature": str(
                importance_df.iloc[0]["feature"]
            )
        },

        "visualization": {

            "charts_generated": len(chart_paths)

        },

        "report": final_report["report_path"]
    }

    # Save pipeline summary
    summary_path = (
        reports_dir / "pipeline_summary.json"
    )

    with open(
        summary_path,
        "w",
        encoding="utf-8"
    ) as summary_file:

        json.dump(
            pipeline_summary,
            summary_file,
            indent=4
        )

    # -------------------------------------------------
    # 11. DISPLAY FINAL RESULTS
    # -------------------------------------------------

    print("\n")
    print("*" * 65)
    print("           CoDataAI PIPELINE COMPLETED")
    print("*" * 65)

    print("\nAgents completed:", len(
        pipeline_summary["agents_completed"]
    ))

    print(
        "\nCustomer records:",
        pipeline_summary["dataset"]["original_records"]
    )

    print(
        "Engineered dataset:",
        engineered_df.shape
    )

    print(
        "\nSelected ML model:",
        ml_report["best_model"]
    )

    print(
        "Test F1-score:",
        round(final_metrics["f1_score"], 4)
    )

    print(
        "Test ROC-AUC:",
        round(final_metrics["roc_auc"], 4)
    )

    print(
        "\nCharts generated:",
        len(chart_paths)
    )

    print(
        "\nFinal analytics report:",
        final_report["report_path"]
    )

    print(
        "Pipeline summary:",
        summary_path
    )

    print("\n" + "*" * 65)
    print("          ALL AGENTS EXECUTED SUCCESSFULLY")
    print("*" * 65)

    return pipeline_summary


if __name__ == "__main__":

    try:

        result = run_codatai_pipeline()

    except Exception as error:

        print("\nCoDataAI EXECUTION ERROR:")
        print(error)

        raise
