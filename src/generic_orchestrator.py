
import json
import re
import uuid

from datetime import datetime
from pathlib import Path

from src.agents.generic_data_understanding import (
    understand_tabular_dataset
)

from src.agents.generic_data_cleaning import (
    clean_tabular_dataset
)

from src.agents.generic_statistical_analysis import (
    analyze_tabular_dataset
)

from src.agents.generic_feature_engineering import (
    engineer_tabular_features
)

from src.agents.generic_machine_learning import (
    train_generic_model
)

from src.agents.generic_explainability import (
    explain_generic_model
)

from src.agents.generic_visualization import (
    visualize_tabular_dataset
)

from src.agents.generic_report_generation import (
    generate_generic_report
)


# --------------------------------------------------
# 1. EXECUTE AN INDIVIDUAL AGENT
# --------------------------------------------------

def execute_agent(agent_name, function, *args, **kwargs):

    print("\n" + "=" * 65)
    print("RUNNING AGENT:", agent_name)
    print("=" * 65)

    try:

        result = function(*args, **kwargs)

        print("\nSUCCESS:", agent_name)

        return result

    except Exception as error:

        print("\nFAILED:", agent_name)

        raise RuntimeError(
            f"Pipeline stopped at {agent_name}: {error}"
        ) from error


# --------------------------------------------------
# 2. GENERIC PIPELINE ORCHESTRATOR
# --------------------------------------------------

def run_generic_pipeline(

    input_path,

    target_column=None,

    task_type="auto",

    positive_label=None,

    test_size=0.25,

    dayfirst=False,

    output_root="reports/generic_runs"

):

    input_path = Path(input_path)

    output_root = Path(output_root)

    print("\n")
    print("*" * 65)
    print("           CoDataAI GENERIC MULTI-AGENT SYSTEM")
    print("*" * 65)

    # --------------------------------------------------
    # STEP 1: VALIDATE INPUT
    # --------------------------------------------------

    if not input_path.exists():

        raise FileNotFoundError(
            f"Input dataset not found: {input_path}"
        )

    if input_path.suffix.lower() not in [
        ".csv",
        ".xlsx",
        ".xls"
    ]:

        raise ValueError(
            "Only CSV, XLSX and XLS files are supported."
        )

    # --------------------------------------------------
    # STEP 2: CREATE SEPARATE RUN DIRECTORY
    # --------------------------------------------------

    safe_name = re.sub(
        r"[^A-Za-z0-9_-]+",
        "_",
        input_path.stem
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    run_id = (
        f"{safe_name}_{timestamp}_{uuid.uuid4().hex[:6]}"
    )

    run_dir = output_root / run_id

    processed_dir = run_dir / "processed"

    reports_dir = run_dir / "reports"

    visualization_dir = reports_dir / "visualizations"

    model_dir = reports_dir / "machine_learning"

    explainability_dir = reports_dir / "explainability"

    processed_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    reports_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    model_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    explainability_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    # --------------------------------------------------
    # STEP 3: DEFINE OUTPUT PATHS
    # --------------------------------------------------

    cleaned_path = (
        processed_dir / "cleaned_dataset.csv"
    )

    engineered_path = (
        processed_dir / "engineered_dataset.csv"
    )

    cleaning_report_path = (
        processed_dir / "cleaned_dataset_cleaning_report.json"
    )

    statistical_report_path = (
        reports_dir / "statistical_report.json"
    )

    feature_report_path = (
        processed_dir / "engineered_dataset_feature_report.json"
    )

    model_path = (
        model_dir / "generic_trained_model.joblib"
    )

    comparison_path = (
        model_dir / "generic_model_comparison.csv"
    )

    evaluation_path = (
        model_dir / "generic_model_evaluation.json"
    )

    visualization_report_path = (
        visualization_dir / "visualization_report.json"
    )

    explainability_report_path = (
        explainability_dir / "shap_explanation_report.json"
    )

    final_report_path = (
        reports_dir / "analytics_report.md"
    )

    summary_path = (
        run_dir / "pipeline_summary.json"
    )

    # --------------------------------------------------
    # STEP 4: DATA UNDERSTANDING
    # --------------------------------------------------

    original_df, understanding_report = execute_agent(
        "Generic Data Understanding Agent",
        understand_tabular_dataset,
        input_path
    )

    print("\nDataset overview:")

    print(
        "Records:",
        understanding_report["total_rows"]
    )

    print(
        "Columns:",
        understanding_report["total_columns"]
    )

    print(
        "Missing values:",
        understanding_report["total_missing_values"]
    )

    # --------------------------------------------------
    # STEP 5: DATA CLEANING
    # --------------------------------------------------

    cleaned_df, cleaning_report = execute_agent(
        "Generic Data Cleaning Agent",
        clean_tabular_dataset,
        input_path,
        cleaned_path,
        target_column=target_column
    )

    # --------------------------------------------------
    # STEP 6: STATISTICAL ANALYSIS
    # --------------------------------------------------

    statistical_report = execute_agent(
        "Generic Statistical Analysis Agent",
        analyze_tabular_dataset,
        cleaned_path,
        target_column=target_column,
        output_path=statistical_report_path
    )

    # --------------------------------------------------
    # STEP 7: FEATURE ENGINEERING
    # --------------------------------------------------

    engineered_df, feature_report = execute_agent(
        "Generic Feature Engineering Agent",
        engineer_tabular_features,
        cleaned_path,
        engineered_path,
        target_column=target_column,
        dayfirst=dayfirst
    )

    # --------------------------------------------------
    # STEP 8: OPTIONAL MACHINE LEARNING
    # --------------------------------------------------

    ml_report = None

    model = None

    selected_model = None

    if target_column is not None:

        model, ml_report = execute_agent(
            "Generic Machine Learning Agent",
            train_generic_model,
            engineered_path,
            target_column=target_column,
            task_type=task_type,
            positive_label=positive_label,
            test_size=test_size,
            output_dir=model_dir
        )

        selected_model = ml_report["best_model"]

    else:

        print("\nMachine Learning skipped.")

        print(
            "No prediction target was selected. "
            "Descriptive analytics will still continue."
        )

    # --------------------------------------------------
    # STEP 9: EXPLAINABLE AI (SHAP)
    # --------------------------------------------------

    explainability_report = None

    if ml_report is not None:

        explainability_report = execute_agent(
            "Generic Explainable AI Agent",
            explain_generic_model,
            model,
            engineered_path,
            ml_report,
            output_dir=explainability_dir
        )

        if explainability_report.get("status") == "COMPLETED":

            print("\nExplainable AI completed successfully.")

        else:

            print("\nExplainable AI could not be completed.")

            print(
                "Reason:",
                explainability_report.get("error")
            )

    else:

        print("\nExplainable AI skipped.")

        print(
            "A prediction target was not selected."
        )

    # --------------------------------------------------
    # STEP 10: VISUALIZATION
    # --------------------------------------------------

    chart_paths, visualization_report = execute_agent(
        "Generic Visualization Agent",
        visualize_tabular_dataset,
        engineered_path,
        target_column=target_column,
        model_comparison_path=(
            comparison_path
            if ml_report is not None
            else None
        ),
        evaluation_path=(
            evaluation_path
            if ml_report is not None
            else None
        ),
        output_dir=visualization_dir
    )

    # --------------------------------------------------
    # STEP 11: REPORT GENERATION
    # --------------------------------------------------

    final_report = execute_agent(
        "Generic Report Generation Agent",
        generate_generic_report,
        engineered_path,
        target_column=target_column,
        cleaning_report_path=cleaning_report_path,
        statistical_report_path=statistical_report_path,
        feature_report_path=feature_report_path,
        model_evaluation_path=(
            evaluation_path
            if ml_report is not None
            else None
        ),
        visualization_report_path=visualization_report_path,
        output_path=final_report_path
    )

    # --------------------------------------------------
    # STEP 12: GENERATE PIPELINE SUMMARY
    # --------------------------------------------------

    ml_summary = None

    if ml_report is not None:

        ml_summary = {

            "task_type": ml_report["task_type"],

            "target_column": ml_report["target_column"],

            "selected_model": ml_report["best_model"],

            "final_test_metrics": ml_report[
                "final_test_metrics"
            ],

            "model_path": str(model_path),

            "comparison_path": str(comparison_path),

            "evaluation_path": str(evaluation_path)
        }

    # Build completed agent list

    agents_completed = [

        "Data Understanding",

        "Data Cleaning",

        "Statistical Analysis",

        "Feature Engineering"

    ]

    if ml_report is not None:

        agents_completed.append(
            "Machine Learning"
        )

    if (
        explainability_report is not None
        and explainability_report.get("status") == "COMPLETED"
    ):

        agents_completed.append(
            "Explainable AI"
        )

    agents_completed.extend([

        "Visualization",

        "Report Generation"

    ])

    pipeline_summary = {

        "project": "CoDataAI",

        "pipeline_status": "COMPLETED",

        "run_id": run_id,

        "input_dataset": str(input_path),

        "target_column": target_column,

        "dataset": {

            "original_records": int(
                understanding_report["total_rows"]
            ),

            "cleaned_records": int(
                cleaned_df.shape[0]
            ),

            "engineered_records": int(
                engineered_df.shape[0]
            ),

            "original_columns": int(
                original_df.shape[1]
            ),

            "engineered_columns": int(
                engineered_df.shape[1]
            ),

            "missing_values_after_cleaning": int(
                cleaning_report["total_missing_values_after"]
            )
        },

        "agents_completed": agents_completed,

        "machine_learning": ml_summary,

        "explainability": explainability_report,

        "visualization": {

            "charts_generated": int(
                len(chart_paths)
            ),

            "visualization_directory": str(
                visualization_dir
            )
        },

        "reports": {

            "cleaning_report": str(
                cleaning_report_path
            ),

            "statistical_report": str(
                statistical_report_path
            ),

            "feature_report": str(
                feature_report_path
            ),

            "visualization_report": str(
                visualization_report_path
            ),

            "explainability_report": (
                str(explainability_report_path)
                if explainability_report is not None
                else None
            ),

            "analytics_report": str(
                final_report_path
            )
        },

        "pipeline_summary_path": str(
            summary_path
        )
    }

    # --------------------------------------------------
    # STEP 13: SAVE PIPELINE SUMMARY
    # --------------------------------------------------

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

    # --------------------------------------------------
    # STEP 14: FINAL RESULTS
    # --------------------------------------------------

    print("\n")
    print("*" * 65)
    print("          CoDataAI GENERIC PIPELINE COMPLETED")
    print("*" * 65)

    print("\nRun ID:", run_id)

    print("Dataset:", input_path.name)

    print(
        "Original records:",
        original_df.shape[0]
    )

    print(
        "Engineered dataset:",
        engineered_df.shape
    )

    if ml_report is not None:

        print(
            "\nDetected ML task:",
            ml_report["task_type"]
        )

        print(
            "Selected model:",
            selected_model
        )

        print(
            "Final test metrics:",
            ml_report["final_test_metrics"]
        )

    else:

        print("\nML task: Descriptive analytics only")

    if explainability_report is not None:

        print(
            "\nExplainability status:",
            explainability_report.get("status")
        )

    print(
        "\nCharts generated:",
        len(chart_paths)
    )

    print(
        "\nFinal report:",
        final_report_path
    )

    print(
        "Pipeline summary:",
        summary_path
    )

    print("\n" + "*" * 65)
    print("        ALL REQUIRED AGENTS COMPLETED")
    print("*" * 65)

    return pipeline_summary


if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(
        description="CoDataAI Generic Analytics Pipeline"
    )

    parser.add_argument(
        "--file",
        required=True,
        help="Path to CSV or Excel dataset"
    )

    parser.add_argument(
        "--target",
        default=None,
        help="Optional prediction target column"
    )

    parser.add_argument(
        "--task",
        choices=[
            "auto",
            "classification",
            "regression"
        ],
        default="auto"
    )

    parser.add_argument(
        "--positive-label",
        default=None
    )

    parser.add_argument(
        "--dayfirst",
        action="store_true"
    )

    args = parser.parse_args()

    try:

        run_generic_pipeline(
            input_path=args.file,
            target_column=args.target,
            task_type=args.task,
            positive_label=args.positive_label,
            dayfirst=args.dayfirst
        )

    except Exception as error:

        print("\nCoDataAI PIPELINE FAILED:")
        print(error)

        raise
