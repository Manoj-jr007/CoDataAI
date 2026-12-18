
import json
import joblib
import pandas as pd

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_validate
)

from sklearn.compose import ColumnTransformer

from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler
)

from sklearn.pipeline import Pipeline

from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier
)

from sklearn.dummy import DummyClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)


def create_preprocessor(
    numeric_features,
    categorical_features
):

    # Numerical preprocessing
    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        )
    ])

    # Categorical preprocessing
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(
                handle_unknown="ignore"
            )
        )
    ])

    # Combine numerical and categorical pipelines
    preprocessor = ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            numeric_features
        ),
        (
            "categorical",
            categorical_pipeline,
            categorical_features
        )
    ])

    return preprocessor


def create_model_pipeline(
    classifier,
    numeric_features,
    categorical_features
):

    preprocessor = create_preprocessor(
        numeric_features,
        categorical_features
    )

    pipeline = Pipeline([
        (
            "preprocessing",
            preprocessor
        ),
        (
            "classifier",
            classifier
        )
    ])

    return pipeline


def train_churn_model(file_path):

    file_path = Path(file_path)

    # 1. Validate input file
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    # 2. Load engineered dataset
    df = pd.read_csv(file_path)

    print("\n========== MACHINE LEARNING AGENT ==========")

    print("\nDataset shape:", df.shape)

    # 3. Identify target column
    if "Churn" in df.columns:
        target_column = "Churn"

    elif "churn" in df.columns:
        target_column = "churn"

    else:
        raise ValueError(
            "Churn target column not found."
        )

    # 4. Convert target to binary values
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
            "Invalid or missing values found in Churn."
        )

    # 5. Identify identifier columns
    identifier_columns = [
        column
        for column in df.columns
        if column.lower() in [
            "customerid",
            "customer_id",
            "id"
        ]
    ]

    # 6. Separate features and target
    X = df.drop(
        columns=[
            target_column,
            *identifier_columns
        ]
    ).copy()

    # 7. Clean numerical data
    if "TotalCharges" in X.columns:
        X["TotalCharges"] = pd.to_numeric(
            X["TotalCharges"],
            errors="coerce"
        )

    # 8. Clean categorical text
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

    # 9. Identify feature types
    numeric_features = X.select_dtypes(
        include="number"
    ).columns.tolist()

    categorical_features = X.select_dtypes(
        include=["object", "category", "bool", "string"]
    ).columns.tolist()

    print("\nIdentifier columns excluded:")
    print(identifier_columns)

    print("\nNumerical features:", len(numeric_features))

    print("Categorical features:", len(categorical_features))

    print("Total input features:", X.shape[1])

    # 10. Validate dataset
    if len(df) < 100:
        raise ValueError(
            "Dataset is too small for model evaluation."
        )

    if y.nunique() != 2:
        raise ValueError(
            "Churn must contain both Yes and No classes."
        )

    if y.value_counts().min() < 5:
        raise ValueError(
            "Not enough records in each class for 5-fold CV."
        )

    # 11. Create training and independent test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.25,
        random_state=42,
        stratify=y
    )

    print("\nTraining records:", len(X_train))

    print("Testing records:", len(X_test))

    print("\nTraining target distribution:")
    print(y_train.value_counts())

    # 12. Define machine learning algorithms
    models = {

        "Dummy Baseline": DummyClassifier(
            strategy="most_frequent"
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=150,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        )
    }

    # 13. Configure 5-fold stratified cross-validation
    cross_validation = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
        "average_precision": "average_precision"
    }

    cv_comparison = []

    cv_results_report = {}

    print("\n========== CROSS-VALIDATION ==========")

    # 14. Evaluate models using training data only
    for model_name, classifier in models.items():

        print("\n------------------------------------")
        print("Evaluating:", model_name)
        print("------------------------------------")

        pipeline = create_model_pipeline(
            classifier,
            numeric_features,
            categorical_features
        )

        scores = cross_validate(
            estimator=pipeline,
            X=X_train,
            y=y_train,
            cv=cross_validation,
            scoring=scoring,
            n_jobs=1,
            return_train_score=False,
            error_score="raise"
        )

        model_result = {
            "model": model_name
        }

        detailed_scores = {}

        for metric in scoring:

            values = scores[
                "test_" + metric
            ]

            mean_value = float(values.mean())

            standard_deviation = float(
                values.std()
            )

            model_result[
                "cv_" + metric + "_mean"
            ] = mean_value

            model_result[
                "cv_" + metric + "_std"
            ] = standard_deviation

            detailed_scores[metric] = {
                "mean": mean_value,
                "standard_deviation": standard_deviation
            }

            print(
                f"{metric}: "
                f"{mean_value:.4f} "
                f"+/- {standard_deviation:.4f}"
            )

        cv_comparison.append(
            model_result
        )

        cv_results_report[
            model_name
        ] = detailed_scores

    # 15. Compare models using cross-validation F1-score
    comparison_df = pd.DataFrame(
        cv_comparison
    )

    comparison_df = comparison_df.sort_values(
        by=[
            "cv_f1_mean",
            "cv_roc_auc_mean"
        ],
        ascending=False
    ).reset_index(drop=True)

    print("\n========== CROSS-VALIDATION COMPARISON ==========")

    display_columns = [
        "model",
        "cv_accuracy_mean",
        "cv_precision_mean",
        "cv_recall_mean",
        "cv_f1_mean",
        "cv_roc_auc_mean",
        "cv_average_precision_mean"
    ]

    print(
        comparison_df[display_columns].to_string(
            index=False
        )
    )

    # 16. Select best model using CV, not test results
    best_model_name = comparison_df.iloc[0]["model"]

    print("\nSelected model:", best_model_name)

    print(
        "Selection criterion: Mean CV F1-score"
    )

    # 17. Train selected model on complete training data
    best_classifier = models[
        best_model_name
    ]

    best_model = create_model_pipeline(
        best_classifier,
        numeric_features,
        categorical_features
    )

    print("\n========== FINAL MODEL TRAINING ==========")

    best_model.fit(
        X_train,
        y_train
    )

    # 18. Evaluate the selected model on independent test data
    predictions = best_model.predict(
        X_test
    )

    probabilities = best_model.predict_proba(
        X_test
    )[:, 1]

    # 19. Calculate confusion matrix
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    tn, fp, fn, tp = matrix.ravel()

    specificity = (
        tn / (tn + fp)
        if (tn + fp) > 0
        else 0.0
    )

    # 20. Calculate final test metrics
    test_metrics = {

        "accuracy": float(
            accuracy_score(
                y_test,
                predictions
            )
        ),

        "precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_test,
                predictions,
                zero_division=0
            )
        ),

        "roc_auc": float(
            roc_auc_score(
                y_test,
                probabilities
            )
        ),

        "average_precision": float(
            average_precision_score(
                y_test,
                probabilities
            )
        ),

        "specificity": float(
            specificity
        ),

        "confusion_matrix": matrix.tolist()
    }

    # 21. Generate classification report
    final_classification_report = classification_report(
        y_test,
        predictions,
        labels=[0, 1],
        target_names=[
            "No Churn",
            "Churn"
        ],
        zero_division=0
    )

    print("\n========== FINAL TEST EVALUATION ==========")

    print("\nSelected model:", best_model_name)

    for metric, value in test_metrics.items():

        print(f"{metric}: {value}")

    print("\nClassification Report:")

    print(final_classification_report)

    # 22. Save model and reports
    reports_directory = Path("reports")

    reports_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    # Save trained model separately
    model_path = (
        reports_directory
        / "churn_model_cv.joblib"
    )

    joblib.dump(
        best_model,
        model_path
    )

    # Save cross-validation comparison
    comparison_path = (
        reports_directory
        / "cv_model_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    # 23. Prepare final evaluation report
    report = {

        "evaluation_method": (
            "5-fold stratified cross-validation "
            "on training data with independent test evaluation"
        ),

        "selection_metric": "mean_cv_f1_score",

        "best_model": best_model_name,

        "training_records": int(
            len(X_train)
        ),

        "testing_records": int(
            len(X_test)
        ),

        "total_input_features": int(
            X.shape[1]
        ),

        "cross_validation_results": cv_results_report,

        "final_test_metrics": test_metrics,

        "classification_report": final_classification_report,

        "saved_model": str(model_path),

        "comparison_report": str(comparison_path)
    }

    # 24. Save JSON evaluation report
    report_path = (
        reports_directory
        / "cv_model_evaluation.json"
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

    # 25. Display completion
    print("\n========== MACHINE LEARNING COMPLETED ==========")

    print("\nBest model:", best_model_name)

    print("\nSaved model:", model_path)

    print("Cross-validation report:", comparison_path)

    print("Final evaluation report:", report_path)

    return best_model, report
