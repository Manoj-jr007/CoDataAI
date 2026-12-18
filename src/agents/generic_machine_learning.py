
import json
import re
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    KFold,
    cross_validate,
    cross_val_predict,
    RandomizedSearchCV
)

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
    LabelEncoder
)
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LogisticRegression, Ridge

from sklearn.ensemble import (
    RandomForestClassifier,
    ExtraTreesClassifier,
    GradientBoostingClassifier,
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor
)

from sklearn.dummy import DummyClassifier, DummyRegressor

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. GENERAL UTILITIES
# ============================================================

def _json_safe(value):
    """Convert NumPy, Pandas and Path values into JSON-safe objects."""

    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, np.floating):
        return float(value) if np.isfinite(value) else None

    if isinstance(value, np.bool_):
        return bool(value)

    if isinstance(value, Path):
        return str(value)

    if value is None:
        return None

    if pd.isna(value):
        return None

    return value


def detect_ml_task(target):
    """Automatically detect classification or regression."""

    if not pd.api.types.is_numeric_dtype(target):
        return "classification"

    unique_count = target.nunique()

    threshold = max(
        20,
        int(len(target) * 0.05)
    )

    return (
        "classification"
        if unique_count <= threshold
        else "regression"
    )


def _clean_column_names(df):

    df = df.copy()

    df.columns = [
        str(column).strip()
        for column in df.columns
    ]

    if len(df.columns) != len(set(df.columns)):
        raise ValueError(
            "Duplicate column names found. "
            "Please rename duplicate columns."
        )

    return df


def _detect_identifier_columns(df):

    identifier_columns = []

    for column in df.columns:

        name = (
            str(column)
            .lower()
            .replace(" ", "")
            .replace("-", "_")
        )

        if (
            name in [
                "id",
                "customerid",
                "customer_id",
                "userid",
                "user_id"
            ]
            or name.endswith("_id")
            or name.endswith("id")
        ):
            identifier_columns.append(column)

    return identifier_columns


def _detect_datetime_columns(df):

    detected = []

    date_patterns = [
        r"^\d{4}-\d{1,2}-\d{1,2}$",
        r"^\d{1,2}/\d{1,2}/\d{2,4}$",
        r"^\d{1,2}-\d{1,2}-\d{2,4}$",
        r"^\d{4}/\d{1,2}/\d{1,2}$",
        r"^\d{4}-\d{1,2}-\d{1,2}[ T].+"
    ]

    for column in df.columns:

        series = df[column]
        name = str(column).lower()

        if any(
            word in name
            for word in ["date", "datetime", "timestamp"]
        ):
            detected.append(column)
            continue

        if not (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):
            continue

        sample = (
            series.dropna()
            .astype(str)
            .str.strip()
            .head(200)
        )

        if len(sample) < 10:
            continue

        matching_values = pd.Series(
            False,
            index=sample.index
        )

        for pattern in date_patterns:

            matching_values |= sample.str.match(
                pattern,
                na=False
            )

        if matching_values.mean() >= 0.70:
            detected.append(column)

    return detected


def _detect_long_text_columns(df):

    detected = []

    for column in df.columns:

        series = df[column]

        if not (
            pd.api.types.is_object_dtype(series)
            or pd.api.types.is_string_dtype(series)
        ):
            continue

        non_null = series.dropna().astype(str)

        if len(non_null) < 10:
            continue

        median_length = non_null.str.len().median()

        unique_ratio = (
            non_null.nunique() / len(non_null)
        )

        if (
            median_length >= 80
            and unique_ratio >= 0.20
        ):
            detected.append(column)

    return detected


def _prepare_features(X):

    X = X.copy()

    numeric_like_columns = []

    for column in X.columns:

        if (
            pd.api.types.is_object_dtype(X[column])
            or pd.api.types.is_string_dtype(X[column])
        ):

            converted = pd.to_numeric(
                X[column],
                errors="coerce"
            )

            original_non_null = X[column].notna().sum()

            if original_non_null > 0:

                conversion_ratio = (
                    converted.notna().sum()
                    / original_non_null
                )

                if conversion_ratio >= 0.95:

                    X[column] = converted

                    numeric_like_columns.append(column)

    X = X.replace(
        [np.inf, -np.inf],
        np.nan
    )

    empty_columns = [
        column
        for column in X.columns
        if X[column].isna().all()
    ]

    X = X.drop(
        columns=empty_columns,
        errors="ignore"
    )

    for column in X.columns:

        if (
            pd.api.types.is_object_dtype(X[column])
            or pd.api.types.is_string_dtype(X[column])
            or isinstance(X[column].dtype, pd.CategoricalDtype)
            or pd.api.types.is_bool_dtype(X[column])
        ):

            X[column] = X[column].map(
                lambda value: (
                    str(value).strip()
                    if pd.notna(value)
                    else np.nan
                )
            )

    return X, empty_columns, numeric_like_columns


# ============================================================
# 2. PREPROCESSING
# ============================================================

def create_generic_preprocessor(
    numeric_features,
    categorical_features
):

    transformers = []

    if numeric_features:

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

        transformers.append((
            "numeric",
            numeric_pipeline,
            numeric_features
        ))

    if categorical_features:

        categorical_pipeline = Pipeline([
            (
                "imputer",
                SimpleImputer(strategy="most_frequent")
            ),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore")
            )
        ])

        transformers.append((
            "categorical",
            categorical_pipeline,
            categorical_features
        ))

    if not transformers:
        raise ValueError(
            "No usable numerical or categorical features found."
        )

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop"
    )


def create_generic_model_pipeline(
    estimator,
    numeric_features,
    categorical_features
):

    preprocessor = create_generic_preprocessor(
        numeric_features,
        categorical_features
    )

    return Pipeline([
        ("preprocessing", preprocessor),
        ("model", estimator)
    ])


# ============================================================
# 3. MODEL DEFINITIONS
# ============================================================

def _classification_models(random_state):

    return {

        "Dummy Classifier": DummyClassifier(
            strategy="most_frequent"
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=random_state
        ),

        "Random Forest": RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=150,
            min_samples_leaf=2,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=1
        ),

        "Gradient Boosting": GradientBoostingClassifier(
            random_state=random_state
        )
    }


def _regression_models(random_state):

    return {

        "Dummy Regressor": DummyRegressor(
            strategy="mean"
        ),

        "Ridge Regression": Ridge(
            alpha=1.0
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=150,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=1
        ),

        "Extra Trees": ExtraTreesRegressor(
            n_estimators=150,
            min_samples_leaf=2,
            random_state=random_state,
            n_jobs=1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            random_state=random_state
        )
    }


# ============================================================
# 4. HYPERPARAMETER SEARCH
# ============================================================

def _get_parameter_distributions(
    model_name,
    task_type
):

    if model_name == "Logistic Regression":

        return {
            "model__C": [0.01, 0.1, 1.0, 5.0, 10.0],
            "model__solver": ["lbfgs"]
        }

    if model_name == "Ridge Regression":

        return {
            "model__alpha": [
                0.01, 0.1, 1.0, 10.0, 100.0
            ]
        }

    if model_name in ["Random Forest", "Extra Trees"]:

        return {
            "model__n_estimators": [100, 150, 200],
            "model__max_depth": [None, 10, 20],
            "model__min_samples_leaf": [1, 2, 4],
            "model__max_features": ["sqrt", 0.8]
        }

    if model_name == "Gradient Boosting":

        return {
            "model__n_estimators": [100, 150, 200],
            "model__learning_rate": [0.03, 0.05, 0.1],
            "model__max_depth": [2, 3, 4],
            "model__min_samples_leaf": [2, 4]
        }

    return None


# ============================================================
# 5. CLASSIFICATION THRESHOLD OPTIMIZATION
# ============================================================

def _find_best_classification_threshold(
    model,
    X_train,
    y_train,
    cv
):
    """
    Find a binary classification threshold using
    out-of-fold predictions from training data.

    The independent test dataset is never used here.
    """

    probabilities = cross_val_predict(
        model,
        X_train,
        y_train,
        cv=cv,
        method="predict_proba",
        n_jobs=1
    )

    positive_probabilities = probabilities[:, 1]

    best_threshold = 0.50
    best_f1 = -1.0

    threshold_results = []

    for threshold in np.arange(0.05, 0.96, 0.01):

        predictions = (
            positive_probabilities >= threshold
        ).astype(int)

        precision = precision_score(
            y_train,
            predictions,
            zero_division=0
        )

        recall = recall_score(
            y_train,
            predictions,
            zero_division=0
        )

        f1 = f1_score(
            y_train,
            predictions,
            zero_division=0
        )

        threshold_results.append({

            "threshold": float(threshold),

            "precision": float(precision),

            "recall": float(recall),

            "f1_score": float(f1)
        })

        if f1 > best_f1:

            best_f1 = f1
            best_threshold = float(threshold)

    print("\nBest threshold:", best_threshold)
    print("Training OOF F1:", best_f1)

    return best_threshold, threshold_results


# ============================================================
# 6. CLASSIFICATION EVALUATION
# ============================================================

def _evaluate_classification(
    model,
    X_test,
    y_test,
    class_names,
    threshold=0.50
):

    probabilities = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X_test)

    if (
        len(class_names) == 2
        and probabilities is not None
    ):

        predictions = (
            probabilities[:, 1] >= threshold
        ).astype(int)

    else:

        predictions = model.predict(X_test)

    labels = list(range(len(class_names)))

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=labels
    )

    average_method = (
        "binary"
        if len(class_names) == 2
        else "weighted"
    )

    metrics = {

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
                average=average_method,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y_test,
                predictions,
                average=average_method,
                zero_division=0
            )
        ),

        "f1_score": float(
            f1_score(
                y_test,
                predictions,
                average=average_method,
                zero_division=0
            )
        ),

        "confusion_matrix": matrix.tolist(),

        "classification_threshold": (
            float(threshold)
            if len(class_names) == 2
            else None
        )
    }

    if probabilities is not None:

        try:

            if len(class_names) == 2:

                positive_probability = probabilities[:, 1]

                metrics["roc_auc"] = float(
                    roc_auc_score(
                        y_test,
                        positive_probability
                    )
                )

                metrics["average_precision"] = float(
                    average_precision_score(
                        y_test,
                        positive_probability
                    )
                )

            else:

                metrics["roc_auc"] = float(
                    roc_auc_score(
                        y_test,
                        probabilities,
                        multi_class="ovr",
                        average="weighted"
                    )
                )

        except (ValueError, IndexError):
            metrics["roc_auc"] = None

    if len(class_names) == 2:

        tn, fp, fn, tp = matrix.ravel()

        metrics["specificity"] = float(
            tn / (tn + fp)
            if (tn + fp) > 0
            else 0.0
        )

    report = classification_report(
        y_test,
        predictions,
        labels=labels,
        target_names=class_names,
        zero_division=0
    )

    return metrics, report


# ============================================================
# 7. REGRESSION EVALUATION
# ============================================================

def _evaluate_regression(
    model,
    X_test,
    y_test
):

    predictions = model.predict(X_test)

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    return {

        "mae": float(
            mean_absolute_error(
                y_test,
                predictions
            )
        ),

        "rmse": float(rmse),

        "r2_score": float(
            r2_score(
                y_test,
                predictions
            )
        )
    }


# ============================================================
# 8. MAIN GENERIC MACHINE LEARNING AGENT
# ============================================================

def train_generic_model(
    input_path,
    target_column,
    task_type="auto",
    identifier_columns=None,
    positive_label=None,
    test_size=0.25,
    random_state=42,
    output_dir="reports/generic_machine_learning"
):

    input_path = Path(input_path)
    output_dir = Path(output_dir)

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\n========== CODATAAI MACHINE LEARNING AGENT ==========")

    # --------------------------------------------------------
    # STEP 1: LOAD DATASET
    # --------------------------------------------------------

    if not input_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {input_path}"
        )

    suffix = input_path.suffix.lower()

    if suffix == ".csv":

        try:
            df = pd.read_csv(input_path)

        except UnicodeDecodeError:
            df = pd.read_csv(
                input_path,
                encoding="cp1252"
            )

    elif suffix in [".xlsx", ".xls"]:

        df = pd.read_excel(input_path)

    else:

        raise ValueError(
            "Supported formats: CSV, XLSX and XLS."
        )

    df = _clean_column_names(df)

    print("\nDataset shape:", df.shape)

    if df.empty:
        raise ValueError("Dataset is empty.")

    # --------------------------------------------------------
    # STEP 2: VALIDATE TARGET
    # --------------------------------------------------------

    if target_column is None:
        raise ValueError(
            "A target column is required."
        )

    if target_column not in df.columns:
        raise ValueError(
            f"Target column '{target_column}' not found."
        )

    original_records = len(df)

    df = df.dropna(
        subset=[target_column]
    ).copy()

    removed_target_records = (
        original_records - len(df)
    )

    if len(df) < 50:
        raise ValueError(
            "At least 50 valid target records are required."
        )

    # --------------------------------------------------------
    # STEP 3: DETECT TASK
    # --------------------------------------------------------

    if task_type == "auto":

        task_type = detect_ml_task(
            df[target_column]
        )

    task_type = str(task_type).lower().strip()

    if task_type not in [
        "classification",
        "regression"
    ]:
        raise ValueError(
            "task_type must be auto, classification or regression."
        )

    print("\nML task:", task_type)

    # --------------------------------------------------------
    # STEP 4: PREPARE TARGET
    # --------------------------------------------------------

    label_mapping = None
    class_names = None

    if task_type == "classification":

        y_original = (
            df[target_column]
            .astype(str)
            .str.strip()
        )

        label_encoder = LabelEncoder()

        y = pd.Series(
            label_encoder.fit_transform(y_original),
            index=df.index
        )

        class_names = [
            str(value)
            for value in label_encoder.classes_
        ]

        if len(class_names) < 2:
            raise ValueError(
                "Classification requires at least two classes."
            )

        if len(class_names) > 50:
            raise ValueError(
                "More than 50 classes detected. "
                "Check the target column or task type."
            )

        label_mapping = {
            label: int(index)
            for index, label in enumerate(class_names)
        }

        if (
            len(class_names) == 2
            and positive_label is not None
        ):

            positive_label = str(positive_label).strip()

            if positive_label not in label_mapping:
                raise ValueError(
                    f"Positive label '{positive_label}' "
                    f"not found in {class_names}."
                )

            if label_mapping[positive_label] == 0:

                y = 1 - y

                class_names.reverse()

                label_mapping = {
                    label: int(index)
                    for index, label in enumerate(class_names)
                }

    else:

        y = pd.to_numeric(
            df[target_column],
            errors="coerce"
        )

        valid_target = y.notna()

        removed_again = int(
            (~valid_target).sum()
        )

        df = df.loc[valid_target].copy()
        y = y.loc[valid_target]

        removed_target_records += removed_again

        if len(df) < 50:
            raise ValueError(
                "Not enough numeric target records for regression."
            )

        if y.nunique() < 2:
            raise ValueError(
                "Regression requires at least two distinct target values."
            )

    # --------------------------------------------------------
    # STEP 5: IDENTIFY IDENTIFIERS
    # --------------------------------------------------------

    detected_identifiers = _detect_identifier_columns(
        df.drop(columns=[target_column])
    )

    if identifier_columns is not None:

        detected_identifiers = list(dict.fromkeys(
            detected_identifiers + list(identifier_columns)
        ))

    detected_identifiers = [
        column
        for column in detected_identifiers
        if column in df.columns and column != target_column
    ]

    X = df.drop(
        columns=[
            target_column,
            *detected_identifiers
        ],
        errors="ignore"
    ).copy()

    print("\nIdentifier columns excluded:")
    print(detected_identifiers)

    # --------------------------------------------------------
    # STEP 6: DETECT SPECIAL FEATURES
    # --------------------------------------------------------

    datetime_columns = _detect_datetime_columns(X)
    text_columns = _detect_long_text_columns(X)

    X = X.drop(
        columns=[
            *datetime_columns,
            *text_columns
        ],
        errors="ignore"
    )

    # --------------------------------------------------------
    # STEP 7: PREPARE FEATURES
    # --------------------------------------------------------

    (
        X,
        empty_feature_columns,
        numeric_like_columns
    ) = _prepare_features(X)

    if X.shape[1] == 0:
        raise ValueError(
            "No usable features remain."
        )

    numeric_features = X.select_dtypes(
        include=["number"]
    ).columns.tolist()

    categorical_features = [
        column
        for column in X.columns
        if column not in numeric_features
    ]

    print("\nNumerical features:", len(numeric_features))
    print("Categorical features:", len(categorical_features))
    print("Total features:", X.shape[1])

    # --------------------------------------------------------
    # STEP 8: VALIDATE AND SPLIT
    # --------------------------------------------------------

    if not 0.10 <= test_size <= 0.40:
        raise ValueError(
            "test_size must be between 0.10 and 0.40."
        )

    if task_type == "classification":

        class_counts = y.value_counts()

        if class_counts.min() < 2:
            raise ValueError(
                "Each class needs at least two records."
            )

        number_of_classes = len(class_counts)

        estimated_test_records = int(
            np.ceil(len(X) * test_size)
        )

        estimated_train_records = (
            len(X) - estimated_test_records
        )

        if (
            estimated_test_records < number_of_classes
            or estimated_train_records < number_of_classes
        ):
            raise ValueError(
                "The dataset is too small for a stratified "
                "train/test split with the current test size."
            )

        stratify_target = y

    else:

        stratify_target = None

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=stratify_target
    )

    if task_type == "classification":

        training_class_counts = y_train.value_counts()

        if training_class_counts.min() < 2:
            raise ValueError(
                "At least two training records per class are "
                "required for cross-validation."
            )

        cv_splits = min(
            5,
            int(training_class_counts.min())
        )

    else:

        cv_splits = min(
            5,
            len(X_train)
        )

    if cv_splits < 2:
        raise ValueError(
            "Not enough training records for cross-validation."
        )

    print("\nTraining records:", len(X_train))
    print("Testing records:", len(X_test))
    print("CV folds:", cv_splits)

    # --------------------------------------------------------
    # STEP 9: CROSS-VALIDATION CONFIGURATION
    # --------------------------------------------------------

    if task_type == "classification":

        cross_validation = StratifiedKFold(
            n_splits=cv_splits,
            shuffle=True,
            random_state=random_state
        )

        if len(class_names) == 2:

            scoring = {
                "accuracy": "accuracy",
                "precision": "precision",
                "recall": "recall",
                "f1": "f1",
                "roc_auc": "roc_auc",
                "average_precision": "average_precision"
            }

        else:

            scoring = {
                "accuracy": "accuracy",
                "precision": "precision_weighted",
                "recall": "recall_weighted",
                "f1": "f1_weighted",
                "roc_auc": "roc_auc_ovr_weighted"
            }

        selection_metric = "f1"

    else:

        cross_validation = KFold(
            n_splits=cv_splits,
            shuffle=True,
            random_state=random_state
        )

        scoring = {
            "rmse": "neg_root_mean_squared_error",
            "mae": "neg_mean_absolute_error",
            "r2": "r2"
        }

        selection_metric = "rmse"

    # --------------------------------------------------------
    # STEP 10: MODEL CANDIDATES
    # --------------------------------------------------------

    if task_type == "classification":
        models = _classification_models(random_state)
    else:
        models = _regression_models(random_state)

    comparison_rows = []
    cross_validation_report = {}
    trained_pipelines = {}

    print("\n========== BASELINE MODEL COMPARISON ==========")

    # --------------------------------------------------------
    # STEP 11: CROSS-VALIDATION
    # --------------------------------------------------------

    for model_name, estimator in models.items():

        print("\nEvaluating:", model_name)

        pipeline = create_generic_model_pipeline(
            estimator,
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
            return_train_score=True,
            error_score="raise"
        )

        trained_pipelines[model_name] = pipeline

        result = {
            "model": model_name
        }

        detailed_result = {}

        for metric in scoring:

            test_values = scores["test_" + metric]
            train_values = scores["train_" + metric]

            if task_type == "regression" and metric in [
                "rmse",
                "mae"
            ]:

                test_values = -test_values
                train_values = -train_values

            test_mean = float(np.mean(test_values))
            test_std = float(np.std(test_values))
            train_mean = float(np.mean(train_values))

            result[f"cv_{metric}_mean"] = test_mean
            result[f"cv_{metric}_std"] = test_std
            result[f"train_{metric}_mean"] = train_mean

            detailed_result[metric] = {
                "validation_mean": test_mean,
                "validation_std": test_std,
                "training_mean": train_mean
            }

        if task_type == "classification":

            result["selection_score"] = result["cv_f1_mean"]

            detailed_result["overfitting_gap"] = (
                result["train_f1_mean"]
                - result["cv_f1_mean"]
            )

        else:

            result["selection_score"] = result["cv_rmse_mean"]

            detailed_result["overfitting_gap"] = (
                result["cv_rmse_mean"]
                - result["train_rmse_mean"]
            )

        comparison_rows.append(result)

        cross_validation_report[model_name] = detailed_result

    comparison_df = pd.DataFrame(comparison_rows)

    if task_type == "classification":

        comparison_df = comparison_df.sort_values(
            by=["cv_f1_mean", "cv_roc_auc_mean"],
            ascending=False
        )

    else:

        comparison_df = comparison_df.sort_values(
            by="cv_rmse_mean",
            ascending=True
        )

    comparison_df = comparison_df.reset_index(drop=True)

    print("\n========== MODEL COMPARISON ==========")
    print(comparison_df.to_string(index=False))

    # --------------------------------------------------------
    # STEP 12: HYPERPARAMETER TUNING
    # --------------------------------------------------------

    if task_type == "classification":

        candidates = [
            name
            for name in comparison_df["model"].tolist()
            if name != "Dummy Classifier"
        ]

        tuning_scoring = (
            "f1"
            if len(class_names) == 2
            else "f1_weighted"
        )

    else:

        candidates = [
            name
            for name in comparison_df["model"].tolist()
            if name != "Dummy Regressor"
        ]

        tuning_scoring = "neg_root_mean_squared_error"

    top_candidates = candidates[:2]

    tuned_results = []

    print("\n========== HYPERPARAMETER TUNING ==========")

    for model_name in top_candidates:

        parameters = _get_parameter_distributions(
            model_name,
            task_type
        )

        if not parameters:
            continue

        print("\nTuning:", model_name)

        search = RandomizedSearchCV(
            estimator=trained_pipelines[model_name],
            param_distributions=parameters,
            n_iter=6,
            scoring=tuning_scoring,
            cv=cross_validation,
            random_state=random_state,
            n_jobs=1,
            refit=True,
            error_score="raise"
        )

        search.fit(
            X_train,
            y_train
        )

        best_score = float(search.best_score_)

        if task_type == "regression":
            best_score = -best_score

        tuned_results.append({

            "model": model_name,

            "pipeline": search.best_estimator_,

            "score": best_score,

            "best_parameters": search.best_params_
        })

        print("Best tuning score:", best_score)
        print("Best parameters:", search.best_params_)

    # --------------------------------------------------------
    # STEP 13: SELECT BEST MODEL
    # --------------------------------------------------------

    baseline_best_name = comparison_df.iloc[0]["model"]

    baseline_best_score = float(
        comparison_df.iloc[0]["selection_score"]
    )

    best_model_name = baseline_best_name
    best_model = trained_pipelines[baseline_best_name]
    best_selection_score = baseline_best_score
    best_parameters = {}

    for tuned in tuned_results:

        if task_type == "classification":
            improved = tuned["score"] > best_selection_score
        else:
            improved = tuned["score"] < best_selection_score

        if improved:

            best_model_name = tuned["model"] + " (Tuned)"
            best_model = tuned["pipeline"]
            best_selection_score = tuned["score"]
            best_parameters = tuned["best_parameters"]

    print("\nSelected model:", best_model_name)
    print("Selection metric:", selection_metric)
    print("Selected CV score:", best_selection_score)

    # --------------------------------------------------------
    # STEP 14: FINAL MODEL TRAINING
    # --------------------------------------------------------

    print("\n========== FINAL MODEL TRAINING ==========")

    if "(Tuned)" not in best_model_name:

        best_model.fit(
            X_train,
            y_train
        )

    # Tuned models are already fitted by RandomizedSearchCV.

    # --------------------------------------------------------
    # STEP 15: THRESHOLD OPTIMIZATION AND TEST EVALUATION
    # --------------------------------------------------------

    print("\n========== INDEPENDENT TEST EVALUATION ==========")

    classification_threshold = 0.50
    threshold_results = []

    if task_type == "classification":

        if len(class_names) == 2:

            print("\n========== THRESHOLD OPTIMIZATION ==========")

            (
                classification_threshold,
                threshold_results
            ) = _find_best_classification_threshold(
                best_model,
                X_train,
                y_train,
                cross_validation
            )

        (
            test_metrics,
            final_classification_report
        ) = _evaluate_classification(
            best_model,
            X_test,
            y_test,
            class_names,
            threshold=classification_threshold
        )

    else:

        test_metrics = _evaluate_regression(
            best_model,
            X_test,
            y_test
        )

        final_classification_report = None

    print("\nFinal test metrics:")

    for metric, value in test_metrics.items():
        print(f"{metric}: {value}")

    # --------------------------------------------------------
    # STEP 16: TRAINING PERFORMANCE AND GAP INDICATOR
    # --------------------------------------------------------

    if task_type == "classification":

        # Use the SAME threshold for training and test metrics.
        if len(class_names) == 2 and hasattr(best_model, "predict_proba"):

            train_probabilities = best_model.predict_proba(X_train)

            train_predictions = (
                train_probabilities[:, 1] >= classification_threshold
            ).astype(int)

        else:

            train_predictions = best_model.predict(X_train)

        training_metrics = {

            "accuracy": float(
                accuracy_score(
                    y_train,
                    train_predictions
                )
            ),

            "precision": float(
                precision_score(
                    y_train,
                    train_predictions,
                    average=(
                        "binary"
                        if len(class_names) == 2
                        else "weighted"
                    ),
                    zero_division=0
                )
            ),

            "recall": float(
                recall_score(
                    y_train,
                    train_predictions,
                    average=(
                        "binary"
                        if len(class_names) == 2
                        else "weighted"
                    ),
                    zero_division=0
                )
            ),

            "f1_score": float(
                f1_score(
                    y_train,
                    train_predictions,
                    average=(
                        "binary"
                        if len(class_names) == 2
                        else "weighted"
                    ),
                    zero_division=0
                )
            )
        }

        overfitting_gap = (
            training_metrics["f1_score"]
            - best_selection_score
        )

        if overfitting_gap > 0.15:
            overfitting_status = "Possible overfitting"

        elif overfitting_gap > 0.08:
            overfitting_status = "Moderate training-validation gap"

        else:
            overfitting_status = (
                "No major training-validation gap detected"
            )

    else:

        train_predictions = best_model.predict(X_train)

        training_rmse = np.sqrt(
            mean_squared_error(
                y_train,
                train_predictions
            )
        )

        training_metrics = {

            "rmse": float(training_rmse),

            "mae": float(
                mean_absolute_error(
                    y_train,
                    train_predictions
                )
            ),

            "r2_score": float(
                r2_score(
                    y_train,
                    train_predictions
                )
            )
        }

        overfitting_gap = (
            best_selection_score - training_rmse
        )

        if (
            training_rmse > 0
            and overfitting_gap / training_rmse > 0.50
        ):

            overfitting_status = "Possible overfitting"

        elif (
            training_rmse > 0
            and overfitting_gap / training_rmse > 0.20
        ):

            overfitting_status = "Moderate training-validation gap"

        else:

            overfitting_status = (
                "No major training-validation gap detected"
            )

    # --------------------------------------------------------
    # STEP 17: SAVE MODEL
    # --------------------------------------------------------

    model_path = (
        output_dir / "generic_trained_model.joblib"
    )

    joblib.dump(
        best_model,
        model_path
    )

    # --------------------------------------------------------
    # STEP 18: SAVE MODEL COMPARISON
    # --------------------------------------------------------

    comparison_path = (
        output_dir / "generic_model_comparison.csv"
    )

    comparison_df.to_csv(
        comparison_path,
        index=False
    )

    # --------------------------------------------------------
    # STEP 19: PREPARE EVALUATION REPORT
    # --------------------------------------------------------

    report = {

        "dataset": str(input_path),

        "task_type": task_type,

        "target_column": target_column,

        "selection_metric": selection_metric,

        "best_model": best_model_name,

        "selected_cv_score": float(best_selection_score),

        "total_records": int(len(df)),

        "training_records": int(len(X_train)),

        "testing_records": int(len(X_test)),

        "removed_target_records": int(removed_target_records),

        "identifier_columns": detected_identifiers,

        "excluded_text_columns": text_columns,

        "excluded_datetime_columns": datetime_columns,

        "empty_feature_columns": empty_feature_columns,

        "numeric_features": numeric_features,

        "categorical_features": categorical_features,

        "numeric_like_columns_detected": numeric_like_columns,

        "input_feature_count": int(X.shape[1]),

        "cross_validation_folds": int(cv_splits),

        "label_mapping": label_mapping,

        "positive_label": positive_label,

        "classification_threshold": (
            float(classification_threshold)
            if task_type == "classification"
            and len(class_names) == 2
            else None
        ),

        "threshold_optimization_results": threshold_results,

        "cross_validation_results": cross_validation_report,

        "baseline_comparison": comparison_df.to_dict(
            orient="records"
        ),

        "tuning_results": [
            {
                "model": item["model"],
                "score": item["score"],
                "best_parameters": item["best_parameters"]
            }
            for item in tuned_results
        ],

        "best_parameters": best_parameters,

        "training_metrics": training_metrics,

        "overfitting_gap": float(overfitting_gap),

        "overfitting_status": overfitting_status,

        "overfitting_note": (
            "This is a heuristic comparison between training "
            "performance and cross-validation performance. "
            "It is an indicator, not definitive proof of overfitting."
        ),

        "final_test_metrics": test_metrics,

        "classification_report": final_classification_report,

        "saved_model": str(model_path),

        "model_comparison_file": str(comparison_path),

        "model_path": str(model_path),

        "comparison_path": str(comparison_path)
    }

    # --------------------------------------------------------
    # STEP 20: SAVE JSON REPORT
    # --------------------------------------------------------

    evaluation_path = (
        output_dir / "generic_model_evaluation.json"
    )

    report["evaluation_path"] = str(evaluation_path)

    with open(
        evaluation_path,
        "w",
        encoding="utf-8"
    ) as report_file:

        json.dump(
            _json_safe(report),
            report_file,
            indent=4,
            ensure_ascii=False
        )

    # --------------------------------------------------------
    # STEP 21: FINAL OUTPUT
    # --------------------------------------------------------

    print("\n========== CODATAAI ML COMPLETED ==========")

    print("\nBest model:", best_model_name)

    if task_type == "classification" and len(class_names) == 2:

        print(
            "Selected classification threshold:",
            classification_threshold
        )

    print("Model:", model_path)
    print("Comparison:", comparison_path)
    print("Evaluation:", evaluation_path)
    print("Training-validation gap:", overfitting_status)

    return best_model, report
