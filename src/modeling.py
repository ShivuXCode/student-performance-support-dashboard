"""Scikit-learn training pipelines, evaluation metrics, comparison, and Joblib export."""

from __future__ import annotations

import io
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_score,
    r2_score,
    recall_score,
    root_mean_squared_error,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor, export_text

from src.config import (
    CLF_MODELS,
    LABEL_NEEDS_REVIEW,
    LABEL_PASS,
    MODELS_DIR,
    RANDOM_SEED,
    REG_MODELS,
    TARGET_COLUMN,
    TEST_SIZE,
    get_feature_columns,
    split_feature_types,
)


@dataclass
class ClassificationResult:
    """Evaluation bundle for all classification models on a single train/test split."""

    timing: str
    pass_threshold: int
    feature_names: list[str]
    train_size: int
    test_size: int
    class_counts_train: dict[str, int]
    class_counts_test: dict[str, int]
    comparison_df: pd.DataFrame
    pipelines: dict[str, Pipeline]
    confusion_matrices: dict[str, np.ndarray]
    y_test: pd.Series
    test_predictions: dict[str, np.ndarray]
    test_probabilities: dict[str, np.ndarray | None]


@dataclass
class RegressionResult:
    """Evaluation bundle for all regression models on a single train/test split."""

    timing: str
    feature_names: list[str]
    train_size: int
    test_size: int
    comparison_df: pd.DataFrame
    pipelines: dict[str, Pipeline]
    y_test: pd.Series
    test_predictions: dict[str, np.ndarray]


def build_preprocessor(
    feature_names: list[str],
    scale_numeric: bool,
) -> ColumnTransformer:
    """Build a leakage-safe ColumnTransformer for numeric and categorical features."""
    numeric_features, categorical_features = split_feature_types(feature_names)

    num_steps: list[tuple[str, Any]] = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scaler", StandardScaler()))
    numeric_transformer = Pipeline(steps=num_steps)

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features),
        ],
        remainder="drop",
    )


def _make_classification_estimator(
    model_name: str,
    tree_max_depth: int,
    knn_neighbors: int,
    svm_cv_folds: int = 3,
) -> tuple[Any, bool]:
    """Return ``(estimator, scale_numeric)`` for a supported classifier."""
    if model_name == "Decision Tree":
        # Keep numeric features unscaled so Decision Tree split thresholds stay in original units
        return (
            DecisionTreeClassifier(
                max_depth=tree_max_depth,
                min_samples_leaf=5,
                random_state=RANDOM_SEED,
            ),
            False,
        )
    if model_name == "K-Nearest Neighbors (KNN)":
        return KNeighborsClassifier(n_neighbors=knn_neighbors), True
    if model_name == "Naive Bayes":
        return GaussianNB(), True
    if model_name == "Support Vector Machine (SVM)":
        base_svc = SVC(kernel="rbf", C=1.0, random_state=RANDOM_SEED)
        if svm_cv_folds >= 2:
            return (
                CalibratedClassifierCV(base_svc, cv=svm_cv_folds, ensemble=False),
                True,
            )
        return base_svc, True
    raise ValueError(f"Unsupported classification model: {model_name}")


def _make_regression_estimator(
    model_name: str, tree_max_depth: int
) -> tuple[Any, bool]:
    """Return ``(estimator, scale_numeric)`` for a supported regressor."""
    if model_name == "Linear Regression":
        return LinearRegression(), True
    if model_name == "Decision Tree Regressor":
        return (
            DecisionTreeRegressor(
                max_depth=tree_max_depth,
                min_samples_leaf=5,
                random_state=RANDOM_SEED,
            ),
            False,
        )
    raise ValueError(f"Unsupported regression model: {model_name}")


def derive_classification_target(g3_series: pd.Series, pass_threshold: int) -> pd.Series:
    """Convert numeric G3 grades into 'Pass' or 'Needs review' labels."""
    return pd.Series(
        np.where(g3_series >= pass_threshold, LABEL_PASS, LABEL_NEEDS_REVIEW),
        index=g3_series.index,
        name="target_label",
    )


def train_and_evaluate_classification(
    df: pd.DataFrame,
    timing: str,
    pass_threshold: int,
    tree_max_depth: int = 4,
    knn_neighbors: int = 7,
) -> ClassificationResult:
    """Train and evaluate all classification models inside scikit-learn Pipelines."""
    feature_names = get_feature_columns(timing)
    X = df[feature_names].copy()
    y = derive_classification_target(df[TARGET_COLUMN], pass_threshold)

    value_counts = y.value_counts()
    if len(value_counts) < 2:
        only_class = value_counts.index[0]
        raise ValueError(
            f"At Pass threshold G3 >= {pass_threshold}, all records belong to '{only_class}'. "
            "Adjust the threshold so both 'Pass' and 'Needs review' examples exist."
        )

    can_stratify = int(value_counts.min()) >= 2
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
        stratify=y if can_stratify else None,
    )

    # Adjust k and SVM calibration folds if training split is small
    effective_k = max(1, min(knn_neighbors, len(X_train)))
    min_train_class = int(y_train.value_counts().min())
    svm_cv_folds = min(3, min_train_class)

    pipelines: dict[str, Pipeline] = {}
    confusion_matrices: dict[str, np.ndarray] = {}
    test_predictions: dict[str, np.ndarray] = {}
    test_probabilities: dict[str, np.ndarray | None] = {}
    rows: list[dict[str, Any]] = []

    labels_order = [LABEL_PASS, LABEL_NEEDS_REVIEW]

    for model_name in CLF_MODELS:
        estimator, scale_numeric = _make_classification_estimator(
            model_name,
            tree_max_depth=tree_max_depth,
            knn_neighbors=effective_k,
            svm_cv_folds=svm_cv_folds,
        )
        preprocessor = build_preprocessor(feature_names, scale_numeric=scale_numeric)
        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test) if hasattr(pipe, "predict_proba") else None

        acc = accuracy_score(y_test, y_pred)
        # Focus Precision / Recall / F1 on identifying 'Needs review' students
        prec_review = precision_score(
            y_test, y_pred, pos_label=LABEL_NEEDS_REVIEW, zero_division=0
        )
        rec_review = recall_score(
            y_test, y_pred, pos_label=LABEL_NEEDS_REVIEW, zero_division=0
        )
        f1_review = f1_score(
            y_test, y_pred, pos_label=LABEL_NEEDS_REVIEW, zero_division=0
        )
        f1_weighted = f1_score(y_test, y_pred, average="weighted", zero_division=0)

        cm = confusion_matrix(y_test, y_pred, labels=labels_order)

        pipelines[model_name] = pipe
        confusion_matrices[model_name] = cm
        test_predictions[model_name] = y_pred
        test_probabilities[model_name] = y_prob

        rows.append(
            {
                "Model": model_name,
                "Accuracy": round(float(acc), 4),
                "Precision (Needs review)": round(float(prec_review), 4),
                "Recall (Needs review)": round(float(rec_review), 4),
                "F1 (Needs review)": round(float(f1_review), 4),
                "Weighted F1": round(float(f1_weighted), 4),
            }
        )

    comparison_df = pd.DataFrame(rows).sort_values(
        by=["F1 (Needs review)", "Accuracy"], ascending=False
    ).reset_index(drop=True)

    return ClassificationResult(
        timing=timing,
        pass_threshold=pass_threshold,
        feature_names=feature_names,
        train_size=len(X_train),
        test_size=len(X_test),
        class_counts_train=y_train.value_counts().to_dict(),
        class_counts_test=y_test.value_counts().to_dict(),
        comparison_df=comparison_df,
        pipelines=pipelines,
        confusion_matrices=confusion_matrices,
        y_test=y_test,
        test_predictions=test_predictions,
        test_probabilities=test_probabilities,
    )


def train_and_evaluate_regression(
    df: pd.DataFrame,
    timing: str,
    tree_max_depth: int = 4,
) -> RegressionResult:
    """Train and evaluate all regression models inside scikit-learn Pipelines."""
    feature_names = get_feature_columns(timing)
    X = df[feature_names].copy()
    y = df[TARGET_COLUMN].astype(float).copy()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_SEED,
    )

    pipelines: dict[str, Pipeline] = {}
    test_predictions: dict[str, np.ndarray] = {}
    rows: list[dict[str, Any]] = []

    for model_name in REG_MODELS:
        estimator, scale_numeric = _make_regression_estimator(
            model_name, tree_max_depth=tree_max_depth
        )
        preprocessor = build_preprocessor(feature_names, scale_numeric=scale_numeric)
        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", estimator),
            ]
        )
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = root_mean_squared_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)

        pipelines[model_name] = pipe
        test_predictions[model_name] = y_pred

        rows.append(
            {
                "Model": model_name,
                "MAE (grade points)": round(float(mae), 4),
                "RMSE (grade points)": round(float(rmse), 4),
                "R²": round(float(r2), 4),
            }
        )

    comparison_df = pd.DataFrame(rows).sort_values(
        by=["MAE (grade points)"], ascending=True
    ).reset_index(drop=True)

    return RegressionResult(
        timing=timing,
        feature_names=feature_names,
        train_size=len(X_train),
        test_size=len(X_test),
        comparison_df=comparison_df,
        pipelines=pipelines,
        y_test=y_test,
        test_predictions=test_predictions,
    )


def get_clean_transformed_feature_names(pipeline: Pipeline) -> list[str]:
    """Return clean feature names from the fitted ColumnTransformer."""
    preprocessor: ColumnTransformer = pipeline.named_steps["preprocessor"]
    raw_names = preprocessor.get_feature_names_out()
    cleaned: list[str] = []
    for name in raw_names:
        if name.startswith("num__"):
            cleaned.append(name[len("num__") :])
        elif name.startswith("cat__"):
            cleaned.append(name[len("cat__") :])
        else:
            cleaned.append(name)
    return cleaned


def extract_tree_rules_and_importances(
    pipeline: Pipeline,
) -> tuple[str, pd.DataFrame]:
    """Extract readable Decision Tree text rules and sorted feature importances."""
    model = pipeline.named_steps["model"]
    if not isinstance(model, (DecisionTreeClassifier, DecisionTreeRegressor)):
        raise ValueError("Selected pipeline is not a Decision Tree model.")

    feature_names = get_clean_transformed_feature_names(pipeline)
    rules_text = export_text(model, feature_names=feature_names, decimals=2)

    importances = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance": np.round(model.feature_importances_, 4),
        }
    )
    importances = (
        importances[importances["Importance"] > 0]
        .sort_values(by="Importance", ascending=False)
        .reset_index(drop=True)
    )
    return rules_text, importances


def predict_single_student(
    pipeline: Pipeline,
    student_record: dict[str, Any],
    feature_names: list[str],
) -> dict[str, Any]:
    """Run inference for a single student record using the trained Pipeline."""
    row_df = pd.DataFrame([{col: student_record[col] for col in feature_names}])
    prediction = pipeline.predict(row_df)[0]

    probabilities: dict[str, float] | None = None
    if hasattr(pipeline, "predict_proba"):
        probs = pipeline.predict_proba(row_df)[0]
        classes = list(pipeline.classes_)
        probabilities = {str(cls): float(prob) for cls, prob in zip(classes, probs)}

    return {
        "prediction": prediction,
        "probabilities": probabilities,
        "inputs_used": row_df.iloc[0].to_dict(),
    }


def export_model_bundle_bytes(
    pipeline: Pipeline,
    metadata: dict[str, Any],
) -> bytes:
    """Serialize a trained Pipeline and its metadata into Joblib bytes."""
    bundle = {"pipeline": pipeline, "metadata": metadata}
    buffer = io.BytesIO()
    joblib.dump(bundle, buffer)
    return buffer.getvalue()


def save_model_bundle_to_disk(
    pipeline: Pipeline,
    metadata: dict[str, Any],
    filename: str = "latest_student_model.joblib",
) -> Path:
    """Save a trained Pipeline and metadata to ``models/`` using Joblib."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    target_path = MODELS_DIR / filename
    joblib.dump({"pipeline": pipeline, "metadata": metadata}, target_path)
    return target_path
