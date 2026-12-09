"""Automated tests for data validation, leakage rules, ML pipelines, and Streamlit screens."""

from __future__ import annotations

import io
import joblib
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from src.config import (
    CLF_MODELS,
    EARLY_TERM_FEATURES,
    LATER_TERM_FEATURES,
    PROJECT_ROOT,
    REG_MODELS,
    SAMPLE_DATA_PATH,
    TARGET_COLUMN,
    TIMING_EARLY,
    TIMING_LATER,
)
from src.data_loader import (
    generate_csv_template,
    read_csv_flexible,
    validate_and_prepare_dataframe,
)
from src.modeling import (
    export_model_bundle_bytes,
    extract_tree_rules_and_importances,
    predict_single_student,
    train_and_evaluate_classification,
    train_and_evaluate_regression,
)


def test_sample_dataset_valid_both_timings() -> None:
    raw_df = read_csv_flexible(SAMPLE_DATA_PATH)
    for timing in (TIMING_EARLY, TIMING_LATER):
        clean_df, report = validate_and_prepare_dataframe(raw_df, timing=timing)
        assert report.is_valid
        assert report.usable_rows == len(raw_df)
        assert "student_id" in clean_df.columns


def test_semicolon_csv_and_template_roundtrip() -> None:
    template_bytes = generate_csv_template(include_examples=True)
    df_comma = read_csv_flexible(template_bytes)
    semicolon_bytes = df_comma.to_csv(sep=";", index=False).encode("utf-8")
    df_semi = read_csv_flexible(semicolon_bytes)
    assert list(df_comma.columns) == list(df_semi.columns)
    assert len(df_semi) == 2


def test_validation_reports_missing_and_invalid_columns() -> None:
    raw_df = read_csv_flexible(SAMPLE_DATA_PATH).head(25).copy()
    raw_df["extra_unsupported_col"] = "ignore_me"
    raw_df.loc[0, "absences"] = -5  # out of range
    raw_df.loc[1, "school"] = "UNKNOWN"  # unexpected category
    raw_df.loc[2, "age"] = None  # missing feature

    clean_df, report = validate_and_prepare_dataframe(raw_df, timing=TIMING_EARLY)
    assert report.is_valid
    assert "extra_unsupported_col" in report.unsupported_columns
    assert not report.invalid_summary.empty
    assert not report.missing_summary.empty
    assert "extra_unsupported_col" not in clean_df.columns

    # Missing required column must fail validation
    broken_df = raw_df.drop(columns=["studytime"])
    _, broken_report = validate_and_prepare_dataframe(broken_df, timing=TIMING_EARLY)
    assert not broken_report.is_valid
    assert "studytime" in broken_report.missing_required_columns


def test_data_leakage_rules_early_vs_later() -> None:
    assert "G1" not in EARLY_TERM_FEATURES
    assert "G2" not in EARLY_TERM_FEATURES
    assert TARGET_COLUMN not in EARLY_TERM_FEATURES

    assert "G1" in LATER_TERM_FEATURES
    assert "G2" in LATER_TERM_FEATURES
    assert TARGET_COLUMN not in LATER_TERM_FEATURES

    raw_df = read_csv_flexible(SAMPLE_DATA_PATH)
    clean_df, _ = validate_and_prepare_dataframe(raw_df, timing=TIMING_EARLY)

    early_clf = train_and_evaluate_classification(clean_df, TIMING_EARLY, pass_threshold=10)
    later_clf = train_and_evaluate_classification(clean_df, TIMING_LATER, pass_threshold=10)

    assert "G1" not in early_clf.feature_names and "G2" not in early_clf.feature_names
    assert "G1" in later_clf.feature_names and "G2" in later_clf.feature_names


def test_classification_models_and_explainability() -> None:
    raw_df = read_csv_flexible(SAMPLE_DATA_PATH)
    clean_df, _ = validate_and_prepare_dataframe(raw_df, timing=TIMING_LATER)
    res = train_and_evaluate_classification(clean_df, TIMING_LATER, pass_threshold=10)

    assert set(res.pipelines.keys()) == set(CLF_MODELS)
    assert len(res.comparison_df) == len(CLF_MODELS)

    for model_name in CLF_MODELS:
        assert res.confusion_matrices[model_name].shape == (2, 2)
        assert res.test_probabilities[model_name] is not None

    rules_text, importances = extract_tree_rules_and_importances(res.pipelines["Decision Tree"])
    assert "G2" in rules_text or "G1" in rules_text
    assert not importances.empty

    # Single student inference & Joblib export
    sample_row = clean_df.iloc[0].to_dict()
    pred = predict_single_student(res.pipelines["Decision Tree"], sample_row, res.feature_names)
    assert pred["prediction"] in ("Pass", "Needs review")
    assert pred["probabilities"] is not None
    assert pytest.approx(sum(pred["probabilities"].values()), abs=1e-6) == 1.0

    bundle_bytes = export_model_bundle_bytes(
        res.pipelines["Decision Tree"], {"algorithm": "Decision Tree"}
    )
    loaded = joblib.load(io.BytesIO(bundle_bytes))
    assert "pipeline" in loaded and loaded["metadata"]["algorithm"] == "Decision Tree"


def test_regression_models() -> None:
    raw_df = read_csv_flexible(SAMPLE_DATA_PATH)
    clean_df, _ = validate_and_prepare_dataframe(raw_df, timing=TIMING_LATER)
    res = train_and_evaluate_regression(clean_df, TIMING_LATER)

    assert set(res.pipelines.keys()) == set(REG_MODELS)
    assert len(res.comparison_df) == len(REG_MODELS)
    assert "MAE (grade points)" in res.comparison_df.columns
    assert "R²" in res.comparison_df.columns


def test_streamlit_all_six_screens_render_cleanly() -> None:
    at = AppTest.from_file(str(PROJECT_ROOT / "app.py"), default_timeout=20)
    at.run()
    assert not at.exception

    screens = [
        "1. Overview",
        "2. Data",
        "3. Model",
        "4. Student review",
        "5. Class dashboard",
        "6. About and limitations",
    ]
    for screen in screens:
        at.sidebar.radio[0].set_value(screen).run()
        assert not at.exception, f"Screen '{screen}' raised exception: {at.exception}"

    # Also test switching to Regression + Later-term across Model, Student review, and Class dashboard
    at.sidebar.radio[1].set_value("Regression (Numeric G3 grade, 0–20)").run()
    at.sidebar.radio[2].set_value(TIMING_LATER).run()
    at.sidebar.radio[0].set_value("3. Model").run()
    assert not at.exception

    at.sidebar.radio[0].set_value("4. Student review").run()
    assert not at.exception
    at.selectbox[0].set_value("STU-001").run()
    assert not at.exception

    at.sidebar.radio[0].set_value("5. Class dashboard").run()
    assert not at.exception
