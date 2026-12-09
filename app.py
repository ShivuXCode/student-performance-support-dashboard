"""Student Performance Prediction and Support Dashboard (Streamlit Application).

Educational prototype for faculty review using the UCI Student Performance
schema (student-mat.csv) and scikit-learn preprocessing + modeling pipelines.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import streamlit as st

from src.charts import (
    plot_absences_by_category,
    plot_category_breakdown,
    plot_classification_comparison,
    plot_confusion_matrix,
    plot_decision_tree_figure,
    plot_feature_importances,
    plot_grade_distribution,
    plot_predicted_vs_actual,
    plot_studytime_by_category,
)
from src.config import (
    CLF_MODELS,
    DEFAULT_PASS_THRESHOLD,
    DISPLAY_ID_COLUMN,
    EARLY_TERM_FEATURES,
    GRADE_PERIOD_COLUMNS,
    LABEL_NEEDS_REVIEW,
    LABEL_PASS,
    LATER_TERM_FEATURES,
    MODE_CLASSIFICATION,
    MODE_REGRESSION,
    RANDOM_SEED,
    REG_MODELS,
    SAMPLE_DATA_PATH,
    SCHEMA_BY_NAME,
    TARGET_COLUMN,
    TIMING_EARLY,
    TIMING_LATER,
    UCI_DATASET_PAGE_URL,
    UCI_LOCAL_DATA_PATH,
    get_feature_columns,
)
from src.data_loader import (
    ValidationReport,
    download_uci_student_mat,
    generate_csv_template,
    get_schema_reference_df,
    read_csv_flexible,
    validate_and_prepare_dataframe,
)
from src.modeling import (
    ClassificationResult,
    RegressionResult,
    derive_classification_target,
    export_model_bundle_bytes,
    extract_tree_rules_and_importances,
    predict_single_student,
    train_and_evaluate_classification,
    train_and_evaluate_regression,
)

SCREENS: tuple[str, ...] = (
    "1. Overview",
    "2. Data",
    "3. Model",
    "4. Student review",
    "5. Class dashboard",
    "6. About and limitations",
)


def init_session_state() -> None:
    """Initialize default application state so the app works immediately on launch."""
    if "active_screen" not in st.session_state:
        st.session_state["active_screen"] = SCREENS[0]
    if "prediction_mode" not in st.session_state:
        st.session_state["prediction_mode"] = MODE_CLASSIFICATION
    if "pass_threshold" not in st.session_state:
        st.session_state["pass_threshold"] = DEFAULT_PASS_THRESHOLD
    if "prediction_timing" not in st.session_state:
        st.session_state["prediction_timing"] = TIMING_EARLY
    if "clf_algorithm" not in st.session_state:
        st.session_state["clf_algorithm"] = CLF_MODELS[0]
    if "reg_algorithm" not in st.session_state:
        st.session_state["reg_algorithm"] = REG_MODELS[0]
    if "tree_max_depth" not in st.session_state:
        st.session_state["tree_max_depth"] = 4
    if "knn_neighbors" not in st.session_state:
        st.session_state["knn_neighbors"] = 7

    if "raw_df" not in st.session_state:
        sample_df = read_csv_flexible(SAMPLE_DATA_PATH)
        st.session_state["raw_df"] = sample_df
        st.session_state["dataset_source"] = "Fictional sample dataset (data/sample_students.csv)"
        st.session_state["is_fictional_sample"] = True


def get_validated_data() -> tuple[pd.DataFrame, ValidationReport]:
    """Validate current raw DataFrame for the active prediction timing."""
    return validate_and_prepare_dataframe(
        st.session_state["raw_df"],
        timing=st.session_state["prediction_timing"],
    )


@st.cache_data(show_spinner=False)
def _cached_classification_run(
    df_json: str,
    timing: str,
    pass_threshold: int,
    tree_max_depth: int,
    knn_neighbors: int,
) -> ClassificationResult:
    df = pd.read_json(io.StringIO(df_json), orient="split")
    return train_and_evaluate_classification(
        df=df,
        timing=timing,
        pass_threshold=pass_threshold,
        tree_max_depth=tree_max_depth,
        knn_neighbors=knn_neighbors,
    )


@st.cache_data(show_spinner=False)
def _cached_regression_run(
    df_json: str,
    timing: str,
    tree_max_depth: int,
) -> RegressionResult:
    df = pd.read_json(io.StringIO(df_json), orient="split")
    return train_and_evaluate_regression(
        df=df,
        timing=timing,
        tree_max_depth=tree_max_depth,
    )


def get_or_train_classification(clean_df: pd.DataFrame) -> ClassificationResult:
    """Return cached ClassificationResult for current dataset and settings."""
    return _cached_classification_run(
        df_json=clean_df.to_json(orient="split"),
        timing=st.session_state["prediction_timing"],
        pass_threshold=int(st.session_state["pass_threshold"]),
        tree_max_depth=int(st.session_state["tree_max_depth"]),
        knn_neighbors=int(st.session_state["knn_neighbors"]),
    )


def get_or_train_regression(clean_df: pd.DataFrame) -> RegressionResult:
    """Return cached RegressionResult for current dataset and settings."""
    return _cached_regression_run(
        df_json=clean_df.to_json(orient="split"),
        timing=st.session_state["prediction_timing"],
        tree_max_depth=int(st.session_state["tree_max_depth"]),
    )


def _sync_mode_from_sidebar() -> None:
    st.session_state["prediction_mode"] = st.session_state["_sb_mode"]


def _sync_mode_from_model_page() -> None:
    st.session_state["prediction_mode"] = st.session_state["_model_mode"]


def _sync_threshold_from_sidebar() -> None:
    st.session_state["pass_threshold"] = st.session_state["_sb_threshold"]


def _sync_threshold_from_page() -> None:
    st.session_state["pass_threshold"] = st.session_state["_page_threshold"]


def _sync_timing_from_sidebar() -> None:
    st.session_state["prediction_timing"] = st.session_state["_sb_timing"]


def _sync_timing_from_data_page() -> None:
    st.session_state["prediction_timing"] = st.session_state["_data_timing"]


def render_sidebar() -> None:
    """Render navigation and persistent prediction settings in the sidebar."""
    with st.sidebar:
        st.title("Student Support Dashboard")
        st.caption("Educational Prototype • Faculty Review Only")

        screen = st.radio(
            "Navigation",
            options=SCREENS,
            index=SCREENS.index(st.session_state["active_screen"]),
            key="nav_radio",
        )
        st.session_state["active_screen"] = screen

        st.divider()
        st.subheader("Active Configuration")

        st.session_state["_sb_mode"] = st.session_state["prediction_mode"]
        st.radio(
            "Prediction mode",
            options=[MODE_CLASSIFICATION, MODE_REGRESSION],
            key="_sb_mode",
            on_change=_sync_mode_from_sidebar,
        )

        st.session_state["_sb_threshold"] = st.session_state["pass_threshold"]
        st.slider(
            "Pass threshold (G3 ≥)",
            min_value=1,
            max_value=20,
            key="_sb_threshold",
            on_change=_sync_threshold_from_sidebar,
            help="Students with G3 at or above this threshold are labeled 'Pass'; below are labeled 'Needs review'.",
        )

        st.session_state["_sb_timing"] = st.session_state["prediction_timing"]
        st.radio(
            "Prediction timing",
            options=[TIMING_EARLY, TIMING_LATER],
            key="_sb_timing",
            on_change=_sync_timing_from_sidebar,
            help="Early-term excludes G1 and G2 to prevent data leakage.",
        )

        st.divider()
        source_label = st.session_state["dataset_source"]
        if st.session_state["is_fictional_sample"]:
            st.info(f"**Dataset:** {source_label}\n\n*(Fictional sample data)*")
        else:
            st.success(f"**Dataset:** {source_label}")


def render_overview_screen(clean_df: pd.DataFrame, report: ValidationReport) -> None:
    """Screen 1: Purpose, active settings, target/threshold summary, and responsible-use note."""
    st.header("Student Performance Prediction and Support Dashboard")
    st.markdown(
        """
        This faculty-facing **educational prototype** uses historical course data to estimate
        academic outcomes and surface students who may benefit from timely academic advising or
        additional support.
        """
    )

    st.warning(
        "**Responsible-Use Notice:** Predictions generated by this dashboard are intended solely "
        "for supportive faculty review. They are statistical estimates—not final judgments about "
        "any student's potential—and must never be used alone for grading, discipline, admissions, "
        "or other high-impact decisions."
    )

    st.subheader("Current Session Settings")
    is_clf = st.session_state["prediction_mode"] == MODE_CLASSIFICATION
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            "Prediction Mode",
            "Classification" if is_clf else "Regression",
        )
    with col2:
        target_text = (
            f"{LABEL_PASS} / {LABEL_NEEDS_REVIEW}"
            if is_clf
            else "Numeric G3 (0–20)"
        )
        st.metric("Target", target_text)
    with col3:
        threshold_text = (
            f"G3 ≥ {st.session_state['pass_threshold']}"
            if is_clf
            else f"Ref: G3 ≥ {st.session_state['pass_threshold']}"
        )
        st.metric("Pass Threshold", threshold_text)
    with col4:
        timing_short = (
            "Early-term (no G1/G2)"
            if st.session_state["prediction_timing"] == TIMING_EARLY
            else "Later-term (with G1/G2)"
        )
        st.metric("Timing", timing_short)

    st.markdown("---")
    left, right = st.columns(2)
    with left:
        st.subheader("Active Dataset Summary")
        st.write(f"- **Source:** {st.session_state['dataset_source']}")
        if st.session_state["is_fictional_sample"]:
            st.caption(
                "Note: The default dataset is fictional and generated for offline demonstration."
            )
        st.write(f"- **Usable records:** {report.usable_rows} (of {report.total_rows} rows)")
        if report.is_valid:
            pass_count = int((clean_df[TARGET_COLUMN] >= st.session_state["pass_threshold"]).sum())
            review_count = len(clean_df) - pass_count
            st.write(
                f"- **Historical outcome split at G3 ≥ {st.session_state['pass_threshold']}:** "
                f"{pass_count} {LABEL_PASS} / {review_count} {LABEL_NEEDS_REVIEW}"
            )
        else:
            st.error("Current dataset has validation errors. Open **2. Data** to inspect.")

    with right:
        st.subheader("Recommended Workflow")
        st.markdown(
            """
            1. **Data:** Confirm or load a dataset (`student-mat.csv`, fictional sample, or your CSV) and choose *Early-term* vs. *Later-term* timing.
            2. **Model:** Compare algorithms on the test split and inspect the explainable Decision Tree rules.
            3. **Student review:** Explore an individual student's inputs and predicted support category or grade.
            4. **Class dashboard:** Filter anonymized records and review cohort-level patterns.
            """
        )


def render_data_screen(clean_df: pd.DataFrame, report: ValidationReport) -> None:
    """Screen 2: Dataset loading, template download, validation report, timing & feature list."""
    st.header("Data Management & Prediction Timing")

    st.subheader("1. Choose or Upload a Dataset")
    col_a, col_b, col_c = st.columns(3)

    with col_a:
        if st.button("Load Fictional Sample Dataset", use_container_width=True):
            st.session_state["raw_df"] = read_csv_flexible(SAMPLE_DATA_PATH)
            st.session_state["dataset_source"] = (
                "Fictional sample dataset (data/sample_students.csv)"
            )
            st.session_state["is_fictional_sample"] = True
            st.rerun()
        st.caption("200 fictional records matching the UCI schema (offline-ready).")

    with col_b:
        if UCI_LOCAL_DATA_PATH.exists():
            if st.button("Load Local UCI student-mat.csv", use_container_width=True):
                st.session_state["raw_df"] = read_csv_flexible(UCI_LOCAL_DATA_PATH)
                st.session_state["dataset_source"] = "UCI Mathematics (data/student-mat.csv)"
                st.session_state["is_fictional_sample"] = False
                st.rerun()
            st.caption("Found `data/student-mat.csv` locally.")
        else:
            if st.button("Download & Load UCI student-mat.csv", use_container_width=True):
                with st.spinner("Downloading UCI Student Performance dataset..."):
                    ok, msg = download_uci_student_mat(UCI_LOCAL_DATA_PATH)
                if ok:
                    st.session_state["raw_df"] = read_csv_flexible(UCI_LOCAL_DATA_PATH)
                    st.session_state["dataset_source"] = (
                        "UCI Mathematics (data/student-mat.csv)"
                    )
                    st.session_state["is_fictional_sample"] = False
                    st.success(msg)
                    st.rerun()
                else:
                    st.error(msg)
            st.caption(
                f"Optional online download from [UCI Archive]({UCI_DATASET_PAGE_URL}), or upload below."
            )

    with col_c:
        st.download_button(
            label="Download CSV Template",
            data=generate_csv_template(include_examples=True),
            file_name="student_performance_template.csv",
            mime="text/csv",
            use_container_width=True,
        )
        st.caption("Includes required UCI headers and two fictional example rows.")

    uploaded_file = st.file_uploader(
        "Or upload a compatible CSV file (comma- or semicolon-delimited, e.g., UCI student-mat.csv)",
        type=["csv"],
    )
    if uploaded_file is not None:
        try:
            uploaded_df = read_csv_flexible(uploaded_file)
            st.session_state["raw_df"] = uploaded_df
            st.session_state["dataset_source"] = f"Uploaded CSV ({uploaded_file.name})"
            st.session_state["is_fictional_sample"] = False
            st.success(f"Loaded '{uploaded_file.name}' ({len(uploaded_df)} rows).")
            clean_df, report = get_validated_data()
        except Exception as exc:
            st.error(f"Could not parse the uploaded CSV file: {exc}")

    if st.session_state["is_fictional_sample"]:
        st.info(
            "Currently viewing **fictional sample data** created for demonstration purposes."
        )

    st.markdown("---")
    st.subheader("2. Prediction Timing & Data Leakage Prevention")
    st.session_state["_data_timing"] = st.session_state["prediction_timing"]
    st.radio(
        "Select when predictions are being made:",
        options=[TIMING_EARLY, TIMING_LATER],
        key="_data_timing",
        on_change=_sync_timing_from_data_page,
    )

    active_features = get_feature_columns(st.session_state["prediction_timing"])
    if st.session_state["prediction_timing"] == TIMING_EARLY:
        st.info(
            "**Early-term prediction active:** Earlier grades (`G1`, `G2`) and the final grade (`G3`) "
            "are **excluded** from model inputs because `G1` and `G2` would not yet be available early in the term."
        )
    else:
        st.info(
            "**Later-term prediction active:** Earlier period grades (`G1`, `G2`) are **included** as input "
            "features alongside student background and engagement fields. Final grade (`G3`) is never an input."
        )

    with st.expander(
        f"Show active input features ({len(active_features)} features included)",
        expanded=False,
    ):
        f_col1, f_col2 = st.columns(2)
        with f_col1:
            st.markdown("**Included Input Features:**")
            st.code(", ".join(active_features), language="text")
        with f_col2:
            excluded = (
                list(GRADE_PERIOD_COLUMNS) + [TARGET_COLUMN]
                if st.session_state["prediction_timing"] == TIMING_EARLY
                else [TARGET_COLUMN]
            )
            st.markdown("**Excluded Columns (Leakage Protection):**")
            st.code(", ".join(excluded), language="text")

    st.markdown("---")
    st.subheader("3. Data Quality & Validation Report")
    m1, m2, m3 = st.columns(3)
    m1.metric("Total Rows in File", report.total_rows)
    m2.metric("Usable Rows for Modeling", report.usable_rows)
    m3.metric(
        "Validation Status",
        "Compatible" if report.is_valid else "Needs Attention",
    )

    for err in report.errors:
        st.error(err)
    for warn in report.warnings:
        st.warning(warn)

    if not report.missing_summary.empty:
        st.markdown("**Missing Values by Column**")
        st.dataframe(report.missing_summary, use_container_width=True, hide_index=True)

    if not report.invalid_summary.empty:
        st.markdown("**Invalid or Out-of-Range Values Detected**")
        st.dataframe(report.invalid_summary, use_container_width=True, hide_index=True)

    if report.missing_summary.empty and report.invalid_summary.empty and report.is_valid:
        st.success("No missing values or invalid entries detected.")

    if report.is_valid:
        st.markdown("---")
        st.subheader("4. Data Preview & Summary Statistics")
        st.dataframe(clean_df.head(20), use_container_width=True, hide_index=True)

        with st.expander("Numeric Summary Statistics", expanded=True):
            numeric_cols = clean_df.select_dtypes(include="number").columns.tolist()
            st.dataframe(
                clean_df[numeric_cols].describe().round(2).T,
                use_container_width=True,
            )

    with st.expander("Required CSV Columns & Valid Values Reference"):
        st.dataframe(get_schema_reference_df(), use_container_width=True, hide_index=True)


def render_model_screen(clean_df: pd.DataFrame, report: ValidationReport) -> None:
    """Screen 3: Model selection, training, test-set evaluation, comparison, and Decision Tree rules."""
    st.header("Model Training & Evaluation")

    if not report.is_valid:
        st.error("Please resolve dataset validation issues on **2. Data** before training models.")
        return

    c1, c2, c3 = st.columns([2, 2, 1])
    with c1:
        st.session_state["_model_mode"] = st.session_state["prediction_mode"]
        st.radio(
            "Prediction mode",
            options=[MODE_CLASSIFICATION, MODE_REGRESSION],
            key="_model_mode",
            on_change=_sync_mode_from_model_page,
        )
    with c2:
        if st.session_state["prediction_mode"] == MODE_CLASSIFICATION:
            selected_algo = st.selectbox(
                "Select classification algorithm to inspect",
                options=CLF_MODELS,
                index=CLF_MODELS.index(st.session_state["clf_algorithm"]),
            )
            st.session_state["clf_algorithm"] = selected_algo
        else:
            selected_algo = st.selectbox(
                "Select regression algorithm to inspect",
                options=REG_MODELS,
                index=REG_MODELS.index(st.session_state["reg_algorithm"]),
            )
            st.session_state["reg_algorithm"] = selected_algo
    with c3:
        st.session_state["tree_max_depth"] = st.number_input(
            "Decision Tree max depth",
            min_value=2,
            max_value=8,
            value=int(st.session_state["tree_max_depth"]),
            step=1,
            help="Shallower trees (3–5) are easier to read and less prone to overfitting.",
        )

    if st.session_state["prediction_mode"] == MODE_CLASSIFICATION:
        st.session_state["_page_threshold"] = st.session_state["pass_threshold"]
        st.slider(
            "Pass threshold (G3 ≥)",
            min_value=1,
            max_value=20,
            key="_page_threshold",
            on_change=_sync_threshold_from_page,
        )

        try:
            result = get_or_train_classification(clean_df)
        except ValueError as exc:
            st.error(str(exc))
            return

        st.caption(
            f"Trained with fixed random seed `{RANDOM_SEED}` | "
            f"Train split: **{result.train_size}** students | Test split: **{result.test_size}** students | "
            f"Features used: **{len(result.feature_names)}** ({result.timing})"
        )

        st.subheader("1. Algorithm Comparison (Test Set)")
        st.dataframe(result.comparison_df, use_container_width=True, hide_index=True)
        st.plotly_chart(
            plot_classification_comparison(result.comparison_df),
            use_container_width=True,
        )

        st.markdown("---")
        selected_algo = st.session_state["clf_algorithm"]
        st.subheader(f"2. Detailed Evaluation — {selected_algo}")

        row = result.comparison_df.loc[
            result.comparison_df["Model"] == selected_algo
        ].iloc[0]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Accuracy", f"{row['Accuracy']:.1%}")
        m2.metric("Precision (Needs review)", f"{row['Precision (Needs review)']:.1%}")
        m3.metric("Recall (Needs review)", f"{row['Recall (Needs review)']:.1%}")
        m4.metric("F1 Score (Needs review)", f"{row['F1 (Needs review)']:.1%}")

        st.plotly_chart(
            plot_confusion_matrix(result.confusion_matrices[selected_algo], selected_algo),
            use_container_width=True,
        )

        if selected_algo == "Decision Tree":
            _render_decision_tree_explainability(
                result.pipelines["Decision Tree"], "Decision Tree Classifier"
            )

        _render_model_export_controls(
            pipeline=result.pipelines[selected_algo],
            metadata={
                "mode": MODE_CLASSIFICATION,
                "algorithm": selected_algo,
                "timing": result.timing,
                "pass_threshold": result.pass_threshold,
                "features": result.feature_names,
                "random_seed": RANDOM_SEED,
            },
        )
    else:
        result_reg = get_or_train_regression(clean_df)
        st.caption(
            f"Trained with fixed random seed `{RANDOM_SEED}` | "
            f"Train split: **{result_reg.train_size}** students | Test split: **{result_reg.test_size}** students | "
            f"Features used: **{len(result_reg.feature_names)}** ({result_reg.timing})"
        )

        st.subheader("1. Regression Algorithm Comparison (Test Set)")
        st.dataframe(result_reg.comparison_df, use_container_width=True, hide_index=True)

        st.markdown("---")
        selected_algo = st.session_state["reg_algorithm"]
        st.subheader(f"2. Detailed Evaluation — {selected_algo}")

        row = result_reg.comparison_df.loc[
            result_reg.comparison_df["Model"] == selected_algo
        ].iloc[0]
        m1, m2, m3 = st.columns(3)
        m1.metric("Mean Absolute Error (MAE)", f"{row['MAE (grade points)']:.2f} pts")
        m2.metric("RMSE", f"{row['RMSE (grade points)']:.2f} pts")
        m3.metric("R² Score", f"{row['R²']:.3f}")

        st.plotly_chart(
            plot_predicted_vs_actual(
                result_reg.y_test,
                result_reg.test_predictions[selected_algo],
                selected_algo,
            ),
            use_container_width=True,
        )

        if selected_algo == "Decision Tree Regressor":
            _render_decision_tree_explainability(
                result_reg.pipelines["Decision Tree Regressor"],
                "Decision Tree Regressor",
            )

        _render_model_export_controls(
            pipeline=result_reg.pipelines[selected_algo],
            metadata={
                "mode": MODE_REGRESSION,
                "algorithm": selected_algo,
                "timing": result_reg.timing,
                "features": result_reg.feature_names,
                "random_seed": RANDOM_SEED,
            },
        )


def _render_decision_tree_explainability(pipeline: Any, title: str) -> None:
    """Render Decision Tree visual diagram, feature importances, and text rules."""
    st.markdown("---")
    st.subheader(f"3. Decision Tree Explainability — {title}")
    st.caption(
        "The Decision Tree splits on unscaled original values (such as G2 points, absences, or past failures) "
        "so faculty can inspect every rule directly."
    )

    rules_text, importances_df = extract_tree_rules_and_importances(pipeline)

    if not importances_df.empty:
        st.plotly_chart(
            plot_feature_importances(importances_df, title),
            use_container_width=True,
        )

    tab_diagram, tab_rules = st.tabs(["Tree Diagram", "Text Rule Summary"])
    with tab_diagram:
        fig = plot_decision_tree_figure(pipeline)
        st.pyplot(fig, use_container_width=True)
    with tab_rules:
        st.code(rules_text, language="text")


def _render_model_export_controls(pipeline: Any, metadata: dict[str, Any]) -> None:
    """Allow faculty/developers to download the trained scikit-learn Pipeline via Joblib."""
    st.markdown("---")
    bundle_bytes = export_model_bundle_bytes(pipeline, metadata)
    safe_name = (
        metadata["algorithm"].lower().replace(" ", "_").replace("(", "").replace(")", "")
    )
    st.download_button(
        label=f"Download Trained {metadata['algorithm']} Pipeline (.joblib)",
        data=bundle_bytes,
        file_name=f"{safe_name}_pipeline.joblib",
        mime="application/octet-stream",
    )


def render_student_review_screen(clean_df: pd.DataFrame, report: ValidationReport) -> None:
    """Screen 4: Interactive single-student prediction and faculty review explanation."""
    st.header("Individual Student Review")
    st.info(
        "**Faculty Judgment Reminder:** Any prediction shown here is an estimate based on historical "
        "patterns. Always consider the student's individual circumstances, coursework context, and "
        "conversations with the student before deciding on support steps."
    )

    if not report.is_valid:
        st.error("Resolve dataset validation errors on **2. Data** first.")
        return

    is_clf = st.session_state["prediction_mode"] == MODE_CLASSIFICATION
    timing = st.session_state["prediction_timing"]
    feature_names = get_feature_columns(timing)

    if is_clf:
        try:
            clf_res = get_or_train_classification(clean_df)
        except ValueError as exc:
            st.error(str(exc))
            return
        selected_model_name = st.session_state["clf_algorithm"]
        pipeline = clf_res.pipelines[selected_model_name]
    else:
        reg_res = get_or_train_regression(clean_df)
        selected_model_name = st.session_state["reg_algorithm"]
        pipeline = reg_res.pipelines[selected_model_name]

    st.caption(
        f"Active model: **{selected_model_name}** | Timing: **{timing}** ({len(feature_names)} input features)"
    )

    # Optional pre-fill from anonymized record so faculty can explore realistic examples quickly
    id_options = ["Custom entry (default values)"] + clean_df[DISPLAY_ID_COLUMN].tolist()
    selected_prefill = st.selectbox(
        "Pre-fill form from an anonymized record (or leave as custom entry):",
        options=id_options,
    )

    defaults: dict[str, Any] = {
        col: SCHEMA_BY_NAME[col].default_value for col in feature_names
    }
    if selected_prefill != "Custom entry (default values)":
        matched_row = clean_df.loc[clean_df[DISPLAY_ID_COLUMN] == selected_prefill].iloc[0]
        for col in feature_names:
            val = matched_row[col]
            if pd.notna(val):
                defaults[col] = (
                    int(val)
                    if SCHEMA_BY_NAME[col].kind == "numeric"
                    else str(val)
                )

    if st.session_state.get("_last_prefill") != selected_prefill:
        for col in feature_names:
            st.session_state[f"stu_in_{col}"] = defaults[col]
        st.session_state["_last_prefill"] = selected_prefill
        st.session_state["last_student_inputs"] = dict(defaults)

    with st.form("student_review_form"):
        st.subheader("Enter Student Information")

        # Key academic & engagement inputs first
        priority_cols = [
            col
            for col in [
                "G1",
                "G2",
                "studytime",
                "failures",
                "absences",
                "higher",
                "schoolsup",
                "famsup",
                "paid",
                "internet",
            ]
            if col in feature_names
        ]
        other_cols = [col for col in feature_names if col not in priority_cols]

        student_inputs: dict[str, Any] = {}
        st.markdown("**Key Academic & Support Indicators**")
        p_grid = st.columns(3)
        for idx, col in enumerate(priority_cols):
            with p_grid[idx % 3]:
                student_inputs[col] = _render_feature_input(col, defaults[col])

        with st.expander("Additional Background & Lifestyle Fields", expanded=False):
            o_grid = st.columns(3)
            for idx, col in enumerate(other_cols):
                with o_grid[idx % 3]:
                    student_inputs[col] = _render_feature_input(col, defaults[col])

        submitted = st.form_submit_button("Predict for Student Review", type="primary")

    if submitted or "last_student_inputs" not in st.session_state:
        st.session_state["last_student_inputs"] = student_inputs

    active_inputs = (
        student_inputs if submitted else st.session_state["last_student_inputs"]
    )
    # Ensure active_inputs has exact feature set if user switched timing
    if set(feature_names).issubset(active_inputs.keys()):
        pred_output = predict_single_student(pipeline, active_inputs, feature_names)

        st.markdown("---")
        st.subheader("Prediction Result")
        if is_clf:
            pred_label = str(pred_output["prediction"])
            probs = pred_output["probabilities"] or {}
            prob_review = probs.get(LABEL_NEEDS_REVIEW, 0.0)
            prob_pass = probs.get(LABEL_PASS, 0.0)

            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted Outcome", pred_label)
            r2.metric(f"Probability: {LABEL_PASS}", f"{prob_pass:.1%}")
            r3.metric(f"Probability: {LABEL_NEEDS_REVIEW}", f"{prob_review:.1%}")

            if pred_label == LABEL_NEEDS_REVIEW:
                st.warning(
                    f"The model flagged this profile as **{LABEL_NEEDS_REVIEW}** "
                    f"(estimated probability {prob_review:.1%}, threshold G3 ≥ {st.session_state['pass_threshold']}). "
                    "Consider an informal check-in or sharing tutoring/office-hour resources alongside your own academic judgment."
                )
            else:
                st.success(
                    f"The model predicts **{LABEL_PASS}** (estimated probability {prob_pass:.1%}, "
                    f"threshold G3 ≥ {st.session_state['pass_threshold']}). Continue regular check-ins and faculty observation."
                )
        else:
            pred_grade = float(pred_output["prediction"])
            clipped_grade = float(np.clip(pred_grade, 0.0, 20.0))
            threshold = st.session_state["pass_threshold"]
            r1, r2 = st.columns(2)
            r1.metric("Predicted Final Grade (G3)", f"{clipped_grade:.1f} / 20")
            r2.metric(
                "Relative to Pass Threshold",
                LABEL_PASS if clipped_grade >= threshold else LABEL_NEEDS_REVIEW,
            )
            if pred_grade != clipped_grade:
                st.caption(
                    f"Note: Raw linear model output was {pred_grade:.2f}; clipped to the 0–20 grading scale."
                )

        with st.expander("Input Values Used for This Prediction", expanded=True):
            used_df = pd.DataFrame(
                [
                    {
                        "Feature": k,
                        "Description": SCHEMA_BY_NAME[k].friendly_label,
                        "Value Used": v,
                    }
                    for k, v in pred_output["inputs_used"].items()
                ]
            )
            st.dataframe(used_df, use_container_width=True, hide_index=True)


def _render_feature_input(col_name: str, default_val: Any) -> Any:
    """Render an appropriate Streamlit input widget for a UCI column."""
    spec = SCHEMA_BY_NAME[col_name]
    label = f"{spec.friendly_label} (`{col_name}`)"
    widget_key = f"stu_in_{col_name}"
    if spec.kind == "numeric":
        val = int(default_val)
        min_v = int(spec.min_val or 0)
        max_v = int(spec.max_val or 100)
        val = max(min_v, min(max_v, val))
        if widget_key not in st.session_state:
            st.session_state[widget_key] = val
        return st.number_input(
            label,
            min_value=min_v,
            max_value=max_v,
            step=1,
            help=spec.description,
            key=widget_key,
        )
    options = list(spec.allowed_values or ())
    if widget_key not in st.session_state or st.session_state[widget_key] not in options:
        st.session_state[widget_key] = default_val if default_val in options else options[0]
    return st.selectbox(
        label,
        options=options,
        help=spec.description,
        key=widget_key,
    )


def render_class_dashboard_screen(
    clean_df: pd.DataFrame, report: ValidationReport
) -> None:
    """Screen 5: Class-level charts, filters, and anonymized student table."""
    st.header("Class Dashboard (Anonymized Records)")
    st.caption(
        "All records use anonymized IDs (e.g., STU-001). Real student names are never displayed."
    )

    if not report.is_valid:
        st.error("Resolve dataset validation issues on **2. Data** first.")
        return

    is_clf = st.session_state["prediction_mode"] == MODE_CLASSIFICATION
    timing = st.session_state["prediction_timing"]
    feature_names = get_feature_columns(timing)
    threshold = int(st.session_state["pass_threshold"])

    dash_df = clean_df.copy()
    if is_clf:
        try:
            clf_res = get_or_train_classification(clean_df)
        except ValueError as exc:
            st.error(str(exc))
            return
        algo_name = st.session_state["clf_algorithm"]
        pipe = clf_res.pipelines[algo_name]
        dash_df["Predicted Category"] = pipe.predict(dash_df[feature_names])
        if hasattr(pipe, "predict_proba"):
            classes = list(pipe.classes_)
            review_idx = classes.index(LABEL_NEEDS_REVIEW)
            dash_df["Needs Review Prob (%)"] = np.round(
                pipe.predict_proba(dash_df[feature_names])[:, review_idx] * 100, 1
            )
    else:
        reg_res = get_or_train_regression(clean_df)
        algo_name = st.session_state["reg_algorithm"]
        pipe = reg_res.pipelines[algo_name]
        preds = np.clip(pipe.predict(dash_df[feature_names]), 0.0, 20.0)
        dash_df["Predicted G3"] = np.round(preds, 1)
        dash_df["Predicted Category"] = derive_classification_target(
            pd.Series(preds, index=dash_df.index), threshold
        )

    st.subheader("Filter Class Records")
    f1, f2, f3, f4 = st.columns(4)
    with f1:
        cat_filter = st.multiselect(
            "Predicted Category",
            options=[LABEL_PASS, LABEL_NEEDS_REVIEW],
            default=[LABEL_PASS, LABEL_NEEDS_REVIEW],
        )
    with f2:
        study_filter = st.multiselect(
            "Weekly Study Time (1–4)",
            options=[1, 2, 3, 4],
            default=[1, 2, 3, 4],
        )
    with f3:
        max_abs = int(max(1, dash_df["absences"].max()))
        abs_range = st.slider(
            "Absences Range",
            min_value=0,
            max_value=max_abs,
            value=(0, max_abs),
        )
    with f4:
        school_opts = sorted(dash_df["school"].dropna().unique().tolist())
        school_filter = st.multiselect(
            "School",
            options=school_opts,
            default=school_opts,
        )

    filtered = dash_df[
        dash_df["Predicted Category"].isin(cat_filter)
        & dash_df["studytime"].isin(study_filter)
        & dash_df["absences"].between(abs_range[0], abs_range[1])
        & dash_df["school"].isin(school_filter)
    ].copy()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Filtered Students", len(filtered))
    k2.metric(
        f"Predicted {LABEL_NEEDS_REVIEW}",
        int((filtered["Predicted Category"] == LABEL_NEEDS_REVIEW).sum()),
    )
    k3.metric(
        "Average G3 (Actual)",
        f"{filtered['G3'].mean():.1f}" if len(filtered) else "N/A",
    )
    k4.metric(
        "Median Absences",
        f"{filtered['absences'].median():.0f}" if len(filtered) else "N/A",
    )

    if filtered.empty:
        st.warning("No records match the current filters.")
        return

    c_left, c_right = st.columns(2)
    with c_left:
        st.plotly_chart(
            plot_grade_distribution(filtered, threshold),
            use_container_width=True,
        )
    with c_right:
        st.plotly_chart(
            plot_category_breakdown(filtered),
            use_container_width=True,
        )

    c_left2, c_right2 = st.columns(2)
    with c_left2:
        st.plotly_chart(
            plot_absences_by_category(filtered),
            use_container_width=True,
        )
    with c_right2:
        st.plotly_chart(
            plot_studytime_by_category(filtered),
            use_container_width=True,
        )

    st.subheader("Anonymized Student Records")
    display_cols = [
        DISPLAY_ID_COLUMN,
        "school",
        "studytime",
        "failures",
        "absences",
        "schoolsup",
        "higher",
    ]
    if timing == TIMING_LATER and "G1" in filtered.columns and "G2" in filtered.columns:
        display_cols.extend(["G1", "G2"])
    display_cols.append("G3")
    if "Predicted G3" in filtered.columns:
        display_cols.append("Predicted G3")
    display_cols.append("Predicted Category")
    if "Needs Review Prob (%)" in filtered.columns:
        display_cols.append("Needs Review Prob (%)")

    st.dataframe(
        filtered[display_cols].reset_index(drop=True),
        use_container_width=True,
        hide_index=True,
    )


def render_about_screen() -> None:
    """Screen 6: Methodology, metrics explanation, dataset context, and responsible-use limitations."""
    st.header("About & Limitations")

    st.info(
        "**Educational Prototype:** This application is an educational prototype designed for "
        "faculty review and learning about responsible predictive analytics in higher/secondary education."
    )

    st.subheader("Dataset & Context")
    st.markdown(
        f"""
        - **Source:** [UCI Student Performance Dataset]({UCI_DATASET_PAGE_URL}) (`student-mat.csv`, Mathematics).
        - **Origin & Generalizability:** The UCI dataset was collected from **two secondary schools in Portugal**
          (*Gabriel Pereira* and *Mousinho da Silveira*) during 2005–2006. Patterns learned from those students
          may **not** represent students at another institution, grade level, country, or academic term.
        - **Sample Data:** When no external file is loaded, the dashboard uses a **fictional sample dataset**
          (`data/sample_students.csv`) structured to match the UCI columns.
        - **Features:** Includes demographic/context fields, study time, past failures, school/family support,
          absences, and optional earlier period grades (`G1`, `G2`). Grades (`G1`, `G2`, `G3`) are on a **0–20 scale**.
        """
    )

    st.subheader("Prediction Timing & Data Leakage")
    st.markdown(
        """
        - **Early-term prediction:** Excludes `G1` and `G2` so the model only uses information available at
          the start of a term.
        - **Later-term prediction:** Includes `G1` and `G2`, which are strongly correlated with `G3`, to help
          review mid-to-late-term progress.
        - **Leakage protection:** `G3` is never used as an input feature. All missing-value imputation,
          one-hot encoding, and numeric scaling are fitted exclusively on the training split inside a
          `scikit-learn` `Pipeline`.
        """
    )

    st.subheader("Algorithms & Evaluation Metrics")
    st.markdown(
        """
        - **Classification (`Pass` vs. `Needs review`):**
          - *Decision Tree:* Main explainable model producing human-readable split rules.
          - *K-Nearest Neighbors (KNN):* Compares a student to similar scaled student profiles.
          - *Naive Bayes:* Probabilistic classifier assuming feature independence.
          - *Support Vector Machine (SVM):* Margin-based classifier using scaled features.
          - *Metrics:* **Accuracy** (overall correctness), **Precision** (how often a `Needs review` flag is accurate),
            **Recall** (how many students needing support are caught), **F1 Score** (balance of precision and recall),
            and the **Confusion Matrix**.
        - **Regression (Numeric `G3`, 0–20):**
          - *Linear Regression* and *Decision Tree Regressor*.
          - *Metrics:* **MAE** (average absolute grade-point error) and **R²** (proportion of grade variance explained).
        """
    )

    st.subheader("Limitations & Responsible Use")
    st.warning(
        """
        - **Predictions may be inaccurate or biased:** Historical school records can reflect socioeconomic
          disparities, attendance disruptions, or unmeasured life circumstances.
        - **Never use predictions alone for high-impact decisions:** Do **not** use model outputs by
          themselves for grading, academic probation, discipline, admissions, or placement decisions.
        - **Human-in-the-loop review:** Treat `"Needs review"` as a gentle prompt for supportive advising
          or outreach, always paired with faculty judgment and direct student communication.
        """
    )


def main() -> None:
    st.set_page_config(
        page_title="Student Performance Prediction and Support Dashboard",
        page_icon="🎓",
        layout="wide",
    )
    init_session_state()
    render_sidebar()

    clean_df, report = get_validated_data()
    screen = st.session_state["active_screen"]

    if screen == SCREENS[0]:
        render_overview_screen(clean_df, report)
    elif screen == SCREENS[1]:
        render_data_screen(clean_df, report)
    elif screen == SCREENS[2]:
        render_model_screen(clean_df, report)
    elif screen == SCREENS[3]:
        render_student_review_screen(clean_df, report)
    elif screen == SCREENS[4]:
        render_class_dashboard_screen(clean_df, report)
    elif screen == SCREENS[5]:
        render_about_screen()


if __name__ == "__main__":
    main()
