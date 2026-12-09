"""Dataset loading, CSV template generation, UCI schema validation, and reporting."""

from __future__ import annotations

import io
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import IO, Any

import numpy as np
import pandas as pd
import requests

from src.config import (
    ALL_UCI_COLUMNS,
    DISPLAY_ID_COLUMN,
    EARLY_TERM_FEATURES,
    GRADE_PERIOD_COLUMNS,
    LATER_TERM_FEATURES,
    SCHEMA_BY_NAME,
    TARGET_COLUMN,
    TIMING_LATER,
    UCI_LOCAL_DATA_PATH,
    UCI_SCHEMA,
    UCI_ZIP_DOWNLOAD_URL,
)


@dataclass
class ValidationReport:
    """Structured report describing CSV compatibility, missingness, and invalid values."""

    is_valid: bool
    total_rows: int
    usable_rows: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    missing_required_columns: list[str] = field(default_factory=list)
    unsupported_columns: list[str] = field(default_factory=list)
    missing_summary: pd.DataFrame = field(default_factory=pd.DataFrame)
    invalid_summary: pd.DataFrame = field(default_factory=pd.DataFrame)


def read_csv_flexible(source: Path | str | IO[bytes] | bytes) -> pd.DataFrame:
    """Read a comma- or semicolon-delimited CSV file into a DataFrame.

    The official UCI ``student-mat.csv`` uses ``;`` as its separator, while
    most spreadsheet exports and our sample dataset use ``,``.
    """
    if isinstance(source, (Path, str)):
        raw_bytes = Path(source).read_bytes()
    elif isinstance(source, bytes):
        raw_bytes = source
    else:
        pos = source.tell() if hasattr(source, "tell") else None
        raw_bytes = source.read()
        if pos is not None and hasattr(source, "seek"):
            source.seek(pos)

    text = raw_bytes.decode("utf-8-sig", errors="replace")
    first_line = text.splitlines()[0] if text.splitlines() else ""
    sep = ";" if first_line.count(";") > first_line.count(",") else ","
    df = pd.read_csv(io.StringIO(text), sep=sep)
    df.columns = [str(col).strip() for col in df.columns]
    return df


def validate_and_prepare_dataframe(
    raw_df: pd.DataFrame,
    timing: str,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate an uploaded or loaded DataFrame against the UCI schema.

    Returns ``(clean_df, report)``. ``clean_df`` includes an anonymized
    ``student_id`` display column (never used as an ML feature) and clean typed
    UCI columns ready for preprocessing pipelines.
    """
    total_rows = len(raw_df)
    errors: list[str] = []
    warnings: list[str] = []

    if total_rows == 0:
        report = ValidationReport(
            is_valid=False,
            total_rows=0,
            usable_rows=0,
            errors=["The uploaded CSV file contains 0 rows."],
        )
        return raw_df.copy(), report

    df = raw_df.copy()

    # Check required columns for the selected timing mode
    required_features = (
        LATER_TERM_FEATURES if timing == TIMING_LATER else EARLY_TERM_FEATURES
    )
    required_cols = list(required_features) + [TARGET_COLUMN]
    present_cols = set(df.columns)

    missing_required = [col for col in required_cols if col not in present_cols]
    recognized_cols = set(ALL_UCI_COLUMNS) | {DISPLAY_ID_COLUMN, "id"}
    unsupported_cols = [col for col in df.columns if col not in recognized_cols]

    if missing_required:
        errors.append(
            "Missing required UCI columns: "
            + ", ".join(missing_required)
            + ". Download the CSV template on the Data page to see the expected format."
        )

    if unsupported_cols:
        warnings.append(
            "Unsupported extra columns were found and will be ignored by the models: "
            + ", ".join(unsupported_cols)
        )

    if missing_required:
        report = ValidationReport(
            is_valid=False,
            total_rows=total_rows,
            usable_rows=0,
            errors=errors,
            warnings=warnings,
            missing_required_columns=missing_required,
            unsupported_columns=unsupported_cols,
        )
        return df, report

    # Build anonymized display IDs (never used as ML features)
    if DISPLAY_ID_COLUMN in df.columns:
        ids = df[DISPLAY_ID_COLUMN].astype(str).str.strip()
    elif "id" in df.columns:
        ids = df["id"].astype(str).str.strip()
    else:
        ids = pd.Series(
            [f"STU-{idx + 1:03d}" for idx in range(total_rows)], index=df.index
        )

    # Keep only recognized UCI columns that exist in df
    uci_cols_present = [col for col in ALL_UCI_COLUMNS if col in df.columns]
    clean_df = df[uci_cols_present].copy()

    missing_records: list[dict[str, Any]] = []
    invalid_records: list[dict[str, Any]] = []

    for col_name in uci_cols_present:
        spec = SCHEMA_BY_NAME[col_name]
        series = clean_df[col_name]
        raw_missing_mask = series.isna() | (series.astype(str).str.strip() == "")

        if spec.kind == "numeric":
            numeric_series = pd.to_numeric(series, errors="coerce")
            unparseable_mask = numeric_series.isna() & ~raw_missing_mask
            if unparseable_mask.any():
                samples = series[unparseable_mask].astype(str).unique()[:4].tolist()
                invalid_records.append(
                    {
                        "Column": col_name,
                        "Issue": "Non-numeric value",
                        "Count": int(unparseable_mask.sum()),
                        "Examples": ", ".join(samples),
                    }
                )

            if spec.min_val is not None and spec.max_val is not None:
                out_of_range_mask = (
                    (numeric_series < spec.min_val) | (numeric_series > spec.max_val)
                ).fillna(False)
                if out_of_range_mask.any():
                    samples = (
                        numeric_series[out_of_range_mask].astype(str).unique()[:4].tolist()
                    )
                    invalid_records.append(
                        {
                            "Column": col_name,
                            "Issue": f"Outside valid range [{spec.min_val}, {spec.max_val}]",
                            "Count": int(out_of_range_mask.sum()),
                            "Examples": ", ".join(samples),
                        }
                    )
                    # Treat out-of-range features as missing so pipelines can impute
                    # (and out-of-range targets will be excluded below).
                    numeric_series = numeric_series.mask(out_of_range_mask, np.nan)

            clean_df[col_name] = numeric_series
        else:
            # Categorical normalization (strip whitespace, preserve exact UCI casing where matched)
            str_series = series.where(~raw_missing_mask, other=np.nan)
            str_series = str_series.apply(
                lambda v: str(v).strip() if pd.notna(v) else np.nan
            )
            if spec.allowed_values:
                lower_map = {val.lower(): val for val in spec.allowed_values}
                str_series = str_series.apply(
                    lambda v: lower_map.get(v.lower(), v) if pd.notna(v) else np.nan
                )
                invalid_cat_mask = str_series.notna() & ~str_series.isin(
                    spec.allowed_values
                )
                if invalid_cat_mask.any():
                    samples = str_series[invalid_cat_mask].unique()[:4].tolist()
                    invalid_records.append(
                        {
                            "Column": col_name,
                            "Issue": f"Unexpected category (expected {', '.join(spec.allowed_values)})",
                            "Count": int(invalid_cat_mask.sum()),
                            "Examples": ", ".join(samples),
                        }
                    )
            clean_df[col_name] = str_series

        total_missing = int(clean_df[col_name].isna().sum())
        if total_missing > 0:
            missing_records.append(
                {
                    "Column": col_name,
                    "Missing Count": total_missing,
                    "Missing (%)": round((total_missing / total_rows) * 100, 1),
                }
            )

    # Insert anonymized student_id at front for display/dashboard use only
    clean_df.insert(0, DISPLAY_ID_COLUMN, ids.values)

    # Rows without a valid target G3 cannot be used to train/evaluate supervised models
    invalid_target_mask = clean_df[TARGET_COLUMN].isna()
    dropped_target_count = int(invalid_target_mask.sum())
    if dropped_target_count > 0:
        warnings.append(
            f"{dropped_target_count} row(s) had missing or invalid '{TARGET_COLUMN}' values "
            "and were excluded from model training and evaluation."
        )
        clean_df = clean_df.loc[~invalid_target_mask].reset_index(drop=True)

    # Check if early-grade columns are missing when in early-term mode (informational)
    missing_early_grades = [
        col for col in GRADE_PERIOD_COLUMNS if col not in clean_df.columns
    ]
    if missing_early_grades and timing != TIMING_LATER:
        warnings.append(
            f"Note: {', '.join(missing_early_grades)} not present in CSV (allowed in Early-term mode)."
        )

    usable_rows = len(clean_df)
    if usable_rows < 15:
        errors.append(
            f"Only {usable_rows} usable row(s) remain after validation. "
            "At least 15 valid records are required for train/test evaluation."
        )

    if missing_records:
        total_missing_cells = sum(item["Missing Count"] for item in missing_records)
        warnings.append(
            f"Detected {total_missing_cells} missing feature cell(s) across "
            f"{len(missing_records)} column(s). Missing feature values are imputed inside the ML pipeline."
        )

    if invalid_records:
        warnings.append(
            f"Detected invalid values in {len(invalid_records)} check(s). "
            "See the Data Quality report below for details."
        )

    missing_summary = (
        pd.DataFrame(missing_records)
        if missing_records
        else pd.DataFrame(columns=["Column", "Missing Count", "Missing (%)"])
    )
    invalid_summary = (
        pd.DataFrame(invalid_records)
        if invalid_records
        else pd.DataFrame(columns=["Column", "Issue", "Count", "Examples"])
    )

    report = ValidationReport(
        is_valid=len(errors) == 0,
        total_rows=total_rows,
        usable_rows=usable_rows,
        errors=errors,
        warnings=warnings,
        missing_required_columns=missing_required,
        unsupported_columns=unsupported_cols,
        missing_summary=missing_summary,
        invalid_summary=invalid_summary,
    )
    return clean_df, report


def get_schema_reference_df() -> pd.DataFrame:
    """Return a faculty-friendly reference table of all UCI columns and valid values."""
    rows = []
    for col in UCI_SCHEMA:
        if col.kind == "numeric":
            valid = f"Integer {col.min_val} to {col.max_val}"
        else:
            valid = ", ".join(col.allowed_values or ())
        role_label = {
            "feature": "Input feature (All modes)",
            "early_grade": "Input feature (Later-term only)",
            "target": "Prediction target (Never an input)",
        }[col.role]
        rows.append(
            {
                "Column": col.name,
                "Type": col.kind.capitalize(),
                "Role": role_label,
                "Valid Values": valid,
                "Description": col.description,
            }
        )
    return pd.DataFrame(rows)


def generate_csv_template(include_examples: bool = True) -> bytes:
    """Generate a downloadable CSV template compatible with the UCI schema."""
    columns = [col.name for col in UCI_SCHEMA]
    if not include_examples:
        df = pd.DataFrame(columns=columns)
    else:
        example_1 = {col.name: col.default_value for col in UCI_SCHEMA}
        example_2 = {col.name: col.default_value for col in UCI_SCHEMA}
        example_2.update(
            {
                "school": "MS",
                "sex": "M",
                "age": 18,
                "studytime": 1,
                "failures": 2,
                "absences": 14,
                "G1": 8,
                "G2": 7,
                "G3": 7,
            }
        )
        df = pd.DataFrame([example_1, example_2], columns=columns)
    return df.to_csv(index=False).encode("utf-8")


def download_uci_student_mat(
    dest_path: Path = UCI_LOCAL_DATA_PATH,
    timeout_seconds: int = 20,
) -> tuple[bool, str]:
    """Download and extract UCI ``student-mat.csv`` when explicitly requested by user."""
    try:
        response = requests.get(UCI_ZIP_DOWNLOAD_URL, timeout=timeout_seconds)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as outer_zip:
            target_member = next(
                (
                    name
                    for name in outer_zip.namelist()
                    if name.endswith("student-mat.csv")
                ),
                None,
            )
            if target_member is not None:
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                dest_path.write_bytes(outer_zip.read(target_member))
                return True, f"Downloaded UCI student-mat.csv to {dest_path.name}."

            # UCI wraps student.zip inside student+performance.zip
            inner_zip_name = next(
                (name for name in outer_zip.namelist() if name.endswith(".zip")),
                None,
            )
            if inner_zip_name is not None:
                with zipfile.ZipFile(io.BytesIO(outer_zip.read(inner_zip_name))) as inner_zip:
                    inner_member = next(
                        (
                            name
                            for name in inner_zip.namelist()
                            if name.endswith("student-mat.csv")
                        ),
                        None,
                    )
                    if inner_member is not None:
                        dest_path.parent.mkdir(parents=True, exist_ok=True)
                        dest_path.write_bytes(inner_zip.read(inner_member))
                        return True, f"Downloaded UCI student-mat.csv to {dest_path.name}."

        return False, "Could not locate student-mat.csv inside the downloaded UCI archive."
    except Exception as exc:
        return (
            False,
            "Unable to download the UCI dataset automatically "
            f"({exc}). You can download student-mat.csv manually and upload it or place it in data/student-mat.csv.",
        )
