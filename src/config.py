"""Configuration, UCI schema definitions, and beginner-friendly metadata."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

# Fixed random seed for reproducible train/test splits and model training
RANDOM_SEED: int = 42
TEST_SIZE: float = 0.2

# Paths
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
DATA_DIR: Path = PROJECT_ROOT / "data"
MODELS_DIR: Path = PROJECT_ROOT / "models"
SAMPLE_DATA_PATH: Path = DATA_DIR / "sample_students.csv"
UCI_LOCAL_DATA_PATH: Path = DATA_DIR / "student-mat.csv"

# Official UCI Student Performance dataset references
UCI_DATASET_PAGE_URL: str = "https://archive.ics.uci.edu/dataset/320/student%2Bperformance"
UCI_ZIP_DOWNLOAD_URL: str = (
    "https://archive.ics.uci.edu/static/public/320/student+performance.zip"
)

# Target and prediction labels (neutral, non-stigmatizing wording)
TARGET_COLUMN: str = "G3"
GRADE_PERIOD_COLUMNS: tuple[str, str] = ("G1", "G2")
DISPLAY_ID_COLUMN: str = "student_id"
DEFAULT_PASS_THRESHOLD: int = 10

LABEL_PASS: str = "Pass"
LABEL_NEEDS_REVIEW: str = "Needs review"

# Prediction modes and timing options
MODE_CLASSIFICATION: str = "Classification (Pass / Needs review)"
MODE_REGRESSION: str = "Regression (Numeric G3 grade, 0–20)"

TIMING_EARLY: str = "Early-term prediction (exclude G1 and G2)"
TIMING_LATER: str = "Later-term prediction (include G1 and G2)"

# Model identifiers
CLF_MODELS: tuple[str, ...] = (
    "Decision Tree",
    "K-Nearest Neighbors (KNN)",
    "Naive Bayes",
    "Support Vector Machine (SVM)",
)

REG_MODELS: tuple[str, ...] = (
    "Linear Regression",
    "Decision Tree Regressor",
)


@dataclass(frozen=True)
class ColumnSpec:
    """Schema specification for one UCI Student Performance column."""

    name: str
    kind: Literal["numeric", "categorical"]
    description: str
    role: Literal["feature", "early_grade", "target"]
    min_val: int | None = None
    max_val: int | None = None
    allowed_values: tuple[str, ...] | None = None
    default_value: int | str = 0
    friendly_label: str = ""


UCI_SCHEMA: tuple[ColumnSpec, ...] = (
    ColumnSpec(
        name="school",
        kind="categorical",
        description="Student's school ('GP' = Gabriel Pereira, 'MS' = Mousinho da Silveira)",
        role="feature",
        allowed_values=("GP", "MS"),
        default_value="GP",
        friendly_label="School",
    ),
    ColumnSpec(
        name="sex",
        kind="categorical",
        description="Student's recorded sex ('F' = female, 'M' = male)",
        role="feature",
        allowed_values=("F", "M"),
        default_value="F",
        friendly_label="Sex",
    ),
    ColumnSpec(
        name="age",
        kind="numeric",
        description="Student's age in years (15 to 22)",
        role="feature",
        min_val=15,
        max_val=22,
        default_value=17,
        friendly_label="Age",
    ),
    ColumnSpec(
        name="address",
        kind="categorical",
        description="Home address type ('U' = urban, 'R' = rural)",
        role="feature",
        allowed_values=("U", "R"),
        default_value="U",
        friendly_label="Address type",
    ),
    ColumnSpec(
        name="famsize",
        kind="categorical",
        description="Family size ('LE3' = 3 or fewer, 'GT3' = more than 3)",
        role="feature",
        allowed_values=("LE3", "GT3"),
        default_value="GT3",
        friendly_label="Family size",
    ),
    ColumnSpec(
        name="Pstatus",
        kind="categorical",
        description="Parents' cohabitation status ('T' = living together, 'A' = apart)",
        role="feature",
        allowed_values=("T", "A"),
        default_value="T",
        friendly_label="Parent cohabitation status",
    ),
    ColumnSpec(
        name="Medu",
        kind="numeric",
        description="Mother's education (0 = none, 1 = primary, 2 = 5th–9th, 3 = secondary, 4 = higher)",
        role="feature",
        min_val=0,
        max_val=4,
        default_value=2,
        friendly_label="Mother's education (0–4)",
    ),
    ColumnSpec(
        name="Fedu",
        kind="numeric",
        description="Father's education (0 = none, 1 = primary, 2 = 5th–9th, 3 = secondary, 4 = higher)",
        role="feature",
        min_val=0,
        max_val=4,
        default_value=2,
        friendly_label="Father's education (0–4)",
    ),
    ColumnSpec(
        name="Mjob",
        kind="categorical",
        description="Mother's occupation ('teacher', 'health', 'services', 'at_home', 'other')",
        role="feature",
        allowed_values=("teacher", "health", "services", "at_home", "other"),
        default_value="other",
        friendly_label="Mother's job",
    ),
    ColumnSpec(
        name="Fjob",
        kind="categorical",
        description="Father's occupation ('teacher', 'health', 'services', 'at_home', 'other')",
        role="feature",
        allowed_values=("teacher", "health", "services", "at_home", "other"),
        default_value="other",
        friendly_label="Father's job",
    ),
    ColumnSpec(
        name="reason",
        kind="categorical",
        description="Reason for choosing this school ('home', 'reputation', 'course', 'other')",
        role="feature",
        allowed_values=("home", "reputation", "course", "other"),
        default_value="course",
        friendly_label="Reason for choosing school",
    ),
    ColumnSpec(
        name="guardian",
        kind="categorical",
        description="Student's primary guardian ('mother', 'father', 'other')",
        role="feature",
        allowed_values=("mother", "father", "other"),
        default_value="mother",
        friendly_label="Primary guardian",
    ),
    ColumnSpec(
        name="traveltime",
        kind="numeric",
        description="Home-to-school travel time (1 = <15m, 2 = 15–30m, 3 = 30–60m, 4 = >1h)",
        role="feature",
        min_val=1,
        max_val=4,
        default_value=1,
        friendly_label="Travel time (1–4)",
    ),
    ColumnSpec(
        name="studytime",
        kind="numeric",
        description="Weekly study time (1 = <2h, 2 = 2–5h, 3 = 5–10h, 4 = >10h)",
        role="feature",
        min_val=1,
        max_val=4,
        default_value=2,
        friendly_label="Weekly study time (1–4)",
    ),
    ColumnSpec(
        name="failures",
        kind="numeric",
        description="Number of past class failures (0 to 4)",
        role="feature",
        min_val=0,
        max_val=4,
        default_value=0,
        friendly_label="Past class failures (0–4)",
    ),
    ColumnSpec(
        name="schoolsup",
        kind="categorical",
        description="Extra educational support from school ('yes' or 'no')",
        role="feature",
        allowed_values=("yes", "no"),
        default_value="no",
        friendly_label="Extra school support",
    ),
    ColumnSpec(
        name="famsup",
        kind="categorical",
        description="Family educational support ('yes' or 'no')",
        role="feature",
        allowed_values=("yes", "no"),
        default_value="yes",
        friendly_label="Family educational support",
    ),
    ColumnSpec(
        name="paid",
        kind="categorical",
        description="Extra paid classes within Mathematics ('yes' or 'no')",
        role="feature",
        allowed_values=("yes", "no"),
        default_value="no",
        friendly_label="Extra paid classes",
    ),
    ColumnSpec(
        name="activities",
        kind="categorical",
        description="Extra-curricular activities ('yes' or 'no')",
        role="feature",
        allowed_values=("yes", "no"),
        default_value="yes",
        friendly_label="Extracurricular activities",
    ),
    ColumnSpec(
        name="nursery",
        kind="categorical",
        description="Attended nursery school ('yes' or 'no')",
        role="feature",
        allowed_values=("yes", "no"),
        default_value="yes",
        friendly_label="Attended nursery school",
    ),
    ColumnSpec(
        name="higher",
        kind="categorical",
        description="Plans to pursue higher education ('yes' or 'no')",
        role="feature",
        allowed_values=("yes", "no"),
        default_value="yes",
        friendly_label="Plans higher education",
    ),
    ColumnSpec(
        name="internet",
        kind="categorical",
        description="Internet access at home ('yes' or 'no')",
        role="feature",
        allowed_values=("yes", "no"),
        default_value="yes",
        friendly_label="Home internet access",
    ),
    ColumnSpec(
        name="romantic",
        kind="categorical",
        description="In a romantic relationship ('yes' or 'no')",
        role="feature",
        allowed_values=("yes", "no"),
        default_value="no",
        friendly_label="Romantic relationship",
    ),
    ColumnSpec(
        name="famrel",
        kind="numeric",
        description="Quality of family relationships (1 = very bad to 5 = excellent)",
        role="feature",
        min_val=1,
        max_val=5,
        default_value=4,
        friendly_label="Family relationship quality (1–5)",
    ),
    ColumnSpec(
        name="freetime",
        kind="numeric",
        description="Free time after school (1 = very low to 5 = very high)",
        role="feature",
        min_val=1,
        max_val=5,
        default_value=3,
        friendly_label="Free time after school (1–5)",
    ),
    ColumnSpec(
        name="goout",
        kind="numeric",
        description="Going out with friends (1 = very low to 5 = very high)",
        role="feature",
        min_val=1,
        max_val=5,
        default_value=3,
        friendly_label="Going out with friends (1–5)",
    ),
    ColumnSpec(
        name="Dalc",
        kind="numeric",
        description="Workday alcohol consumption (1 = very low to 5 = very high)",
        role="feature",
        min_val=1,
        max_val=5,
        default_value=1,
        friendly_label="Workday alcohol use (1–5)",
    ),
    ColumnSpec(
        name="Walc",
        kind="numeric",
        description="Weekend alcohol consumption (1 = very low to 5 = very high)",
        role="feature",
        min_val=1,
        max_val=5,
        default_value=2,
        friendly_label="Weekend alcohol use (1–5)",
    ),
    ColumnSpec(
        name="health",
        kind="numeric",
        description="Current health status (1 = very bad to 5 = very high)",
        role="feature",
        min_val=1,
        max_val=5,
        default_value=4,
        friendly_label="Health status (1–5)",
    ),
    ColumnSpec(
        name="absences",
        kind="numeric",
        description="Number of school absences (0 to 93)",
        role="feature",
        min_val=0,
        max_val=93,
        default_value=4,
        friendly_label="School absences (0–93)",
    ),
    ColumnSpec(
        name="G1",
        kind="numeric",
        description="First period grade (0 to 20) — excluded in early-term prediction",
        role="early_grade",
        min_val=0,
        max_val=20,
        default_value=11,
        friendly_label="Period 1 grade G1 (0–20)",
    ),
    ColumnSpec(
        name="G2",
        kind="numeric",
        description="Second period grade (0 to 20) — excluded in early-term prediction",
        role="early_grade",
        min_val=0,
        max_val=20,
        default_value=11,
        friendly_label="Period 2 grade G2 (0–20)",
    ),
    ColumnSpec(
        name="G3",
        kind="numeric",
        description="Final grade prediction target (0 to 20) — never used as an input feature",
        role="target",
        min_val=0,
        max_val=20,
        default_value=11,
        friendly_label="Final grade G3 (0–20)",
    ),
)

SCHEMA_BY_NAME: dict[str, ColumnSpec] = {col.name: col for col in UCI_SCHEMA}
ALL_UCI_COLUMNS: list[str] = [col.name for col in UCI_SCHEMA]
EARLY_TERM_FEATURES: list[str] = [
    col.name for col in UCI_SCHEMA if col.role == "feature"
]
LATER_TERM_FEATURES: list[str] = [
    col.name for col in UCI_SCHEMA if col.role in ("feature", "early_grade")
]

STUDYTIME_LABELS: dict[int, str] = {
    1: "1 (<2 hrs/wk)",
    2: "2 (2–5 hrs/wk)",
    3: "3 (5–10 hrs/wk)",
    4: "4 (>10 hrs/wk)",
}


def get_feature_columns(timing: str) -> list[str]:
    """Return the exact input feature list for the selected prediction timing."""
    if timing == TIMING_LATER:
        return list(LATER_TERM_FEATURES)
    return list(EARLY_TERM_FEATURES)


def split_feature_types(feature_names: list[str]) -> tuple[list[str], list[str]]:
    """Split a feature list into (numeric_features, categorical_features)."""
    numeric = [
        name for name in feature_names if SCHEMA_BY_NAME[name].kind == "numeric"
    ]
    categorical = [
        name for name in feature_names if SCHEMA_BY_NAME[name].kind == "categorical"
    ]
    return numeric, categorical
