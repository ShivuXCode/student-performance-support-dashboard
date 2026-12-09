# Student Performance Prediction and Support Dashboard

An educational, faculty-facing machine learning prototype built with **Streamlit**, **scikit-learn**, **pandas**, and **Plotly**. It uses historical student records formatted like the UCI Student Performance dataset (`student-mat.csv`) to help faculty review students who may benefit from additional support.

> **Important Responsible-Use Notice:** This application is an **educational prototype** for supportive faculty review. Model predictions are statistical estimates—not final judgments—and must **never** be used alone for grading, discipline, admissions, placement, or other high-impact decisions.

---

## Project Structure

```text
student-performance-dashboard/
├── app.py                   # Main Streamlit app with 6 screens
├── requirements.txt         # Python package dependencies
├── README.md                # Setup, dataset, ML, and responsible-use guide
├── data/
│   └── sample_students.csv  # Fictional 200-row sample dataset (offline-ready)
├── src/
│   ├── __init__.py
│   ├── config.py            # UCI schema, feature lists, constants, random seed
│   ├── data_loader.py       # CSV loading, template generation, validation & reporting
│   ├── modeling.py          # Leakage-safe scikit-learn Pipelines, metrics, Joblib export
│   └── charts.py            # Plotly & Matplotlib charts and Decision Tree diagrams
└── tests/
    └── test_pipeline.py     # Automated tests for validation, leakage rules, and Streamlit UI
```

---

## 1. How to Install Python and Create a Virtual Environment

1. Install **Python 3.10 or newer** from [python.org/downloads](https://www.python.org/downloads/) (on macOS, you can also use Homebrew: `brew install python`).
2. Verify Python is installed:
   ```bash
   python3 --version
   ```
3. Open a terminal in the project folder and create a virtual environment named `.venv`:
   ```bash
   python3 -m venv .venv
   ```
4. Activate the virtual environment:
   - **macOS / Linux:**
     ```bash
     source .venv/bin/activate
     ```
   - **Windows (PowerShell):**
     ```powershell
     .venv\Scripts\Activate.ps1
     ```

---

## 2. How to Install Project Dependencies

With your virtual environment activated, install the packages listed in `requirements.txt`:

```bash
pip install -r requirements.txt
```

This installs Streamlit, pandas, NumPy, scikit-learn, Plotly, Matplotlib, Joblib, and pytest. Once installed, the core application runs **completely offline** using the included fictional sample dataset (`data/sample_students.csv`) or any local CSV—no API key or paid service is required.

---

## 3. How to Run the App

Start the Streamlit web server from the project root:

```bash
streamlit run app.py
```

Your browser will open automatically (typically at `http://localhost:8501`).

---

## 4. How to Obtain and Load the UCI Dataset

The application is designed for the **UCI Student Performance dataset** (Cortez & Silva, 2008):
- Dataset page: <https://archive.ics.uci.edu/dataset/320/student%2Bperformance>

You can load data in three ways on the **2. Data** screen:

1. **Fictional Sample Dataset (default, offline):** Click **Load Fictional Sample Dataset** (or use it immediately on startup). This loads `data/sample_students.csv`, a fictional 200-record dataset structured like `student-mat.csv`.
2. **UCI Mathematics Dataset (`student-mat.csv`):**
   - Download the archive from the UCI link above, extract `student-mat.csv`, and either:
     - Upload `student-mat.csv` directly via the CSV uploader on **2. Data**, **or**
     - Place `student-mat.csv` inside the `data/` folder (`data/student-mat.csv`) and click **Load Local UCI student-mat.csv**.
   - If you are online, you can also click **Download & Load UCI student-mat.csv** inside the app.
3. **Custom Compatible CSV:** Upload your own CSV (comma- or semicolon-delimited). You can click **Download CSV Template** on **2. Data** to get a properly formatted template with example rows.

---

## 5. CSV Format and Required Columns

The app accepts comma-separated (`,`) or semicolon-separated (`;`, standard in UCI `student-mat.csv`) CSV files containing the UCI schema:

- **Target column (required):**
  - `G3` — Final grade (`0` to `20`). Never used as an input feature.
- **Earlier-period grades (required for Later-term mode; excluded in Early-term mode):**
  - `G1` — First-period grade (`0` to `20`)
  - `G2` — Second-period grade (`0` to `20`)
- **30 student context, study, and attendance features (required):**
  - `school` (`GP`, `MS`), `sex` (`F`, `M`), `age` (`15–22`), `address` (`U`, `R`), `famsize` (`LE3`, `GT3`), `Pstatus` (`T`, `A`), `Medu` (`0–4`), `Fedu` (`0–4`), `Mjob` (`teacher`, `health`, `services`, `at_home`, `other`), `Fjob` (`teacher`, `health`, `services`, `at_home`, `other`), `reason` (`home`, `reputation`, `course`, `other`), `guardian` (`mother`, `father`, `other`), `traveltime` (`1–4`), `studytime` (`1–4`), `failures` (`0–4`), `schoolsup` (`yes`, `no`), `famsup` (`yes`, `no`), `paid` (`yes`, `no`), `activities` (`yes`, `no`), `nursery` (`yes`, `no`), `higher` (`yes`, `no`), `internet` (`yes`, `no`), `romantic` (`yes`, `no`), `famrel` (`1–5`), `freetime` (`1–5`), `goout` (`1–5`), `Dalc` (`1–5`), `Walc` (`1–5`), `health` (`1–5`), `absences` (`0–93`).
- **Optional display column:** `student_id` (used only for anonymized display; never passed into ML models). Unsupported extra columns are flagged in the Data Quality report and safely ignored.

---

## 6. How Classification and Regression Work

The dashboard supports two prediction modes:

1. **Classification (`Pass` vs. `Needs review`):**
   - Converts the numeric target `G3` into two neutral categories using a configurable Pass threshold (default: **`G3 >= 10`** is labeled **Pass**; **`G3 < 10`** is labeled **Needs review**).
   - Evaluates models on the held-out test split using **Accuracy**, **Precision**, **Recall**, **F1 Score** (focused on catching `Needs review` cases), and a **Confusion Matrix**.
   - Displays class probabilities on the **Student review** screen when supported by the model.
2. **Regression (Numeric `G3` Grade, `0–20`):**
   - Predicts the continuous final grade `G3` directly on the `0–20` scale.
   - Evaluates models on the held-out test split using **MAE** (Mean Absolute Error in grade points), **RMSE**, and **R²** (explained variance), alongside a **Predicted vs. Actual** scatter plot.

---

## 7. How the Algorithms Are Trained and Compared

- **Reproducible Train/Test Split:** Data is split 80% training / 20% testing using a fixed random seed (`RANDOM_SEED = 42`, stratified for classification).
- **Leakage-Safe Preprocessing Pipelines:** Every model is wrapped in a `scikit-learn` `Pipeline` containing a `ColumnTransformer`:
  - **Numeric columns:** Median imputation (`SimpleImputer`), plus `StandardScaler` for distance/margin/linear models (`KNN`, `SVM`, `Naive Bayes`, `Linear Regression`). Decision Trees keep numeric values unscaled so split rules stay readable in original units (e.g., `absences <= 7.5`).
  - **Categorical columns:** Most-frequent imputation + `OneHotEncoder(handle_unknown="ignore")`.
  - All transformers are fitted **only on the training split** (`X_train`) before evaluating on `X_test`.
- **Algorithms Compared:**
  - *Classification:* **Decision Tree** (main explainable model with visual diagram & text rules), **K-Nearest Neighbors (KNN)**, **Naive Bayes (`GaussianNB`)**, and **Support Vector Machine (SVM)** (`probability=True`).
  - *Regression:* **Linear Regression** and **Decision Tree Regressor**.

Trained pipelines can also be exported as `.joblib` bundles directly from the **3. Model** screen.

---

## 8. Why `G1` and `G2` Are Excluded for Early-Term Predictions

`G1` and `G2` are earlier-period grades that are strongly correlated with the final grade `G3`.
- In **Later-term prediction**, `G1` and `G2` are already known and are included as features for mid/late-term review.
- In **Early-term prediction**, `G1` and `G2` **would not exist yet** at the start of a term. Including them during early-term modeling would cause **data leakage**—making test accuracy look artificially high while failing in real early-term use. Selecting **Early-term prediction** automatically removes `G1` and `G2` from the feature pipeline.

---

## 9. Limitations and Responsible Use

- **Geographic & Institutional Scope:** The UCI dataset comes from **two secondary schools in Portugal** (2005–2006). Student populations, grading scales, and curricula elsewhere may differ substantially.
- **Potential Bias & Error:** Historical grades and attendance data can reflect socioeconomic barriers, health events, or systemic inequities rather than a student's academic ability.
- **No Automated High-Impact Decisions:** Never use this tool alone for grading, course placement, academic probation, discipline, or admissions.
- **Educational Prototype:** Use `"Needs review"` strictly as an advisory prompt for supportive outreach, mentoring, and faculty judgment.

---

## Running Automated Tests

To verify CSV validation, early/later-term leakage protection, ML pipelines, and all 6 Streamlit screens:

```bash
pytest -v
```
