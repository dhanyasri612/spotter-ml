# Freight Rate Prediction Challenge

See `Freight_Rate_ML_Assessment.pdf` for the assessment instructions.

## 1. Project Overview

This project develops a machine learning regression pipeline to predict freight load rates using historical shipment data.

The objective is to train a model using historical load information, evaluate its performance using chronological validation, and generate predictions for the supplied validation and December datasets.

**Final selected approach:** CatBoost Regressor with a `log1p` target transformation.

### Key Results

| Item | Result |
|---|---:|
| Training records | 48,000 |
| Validation records | 12,000 |
| December prediction records | 31 |
| Features used | 9 |
| Final estimator | CatBoost Regressor |
| Target transformation | `log1p` |
| Model iterations | 500 |
| Official scorer | Passed |

## 2. Solution Methodology

The solution follows a structured machine learning workflow:

1. **Data exploration:** Inspect the datasets, understand feature distributions, identify missing values and examine the target variable.
2. **Data quality analysis:** Investigate missing values and negative weight observations.
3. **Feature engineering:** Prepare numerical, categorical and date-derived features.
4. **Baseline modelling:** Establish baseline performance using Linear Regression, Random Forest and ExtraTrees.
5. **Target transformation:** Experiment with logarithmic target transformation to improve regression performance.
6. **Boosting model comparison:** Compare CatBoost and HistGradientBoosting models.
7. **Chronological stability testing:** Evaluate model performance across different time-based training and evaluation windows.
8. **Final model training:** Train the selected CatBoost pipeline using all 48,000 training records.
9. **Prediction generation:** Generate validation and December predictions.
10. **Official verification:** Run the supplied scoring script to validate the prediction files and generate the December chart.

### Final Features

The final model uses nine features available consistently across the training, validation and December datasets.

| Feature | Description |
|---|---|
| `pickup` | Pickup location |
| `delivery` | Delivery location |
| `equipment` | Freight equipment type |
| `distance` | Load distance |
| `weight` | Load weight |
| `month` | Month derived from the date |
| `day_of_week` | Day of the week |
| `day_of_month` | Day of the month |
| `day_of_year` | Day number within the year |

Features such as latitude, longitude, `market_index` and `quote_signal` were excluded from the final model because they are not available in the December input dataset.

### Final Model Configuration

| Parameter | Value |
|---|---|
| Model | CatBoost Regressor |
| Target transformation | `log1p` |
| Inverse transformation | `expm1` |
| Weight policy | Preserve |
| Iterations | 500 |
| Depth | 7 |
| Learning rate | 0.05 |
| Loss function | RMSE |
| Random seed | 42 |
| Thread count | 4 |

The complete fitted pipeline includes preprocessing and target transformation. It is saved as a reusable Joblib artifact.

## 3. Notebook Guide

The `notebooks/` directory contains the complete experimentation and model-development process.

| Notebook | Purpose |
|---|---|
| `01_data_exploration.ipynb` | Explores the training and validation datasets, examines distributions, identifies missing values and investigates the target variable. |
| `02_feature_engineering_and_baseline_models.ipynb` | Performs feature engineering and preprocessing, then trains and compares baseline regression models. |
| `03_model_error_analysis.ipynb` | Analyses prediction errors, residuals, high-value loads and model limitations. |
| `04_log_target_transformation.ipynb` | Evaluates the impact of `log1p` target transformation and compares performance against raw-target modelling. |
| `05_boosting_model_comparison.ipynb` | Compares boosting approaches, including CatBoost and HistGradientBoosting, under different weight-handling policies. |
| `06_chronological_stability_testing.ipynb` | Evaluates model stability across two chronological training and evaluation windows. |
| `07_final_model_training_and_predictions.ipynb` | Trains the selected final model, generates validation and December predictions, and saves model artifacts. |

**Recommended execution order:** Run notebooks 01 through 07 to understand the complete development process. The notebooks document the experiments; the standalone training script is used to reproduce the final predictions.

## 4. Project Structure

```text
spotter-ml/
│
├── data/
│   ├── train_test.csv
│   ├── validation.csv
│   ├── validation_predictions_template.csv
│   └── december_chart_inputs.csv
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_feature_engineering_and_baseline_models.ipynb
│   ├── 03_model_error_analysis.ipynb
│   ├── 04_log_target_transformation.ipynb
│   ├── 05_boosting_model_comparison.ipynb
│   ├── 06_chronological_stability_testing.ipynb
│   └── 07_final_model_training_and_predictions.ipynb
│
├── models/
│   ├── spotter_final_pipeline.joblib
│   └── catboost_final.cbm
│
├── scorer_results/
│   └── candidate_december.png
│
├── train_predict.py
├── score.py
├── requirements.txt
├── .gitignore
├── validation_predictions.csv
├── december_predictions.csv
└── README.md
```

## 5. Environment Setup

### Prerequisites

- Python 3.10 or later
- pip
- Git
- Jupyter Notebook (optional, for running the experiments)

### Step 1: Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd spotter-ml
```

### Step 2: Create a virtual environment

macOS / Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Step 3: Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Ensure the requirements include the libraries used by the training and scoring scripts, including:

- pandas
- numpy
- scikit-learn
- catboost
- joblib
- matplotlib

## 6. How to Run the Solution

Run all commands from the project root directory.

### Step 1: Generate predictions and train the final model

```bash
python train_predict.py
```

This script:

1. Loads the training, validation and December input datasets.
2. Prepares the nine shared features.
3. Builds the preprocessing and CatBoost pipeline.
4. Applies the logarithmic target transformation.
5. Trains the final model using all 48,000 training records.
6. Generates predictions for all validation records.
7. Generates predictions for all 31 December input records.
8. Saves the complete fitted pipeline and CatBoost estimator.

### Step 2: Generated prediction files

After successful execution, the following files are created:

| File | Description |
|---|---|
| `validation_predictions.csv` | Predictions for all 12,000 validation loads. |
| `december_predictions.csv` | December inputs with their predicted rates. |

The validation prediction file contains exactly two columns:

```text
load_id,predicted_rate
```

The December prediction file retains its original input columns and adds `predicted_rate`.

### Step 3: Saved model artifacts

The training script also creates:

```text
models/
├── spotter_final_pipeline.joblib
└── catboost_final.cbm
```

- `spotter_final_pipeline.joblib`: Complete fitted pipeline containing preprocessing, the CatBoost estimator and target transformation.
- `catboost_final.cbm`: CatBoost estimator saved in its native model format.

The Joblib pipeline is the primary reusable model artifact.

### Step 4: Run the official scorer

After generating the prediction files, execute:

```bash
python score.py \
  --predictions validation_predictions.csv \
  --december-predictions december_predictions.csv
```

The official scorer checks the validation and December prediction files and generates the December comparison chart.

Expected successful output:

```text
Validated 12,000 final predictions.
Validated 31 fixed December predictions.
Created chart: scorer_results/candidate_december.png
Final validation metrics are calculated by Spotter after submission.
```

### Step 5: View the December chart

macOS:

```bash
open scorer_results/candidate_december.png
```

Windows:

```bash
start scorer_results/candidate_december.png
```

Linux:

```bash
xdg-open scorer_results/candidate_december.png
```

The generated chart visualizes the predicted freight load rate across the 31 December dates while keeping the route and load attributes fixed.

## 7. Development Evaluation Results

The following results are from development experiments and chronological holdout evaluations. They are not the official Spotter validation score.

### Baseline Model Comparison

| Model | MAE ($) | RMSE ($) | R² |
|---|---:|---:|---:|
| ExtraTrees | 163.80 | 688.57 | 0.7964 |
| Random Forest | 188.37 | 678.05 | 0.8026 |
| Linear Regression | 192.44 | 643.89 | 0.8220 |

### Boosting Model Comparison

| Model | MAE ($) | RMSE ($) | R² |
|---|---:|---:|---:|
| CatBoost – Preserve | 120.90 | 636.72 | 0.8259 |
| HistGradientBoosting – Absolute | 121.21 | 635.15 | 0.8268 |
| HistGradientBoosting – Preserve | 122.39 | 635.04 | 0.8268 |
| CatBoost – Absolute | 122.44 | 637.11 | 0.8257 |

CatBoost with the preserve policy was selected based on its MAE performance and the subsequent chronological stability experiments.

## 8. Official Scorer Verification

The final prediction files were tested using the supplied `score.py` script.

**Verified results:**

- Validation predictions: 12,000 records validated.
- December predictions: 31 records validated.
- Required validation columns: `load_id` and `predicted_rate`.
- No missing prediction values.
- All generated prediction values were positive.
- December chart successfully generated.

The official final validation metrics are calculated by Spotter after submission. They are not available from the local scorer.

## 9. Submission Deliverables

The final assessment submission includes:

1. **GitHub repository:** Source code, notebooks, dependencies and execution instructions.
2. **Validation predictions:** `validation_predictions.csv`.
3. **Assessment report:** PDF or DOCX document describing the data split, methodology, model experiments, validation approach and December prediction chart.
4. **Loom recording:** A 2–3 minute video explaining exploratory analysis, data-quality issues, model selection, validation and code implementation.

## 10. Notes

- Run the scripts from the project root directory.
- Ensure the required dataset files are present in `data/`.
- Do not modify the required validation CSV column names or prediction row count.
- Keep the training and scoring dependencies installed in the active virtual environment.
- The development metrics in this README must not be interpreted as the final Spotter assessment score.
- The official scorer verifies prediction-file validity and generates the chart; Spotter calculates the final evaluation metrics after submission.

---

**Developed as part of the Spotter Machine Learning Engineer Assessment.**