
#!/usr/bin/env python3
"""
Reproduce the final Spotter ML assessment predictions.

Run from the project root:
    python train_predict.py

Expected input files in data/:
    train-test.csv
    validation.csv
    december-chart-inputs.csv
    validation-predictions-template.csv

Generated outputs:
    validation_predictions.csv
    december_predictions.csv
    models/spotter_final_pipeline.joblib
    models/catboost_final.cbm

The complete fitted pipeline is saved with preprocessing
and log-target transformation included.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from catboost import CatBoostRegressor
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

warnings.filterwarnings("ignore", category=FutureWarning)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

CATEGORICAL_FEATURES = [
    "pickup",
    "delivery",
    "equipment",
]

NUMERIC_FEATURES = [
    "distance",
    "weight",
    "month",
    "day_of_week",
    "day_of_month",
    "day_of_year",
]

FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

WEIGHT_POLICY = "preserve"

MODEL_CONFIG = {
    "iterations": 500,
    "depth": 7,
    "learning_rate": 0.05,
    "loss_function": "RMSE",
    "random_seed": 42,
    "thread_count": 4,
}


# --------------------------------------------------
# 2. INPUT FILE DISCOVERY
# --------------------------------------------------

def find_input(data_dir: Path, *names: str) -> Path:
    """Find input files using accepted filename variants."""

    for name in names:
        candidate = data_dir / name

        if candidate.exists():
            return candidate

    expected = ", ".join(str(data_dir / name) for name in names)

    raise FileNotFoundError(
        f"Could not find required input. Tried: {expected}"
    )


# --------------------------------------------------
# 3. FEATURE ENGINEERING
# --------------------------------------------------

def make_features(
    frame: pd.DataFrame,
    label: str,
) -> pd.DataFrame:

    required = [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
    ]

    missing = [
        column
        for column in required
        if column not in frame.columns
    ]

    if missing:
        raise ValueError(
            f"{label} data is missing required columns: {missing}"
        )

    result = frame.copy()

    parsed_date = pd.to_datetime(
        result["date"],
        errors="coerce",
    )

    if parsed_date.isna().any():
        bad_rows = parsed_date[
            parsed_date.isna()
        ].index.tolist()[:10]

        raise ValueError(
            f"{label} data contains invalid dates at indexes: {bad_rows}"
        )

    result["month"] = parsed_date.dt.month.astype("int16")
    result["day_of_week"] = parsed_date.dt.dayofweek.astype("int16")
    result["day_of_month"] = parsed_date.dt.day.astype("int16")
    result["day_of_year"] = parsed_date.dt.dayofyear.astype("int16")

    return result[FEATURES].copy()


# --------------------------------------------------
# 4. WEIGHT POLICY
# --------------------------------------------------

def apply_weight_policy(
    features: pd.DataFrame,
) -> pd.DataFrame:

    # Preserve the original weight values.
    # Negative values are not converted to absolute values.

    return features.copy()


# --------------------------------------------------
# 5. MODEL PIPELINE
# --------------------------------------------------

def build_model() -> TransformedTargetRegressor:

    numeric_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="median"),
            )
        ]
    )

    categorical_pipeline = Pipeline(
        steps=[
            (
                "imputer",
                SimpleImputer(strategy="most_frequent"),
            ),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numeric",
                numeric_pipeline,
                NUMERIC_FEATURES,
            ),
            (
                "categorical",
                categorical_pipeline,
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
        sparse_threshold=0,
    )

    estimator = CatBoostRegressor(
        **MODEL_CONFIG,
        verbose=100,
        allow_writing_files=False,
    )

    pipeline = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", estimator),
        ]
    )

    return TransformedTargetRegressor(
        regressor=pipeline,
        func=np.log1p,
        inverse_func=np.expm1,
    )


# --------------------------------------------------
# 6. OUTPUT VALIDATION
# --------------------------------------------------

def validate_predictions(
    validation_output: pd.DataFrame,
    december_output: pd.DataFrame,
    validation: pd.DataFrame,
    december: pd.DataFrame,
) -> None:

    expected_validation_columns = [
        "load_id",
        "predicted_rate",
    ]

    expected_december_columns = [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
        "predicted_rate",
    ]

    if len(validation_output) != 12_000:
        raise ValueError("Validation output must contain 12,000 rows.")

    if validation_output.columns.tolist() != expected_validation_columns:
        raise ValueError("Validation output columns are incorrect.")

    if (
        validation_output["load_id"].astype(str).tolist()
        != validation["load_id"].astype(str).tolist()
    ):
        raise ValueError("Validation load_id order does not match input.")

    if validation_output["load_id"].duplicated().any():
        raise ValueError("Duplicate validation load IDs found.")

    if len(december_output) != 31:
        raise ValueError("December output must contain 31 rows.")

    if december_output.columns.tolist() != expected_december_columns:
        raise ValueError("December output columns are incorrect.")

    if not np.isfinite(
        validation_output["predicted_rate"].to_numpy()
    ).all():
        raise ValueError("Validation predictions contain non-finite values.")

    if not np.isfinite(
        december_output["predicted_rate"].to_numpy()
    ).all():
        raise ValueError("December predictions contain non-finite values.")

    if (validation_output["predicted_rate"] <= 0).any():
        raise ValueError("Validation predictions must be positive.")

    if (december_output["predicted_rate"] <= 0).any():
        raise ValueError("December predictions must be positive.")


# --------------------------------------------------
# 7. MAIN EXECUTION
# --------------------------------------------------

def main() -> int:

    parser = argparse.ArgumentParser(
        description=(
            "Train the final Spotter CatBoost model, "
            "save the model and generate predictions."
        )
    )

    parser.add_argument(
        "--project-dir",
        type=Path,
        default=Path(__file__).resolve().parent,
        help="Project root containing data/ and score.py.",
    )

    args = parser.parse_args()

    project_dir = args.project_dir.expanduser().resolve()
    data_dir = project_dir / "data"
    models_dir = project_dir / "models"

    if not data_dir.is_dir():
        raise FileNotFoundError(
            f"Data directory not found: {data_dir}"
        )

    models_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # Locate datasets.

    training_path = find_input(
        data_dir,
        "train-test.csv",
        "train_test.csv",
    )

    validation_path = find_input(
        data_dir,
        "validation.csv",
    )

    december_path = find_input(
        data_dir,
        "december-chart-inputs.csv",
        "december_chart_inputs.csv",
    )

    template_path = find_input(
        data_dir,
        "validation-predictions-template.csv",
        "validation_predictions_template.csv",
    )

    print("=" * 60)
    print("SPOTTER FINAL MODEL TRAINING")
    print("=" * 60)

    print(f"Project: {project_dir}")

    print(
        f"Python: {sys.version.split()[0]} | "
        f"pandas: {pd.__version__} | "
        f"NumPy: {np.__version__} | "
        f"scikit-learn: {sklearn.__version__}"
    )

    # Load data.

    print("\nLoading datasets...")

    train = pd.read_csv(training_path)
    validation = pd.read_csv(validation_path)
    december = pd.read_csv(december_path)
    template = pd.read_csv(template_path)

    # Validate dataset dimensions.

    if len(train) != 48_000:
        raise ValueError(
            f"Expected 48,000 training rows; found {len(train)}"
        )

    if len(validation) != 12_000:
        raise ValueError(
            f"Expected 12,000 validation rows; found {len(validation)}"
        )

    if len(december) != 31:
        raise ValueError(
            f"Expected 31 December rows; found {len(december)}"
        )

    # Validate target.

    if "posted_rate" not in train.columns:
        raise ValueError("Training target 'posted_rate' is missing.")

    if "posted_rate" in validation.columns:
        raise ValueError(
            "Unexpected posted_rate column in validation data."
        )

    y_train = pd.to_numeric(
        train["posted_rate"],
        errors="coerce",
    )

    if y_train.isna().any():
        raise ValueError("Training target contains missing values.")

    if not np.isfinite(y_train.to_numpy()).all():
        raise ValueError("Training target contains non-finite values.")

    if (y_train < 0).any():
        raise ValueError(
            "Negative posted_rate values found; log1p is not safe."
        )

    # Validate IDs and template.

    if template.columns.tolist() != [
        "load_id",
        "predicted_rate",
    ]:
        raise ValueError(
            f"Unexpected template columns: {template.columns.tolist()}"
        )

    if "load_id" not in validation.columns:
        raise ValueError("Validation load_id column is missing.")

    if validation["load_id"].isna().any():
        raise ValueError("Validation load_id contains missing values.")

    if validation["load_id"].duplicated().any():
        raise ValueError("Validation load_id contains duplicates.")

    if "load_id" in template.columns:
        if template["load_id"].astype(str).tolist() != (
            validation["load_id"].astype(str).tolist()
        ):
            raise ValueError(
                "Template load IDs do not match validation load IDs."
            )

    print(
        f"\nTraining rows: {len(train):,}"
        f"\nValidation rows: {len(validation):,}"
        f"\nDecember rows: {len(december):,}"
    )

    negative_weights = (
        pd.to_numeric(train["weight"], errors="coerce") < 0
    ).sum()

    print(
        f"Negative training weights preserved: {negative_weights:,}"
    )

    # Build features.

    print("\nPreparing features...")

    X_train = apply_weight_policy(
        make_features(train, "Training")
    )

    X_validation = apply_weight_policy(
        make_features(validation, "Validation")
    )

    X_december = apply_weight_policy(
        make_features(december, "December")
    )

    print(f"Features used: {len(FEATURES)}")
    print(FEATURES)

    # Train final model.

    print("\nBuilding CatBoost pipeline...")

    model = build_model()

    print("\nStarting final model training...")
    print("Target transformation: log1p")
    print("Weight policy: preserve")
    print(f"Model configuration: {MODEL_CONFIG}")

    model.fit(
        X_train,
        y_train,
    )

    print("\nTraining completed successfully.")

    # Save complete fitted pipeline.

    pipeline_path = (
        models_dir / "spotter_final_pipeline.joblib"
    )

    joblib.dump(
        model,
        pipeline_path,
        compress=3,
    )

    print(f"\nComplete pipeline saved: {pipeline_path}")

    # Save native CatBoost model separately.

    catboost_model = (
        model.regressor_.named_steps["model"]
    )

    catboost_path = (
        models_dir / "catboost_final.cbm"
    )

    catboost_model.save_model(
        str(catboost_path)
    )

    print(f"CatBoost model saved: {catboost_path}")

    # Generate predictions.

    print("\nGenerating predictions...")

    validation_pred_raw = np.asarray(
        model.predict(X_validation),
        dtype=float,
    )

    december_pred_raw = np.asarray(
        model.predict(X_december),
        dtype=float,
    )

    if not np.isfinite(validation_pred_raw).all():
        raise ValueError(
            "Validation predictions contain non-finite values."
        )

    if not np.isfinite(december_pred_raw).all():
        raise ValueError(
            "December predictions contain non-finite values."
        )

    # Match the final notebook's positive-value guard.

    validation_pred = np.maximum(
        validation_pred_raw,
        0.01,
    )

    december_pred = np.maximum(
        december_pred_raw,
        0.01,
    )

    # Create validation output.

    validation_output = pd.DataFrame(
        {
            "load_id": validation["load_id"].astype(str),
            "predicted_rate": validation_pred,
        }
    )

    # Create December output without modifying input data.

    december_columns = [
        "pickup",
        "delivery",
        "distance",
        "equipment",
        "weight",
        "date",
        "predicted_rate",
    ]

    december_output = december.copy()

    december_output["predicted_rate"] = december_pred

    december_output = december_output[
        december_columns
    ].copy()

    # Save prediction files.

    validation_output_path = (
        project_dir / "validation_predictions.csv"
    )

    december_output_path = (
        project_dir / "december_predictions.csv"
    )

    validation_output.to_csv(
        validation_output_path,
        index=False,
    )

    december_output.to_csv(
        december_output_path,
        index=False,
    )

    # Reopen and validate saved outputs.

    saved_validation = pd.read_csv(
        validation_output_path
    )

    saved_december = pd.read_csv(
        december_output_path
    )

    validate_predictions(
        saved_validation,
        saved_december,
        validation,
        december,
    )

    # Summary.

    print("\n" + "=" * 60)
    print("PREDICTION SUMMARY")
    print("=" * 60)

    print(
        f"Validation: min=${validation_pred.min():,.2f}, "
        f"max=${validation_pred.max():,.2f}, "
        f"mean=${validation_pred.mean():,.2f}"
    )

    print(
        f"December:   min=${december_pred.min():,.2f}, "
        f"max=${december_pred.max():,.2f}, "
        f"mean=${december_pred.mean():,.2f}"
    )

    print("\nGenerated files:")

    print(f"Validation CSV: {validation_output_path}")
    print(f"December CSV:   {december_output_path}")
    print(f"Full pipeline:  {pipeline_path}")
    print(f"CatBoost model: {catboost_path}")

    print("\nPASS: prediction files and saved model artifacts verified.")

    print("\nNext, run the official scorer:")
    print(
        "python score.py "
        "--predictions validation_predictions.csv "
        "--december-predictions december_predictions.csv"
    )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
