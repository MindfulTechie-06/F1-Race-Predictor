
from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_PATH = MODEL_DIR / "best_model.joblib"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


# --------------------------------------------------
# LOAD MODEL AND METADATA
# --------------------------------------------------

def load_model():
    """
    Load the trained model and its metadata.
    """

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained model not found: {MODEL_PATH}\n"
            "Run the model training notebook first."
        )

    if not METADATA_PATH.exists():
        raise FileNotFoundError(
            f"Model metadata not found: {METADATA_PATH}"
        )

    model = joblib.load(MODEL_PATH)

    with open(METADATA_PATH, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    required_keys = ["features", "target", "selected_model"]

    missing_keys = [
        key for key in required_keys
        if key not in metadata
    ]

    if missing_keys:
        raise ValueError(
            f"Model metadata is missing: {missing_keys}"
        )

    return model, metadata


# --------------------------------------------------
# VALIDATE PRE-RACE INPUT DATA
# --------------------------------------------------

def validate_race_data(race_data, features):
    """
    Check that the input contains the features
    expected by the trained model.
    """

    if not isinstance(race_data, pd.DataFrame):
        raise TypeError("race_data must be a pandas DataFrame.")

    if race_data.empty:
        raise ValueError("Race data is empty.")

    missing_columns = [
        column for column in features
        if column not in race_data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing model features: {missing_columns}"
        )

    if "driverId" not in race_data.columns:
        raise ValueError("driverId is required for race predictions.")

    if race_data["driverId"].isna().any():
        raise ValueError("driverId cannot contain missing values.")

    if race_data["driverId"].duplicated().any():
        raise ValueError(
            "Each driver must appear only once in a race."
        )

    return True


# --------------------------------------------------
# GENERATE RACE PREDICTIONS
# --------------------------------------------------

def predict_race(race_data):
    """
    Predict driver finishing-position scores and
    generate a unique predicted race order.

    Input:
        One row per driver, containing all pre-race
        features required by the trained model.

    Output:
        DataFrame sorted by predicted finishing position.
    """

    model, metadata = load_model()

    features = metadata["features"]

    validate_race_data(race_data, features)

    # Keep exactly the features used during training.
    X = race_data[features].copy()

    # Convert inputs to numeric values.
    for column in features:
        X[column] = pd.to_numeric(
            X[column],
            errors="coerce"
        )

    X = X.replace([np.inf, -np.inf], np.nan)

    # Generate predicted finishing-position scores.
    predicted_scores = model.predict(X)

    if not np.isfinite(predicted_scores).all():
        raise ValueError(
            "Model generated invalid prediction scores."
        )

    # Keep driver information for the leaderboard.
    results = race_data.copy()

    results["predicted_position_score"] = predicted_scores

    # Lower predicted score means a better finishing position.
    # Grid position and driver ID provide deterministic tie-breaks.
    sort_columns = ["predicted_position_score"]

    if "grid_position" in results.columns:
        results["_grid_tiebreak"] = pd.to_numeric(
            results["grid_position"],
            errors="coerce"
        ).fillna(float("inf"))

        sort_columns.append("_grid_tiebreak")

    sort_columns.append("driverId")

    results = results.sort_values(
        sort_columns,
        ascending=True,
        kind="mergesort"
    ).reset_index(drop=True)

    # Assign unique finishing positions.
    results["predicted_position"] = (
        np.arange(1, len(results) + 1)
    )

    results = results.drop(
        columns=["_grid_tiebreak"],
        errors="ignore"
    )

    # Put the most useful leaderboard columns first.
    preferred_columns = [
        "predicted_position",
        "driverId",
        "constructorId",
        "grid_position",
        "predicted_position_score"
    ]

    ordered_columns = [
        column for column in preferred_columns
        if column in results.columns
    ]

    remaining_columns = [
        column for column in results.columns
        if column not in ordered_columns
    ]

    return results[ordered_columns + remaining_columns]


# --------------------------------------------------
# OPTIONAL: SAVE PREDICTIONS
# --------------------------------------------------

def save_predictions(predictions, filename="race_predictions.csv"):
    """
    Save generated race predictions as a CSV file.
    """

    output_dir = PROJECT_ROOT / "predictions"
    output_dir.mkdir(parents=True, exist_ok=True)

    output_path = output_dir / filename

    predictions.to_csv(
        output_path,
        index=False
    )

    return output_path
