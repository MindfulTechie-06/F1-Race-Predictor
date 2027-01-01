
from src.data_loader import (
    get_available_seasons,
    get_season_races,
    load_race_data
)

from src.predict import load_model, predict_race

import numpy as np


def main():

    print("=" * 65)
    print("          APEXPREDICT - PREDICTION ENGINE TEST")
    print("=" * 65)

    # --------------------------------------------------
    # 1. LOAD MODEL AND METADATA
    # --------------------------------------------------

    print("\n[1] Loading trained model...")

    model, metadata = load_model()

    features = metadata["features"]

    assert metadata["selected_model"] == "XGBoost (tuned)"
    assert metadata["target"] == "positionOrder"
    assert len(features) == 30
    assert len(features) == len(set(features))

    print("Model loaded successfully!")
    print("Model:", metadata["selected_model"])
    print("Target:", metadata["target"])
    print("Features:", len(features))

    # --------------------------------------------------
    # 2. SELECT A REAL HISTORICAL RACE
    # --------------------------------------------------

    print("\n[2] Selecting a historical race...")

    seasons = get_available_seasons()

    if not seasons:
        raise ValueError("No historical seasons found.")

    selected_year = 2024 if 2024 in seasons else seasons[-1]

    races = get_season_races(selected_year)

    if races.empty:
        raise ValueError(f"No races found for {selected_year}.")

    selected_race_id = int(races.iloc[0]["raceId"])

    print("Season:", selected_year)
    print("Race ID:", selected_race_id)

    # --------------------------------------------------
    # 3. LOAD PRE-RACE FEATURES
    # --------------------------------------------------

    print("\n[3] Loading race data...")

    race_data, race_metadata = load_race_data(
        selected_race_id
    )

    print("Race:", race_metadata.get("grand_prix"))
    print("Drivers:", len(race_data))

    # Verify all model features are present.
    missing_features = [
        feature for feature in features
        if feature not in race_data.columns
    ]

    assert not missing_features, (
        f"Missing model features: {missing_features}"
    )

    # Ensure target is not passed to prediction.
    assert "positionOrder" not in race_data.columns

    print("All 30 model features are present.")
    print("Target leakage check: PASSED")

    # --------------------------------------------------
    # 4. GENERATE PREDICTIONS
    # --------------------------------------------------

    print("\n[4] Generating race predictions...")

    predictions = predict_race(race_data)

    print("Predictions generated successfully!")

    # --------------------------------------------------
    # 5. VALIDATE PREDICTIONS
    # --------------------------------------------------

    print("\n[5] Validating prediction results...")

    assert len(predictions) == len(race_data)

    assert predictions["driverId"].is_unique

    assert predictions["predicted_position"].tolist() == list(
        range(1, len(predictions) + 1)
    )

    assert np.isfinite(
        predictions["predicted_position_score"]
    ).all()

    print("Driver uniqueness: PASSED")
    print("Sequential positions: PASSED")
    print("Prediction scores: PASSED")
    print("Prediction row count: PASSED")

    # --------------------------------------------------
    # 6. DISPLAY LEADERBOARD
    # --------------------------------------------------

    print("\n[6] PREDICTED RACE LEADERBOARD")

    display_columns = [
        "predicted_position",
        "driver_name",
        "constructor_name",
        "grid_position",
        "predicted_position_score"
    ]

    available_columns = [
        column for column in display_columns
        if column in predictions.columns
    ]

    print(
        predictions[available_columns].to_string(index=False)
    )

    # --------------------------------------------------
    # 7. FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("       APEXPREDICT PREDICTION TEST COMPLETE")
    print("=" * 65)

    print("Model:", metadata["selected_model"])
    print("Season:", selected_year)
    print("Drivers evaluated:", len(predictions))
    print("Predictions generated:", len(predictions))

    print("\nAll prediction engine tests passed!")


if __name__ == "__main__":
    main()
