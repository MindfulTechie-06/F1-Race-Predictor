
import pandas as pd

from src.predict import load_model, predict_race, save_predictions


# ==================================================
# APEXPREDICT - PREDICTION ENGINE TEST
# ==================================================

def main():

    print("=" * 65)
    print("             APEXPREDICT - MODEL TEST")
    print("=" * 65)

    # --------------------------------------------------
    # 1. LOAD TRAINED MODEL
    # --------------------------------------------------

    print("\n[1] Loading trained model...")

    model, metadata = load_model()

    print("Model loaded successfully!")
    print("Selected model:", metadata["selected_model"])
    print("Target:", metadata["target"])
    print("Number of features:", len(metadata["features"]))

    # --------------------------------------------------
    # 2. CREATE SAMPLE PRE-RACE DATA
    # --------------------------------------------------

    print("\n[2] Creating sample pre-race driver data...")

    sample_data = pd.DataFrame([

        {
            "driverId": 1,
            "constructorId": 1,
            "year": 2024,
            "round": 1,
            "circuitId": 1,
            "grid_position": 1,
            "qualifying_position_feature": 1,
            "qualifying_data_available": 1,
            "driver_age": 27,
            "driver_previous_finish": 2,
            "driver_previous_points": 18,
            "driver_avg_finish_last_3": 3,
            "driver_avg_finish_last_5": 4,
            "driver_avg_points_last_3": 18,
            "driver_avg_points_last_5": 15,
            "constructor_previous_avg_finish": 2,
            "constructor_previous_points": 30,
            "constructor_avg_finish_last_3": 3,
            "constructor_avg_finish_last_5": 4,
            "constructor_avg_points_last_3": 28,
            "constructor_avg_points_last_5": 25,
            "driver_previous_circuit_finish": 2
        },

        {
            "driverId": 2,
            "constructorId": 2,
            "year": 2024,
            "round": 1,
            "circuitId": 1,
            "grid_position": 2,
            "qualifying_position_feature": 2,
            "qualifying_data_available": 1,
            "driver_age": 25,
            "driver_previous_finish": 4,
            "driver_previous_points": 12,
            "driver_avg_finish_last_3": 5,
            "driver_avg_finish_last_5": 6,
            "driver_avg_points_last_3": 12,
            "driver_avg_points_last_5": 10,
            "constructor_previous_avg_finish": 5,
            "constructor_previous_points": 20,
            "constructor_avg_finish_last_3": 5,
            "constructor_avg_finish_last_5": 6,
            "constructor_avg_points_last_3": 20,
            "constructor_avg_points_last_5": 18,
            "driver_previous_circuit_finish": 5
        },

        {
            "driverId": 3,
            "constructorId": 3,
            "year": 2024,
            "round": 1,
            "circuitId": 1,
            "grid_position": 3,
            "qualifying_position_feature": 3,
            "qualifying_data_available": 1,
            "driver_age": 29,
            "driver_previous_finish": 6,
            "driver_previous_points": 8,
            "driver_avg_finish_last_3": 7,
            "driver_avg_finish_last_5": 8,
            "driver_avg_points_last_3": 8,
            "driver_avg_points_last_5": 7,
            "constructor_previous_avg_finish": 7,
            "constructor_previous_points": 12,
            "constructor_avg_finish_last_3": 7,
            "constructor_avg_finish_last_5": 8,
            "constructor_avg_points_last_3": 12,
            "constructor_avg_points_last_5": 10,
            "driver_previous_circuit_finish": 7
        }

    ])

    print("Sample driver records created:", len(sample_data))

    # --------------------------------------------------
    # 3. GENERATE PREDICTIONS
    # --------------------------------------------------

    print("\n[3] Generating race predictions...")

    predictions = predict_race(sample_data)

    print("Predictions generated successfully!")

    # --------------------------------------------------
    # 4. DISPLAY PREDICTED LEADERBOARD
    # --------------------------------------------------

    print("\n[4] APEXPREDICT PREDICTED RACE LEADERBOARD")

    print("=" * 75)

    leaderboard_columns = [
        "predicted_position",
        "driverId",
        "constructorId",
        "grid_position",
        "predicted_position_score"
    ]

    print(
        predictions[leaderboard_columns].to_string(
            index=False
        )
    )

    print("=" * 75)

    # --------------------------------------------------
    # 5. VALIDATE PREDICTIONS
    # --------------------------------------------------

    print("\n[5] Validating prediction results...")

    assert len(predictions) == len(sample_data), (
        "Prediction row count does not match input row count."
    )

    assert predictions["predicted_position"].tolist() == list(
        range(1, len(predictions) + 1)
    ), "Predicted positions are not unique and sequential."

    assert predictions["driverId"].is_unique, (
        "Duplicate drivers found in the predicted leaderboard."
    )

    assert predictions["predicted_position_score"].notna().all(), (
        "Missing prediction scores detected."
    )

    print("Row count check: PASSED")
    print("Unique driver check: PASSED")
    print("Unique finishing position check: PASSED")
    print("Prediction score check: PASSED")

    # --------------------------------------------------
    # 6. SAVE PREDICTIONS
    # --------------------------------------------------

    print("\n[6] Saving prediction results...")

    output_path = save_predictions(
        predictions,
        filename="sample_race_predictions.csv"
    )

    print("Predictions saved to:")
    print(output_path)

    # --------------------------------------------------
    # 7. FINAL SUMMARY
    # --------------------------------------------------

    print("\n" + "=" * 65)
    print("       APEXPREDICT PREDICTION ENGINE TEST COMPLETE")
    print("=" * 65)

    print("Model:", metadata["selected_model"])
    print("Drivers evaluated:", len(predictions))
    print("Predictions generated:", len(predictions))
    print("Output file:", output_path)

    print("\nAll prediction engine tests passed!")


# ==================================================
# EXECUTION
# ==================================================

if __name__ == "__main__":
    main()
