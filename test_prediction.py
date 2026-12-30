import pandas as pd

from src.predict import load_model, predict_race

# Check that the model loads correctly.
model, metadata = load_model()

print("Model loaded:", metadata["selected_model"])
print("Number of features:", len(metadata["features"]))

# Example pre-race input for three drivers.
# Replace these example values with actual pre-race features.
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

predictions = predict_race(sample_data)

display(
    predictions[
        [
            "predicted_position",
            "driverId",
            "constructorId",
            "grid_position",
            "predicted_position_score"
        ]
    ]
)