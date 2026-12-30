
from src.data_loader import (
    get_available_seasons,
    get_season_races,
    load_race_data
)

from src.predict import predict_race


def main():

    print("=" * 60)
    print("       APEXPREDICT - DATA LOADER TEST")
    print("=" * 60)

    # 1. Display available seasons.
    seasons = get_available_seasons()

    print("\nAvailable seasons:")
    print(seasons[-10:])

    # 2. Select a recent historical season.
    selected_year = 2024

    races = get_season_races(selected_year)

    if races.empty:
        raise ValueError(
            f"No races found for season {selected_year}"
        )

    print(f"\nRaces available in {selected_year}:")
    print(races.to_string(index=False))

    # 3. Select the first race in that season.
    selected_race_id = int(races.iloc[0]["raceId"])

    print("\nSelected race ID:", selected_race_id)

    # 4. Load race features.
    race_data, race_metadata = load_race_data(
        selected_race_id
    )

    print("\nRace metadata:")
    print(race_metadata)

    print("\nNumber of drivers:", len(race_data))

    # 5. Generate predictions.
    predictions = predict_race(race_data)

    print("\nPREDICTED RACE LEADERBOARD")
    print("=" * 65)

    columns = [
        "predicted_position",
        "driver_name",
        "constructor_name",
        "grid_position",
        "predicted_position_score"
    ]

    print(
        predictions[columns].to_string(index=False)
    )

    # 6. Validate unique predicted positions.
    assert predictions["predicted_position"].is_unique

    assert len(predictions) == len(race_data)

    print("\nAll data loader and prediction integration tests passed!")


if __name__ == "__main__":
    main()
