
from pathlib import Path

import pandas as pd


# ==================================================
# APEXPREDICT - DATA LOADER
# ==================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = PROJECT_ROOT / "processed"
FEATURE_DIR = PROCESSED_DIR / "feature_engineered"

MASTER_FILE = PROCESSED_DIR / "f1_master_results.csv"
FEATURE_FILE = FEATURE_DIR / "f1_model_dataset.csv"


# ==================================================
# LOAD DATASETS
# ==================================================

def load_datasets():
    """
    Load the master F1 dataset and feature-engineered dataset.
    """

    if not MASTER_FILE.exists():
        raise FileNotFoundError(
            f"Master dataset not found: {MASTER_FILE}"
        )

    if not FEATURE_FILE.exists():
        raise FileNotFoundError(
            f"Feature dataset not found: {FEATURE_FILE}"
        )

    master_df = pd.read_csv(MASTER_FILE)
    feature_df = pd.read_csv(FEATURE_FILE)

    required_master = {
        "raceId",
        "year",
        "round",
        "circuitId",
        "driverId",
        "constructorId",
        "driver_name",
        "constructor_name"
    }

    required_features = {
        "year",
        "round",
        "circuitId",
        "driverId",
        "constructorId",
        "positionOrder"
    }

    missing_master = required_master - set(master_df.columns)
    missing_features = required_features - set(feature_df.columns)

    if missing_master:
        raise ValueError(
            f"Master dataset missing columns: {sorted(missing_master)}"
        )

    if missing_features:
        raise ValueError(
            f"Feature dataset missing columns: {sorted(missing_features)}"
        )

    return master_df, feature_df


# ==================================================
# GET AVAILABLE HISTORICAL RACES
# ==================================================

def get_available_races():
    """
    Return a list of historical races available in the dataset.
    """

    master_df, _ = load_datasets()

    race_columns = [
        "raceId",
        "year",
        "round",
        "circuitId"
    ]

    optional_columns = [
        "grand_prix",
        "date"
    ]

    race_columns += [
        col for col in optional_columns
        if col in master_df.columns
    ]

    races = (
        master_df[race_columns]
        .drop_duplicates(subset=["raceId"])
        .sort_values(["year", "round"])
        .reset_index(drop=True)
    )

    return races


# ==================================================
# LOAD SELECTED HISTORICAL RACE
# ==================================================

def load_race_data(race_id):
    """
    Retrieve the pre-race feature rows for a selected
    historical race.

    The actual finishing position is deliberately excluded
    from the returned prediction input.
    """

    master_df, feature_df = load_datasets()

    race_id = int(race_id)

    selected_master = master_df[
        master_df["raceId"] == race_id
    ].copy()

    if selected_master.empty:
        raise ValueError(
            f"Race ID {race_id} was not found."
        )

    # Get race metadata.
    race_info = selected_master.iloc[0]

    year = int(race_info["year"])
    round_number = int(race_info["round"])
    circuit_id = int(race_info["circuitId"])

    # Get participants from the selected historical race.
    participant_columns = [
        "driverId",
        "constructorId",
        "driver_name",
        "constructor_name"
    ]

    participants = selected_master[
        participant_columns
    ].copy()

    # Do not silently remove ambiguous historical entries.
    participant_key = ["driverId", "constructorId"]

    if participants.duplicated(subset=participant_key).any():
        raise ValueError(
            "Repeated driver-constructor entries found in this race. "
            "Inspect the historical records before predicting."
        )

    if participants["driverId"].duplicated().any():
        raise ValueError(
            "A driver appears with multiple constructors in this race. "
            "This historical race needs a documented participant policy."
        )

    # Select feature rows using race metadata.
    race_features = feature_df[
        (feature_df["year"] == year)
        & (feature_df["round"] == round_number)
        & (feature_df["circuitId"] == circuit_id)
    ].copy()

    if race_features.empty:
        raise ValueError(
            "No feature records found for the selected race."
        )

    # Match features to the race participants.
    join_keys = [
        "driverId",
        "constructorId"
    ]

    if race_features.duplicated(subset=join_keys).any():
        raise ValueError(
            "Feature dataset contains duplicate driver-constructor "
            "rows for the selected race."
        )

    race_data = participants.merge(
        race_features,
        on=join_keys,
        how="left",
        validate="one_to_one"
    )

    # Verify every participant has a corresponding feature row.
    feature_columns = [
        col for col in race_features.columns
        if col not in join_keys
    ]

    missing_feature_rows = race_data[
        feature_columns
    ].isna().all(axis=1)

    if missing_feature_rows.any():
        missing_drivers = race_data.loc[
            missing_feature_rows,
            ["driverId", "driver_name"]
        ]

        raise ValueError(
            "Some race participants do not have feature records:\n"
            + missing_drivers.to_string(index=False)
        )

    # Remove target: it must never enter the prediction engine.
    race_data = race_data.drop(
        columns=["positionOrder"],
        errors="ignore"
    )

    # Attach race identification for display.
    race_data["raceId"] = race_id
    race_data["year"] = year
    race_data["round"] = round_number
    race_data["circuitId"] = circuit_id

    # Keep race metadata separate from model features.
    race_metadata = {
        "raceId": race_id,
        "year": year,
        "round": round_number,
        "circuitId": circuit_id,
        "grand_prix": (
            race_info["grand_prix"]
            if "grand_prix" in selected_master.columns
            else "Unknown Grand Prix"
        ),
        "date": (
            race_info["date"]
            if "date" in selected_master.columns
            else None
        ),
        "number_of_drivers": len(race_data)
    }

    return race_data, race_metadata


# ==================================================
# GET SEASON RACES
# ==================================================

def get_season_races(year):
    """
    Return all available races for a selected season.
    """

    races = get_available_races()

    season_races = races[
        races["year"] == int(year)
    ].copy()

    return season_races.reset_index(drop=True)


# ==================================================
# GET AVAILABLE SEASONS
# ==================================================

def get_available_seasons():
    """
    Return all seasons available in the dataset.
    """

    races = get_available_races()

    return sorted(
        races["year"].dropna().astype(int).unique().tolist()
    )
