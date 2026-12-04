import pandas as pd
import numpy as np
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "traffic"
    / "processed"
    / "cleaned_traffic_data.csv"
)

OUTPUT_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "traffic"
    / "processed"
)


REQUIRED_COLUMNS = [
    "holiday",
    "date_time",
    "traffic_volume",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "weather_description"
]


# Features generated during engineering
ENGINEERED_FEATURES = [
    "hour",
    "day_of_week",
    "day",
    "month",
    "year",
    "is_weekend",
    "is_peak_hour",
    "hour_sin",
    "hour_cos",
    "day_sin",
    "day_cos",
    "is_holiday"
]


def extract_time_features(data):

    data = data.copy()

    # Convert date_time into datetime format
    data["date_time"] = pd.to_datetime(
        data["date_time"],
        errors="coerce"
    )

    if data["date_time"].isna().any():
        raise ValueError(
            "Invalid or missing timestamps found."
        )

    # Extract time features
    data["hour"] = data["date_time"].dt.hour

    data["day_of_week"] = (
        data["date_time"].dt.day_of_week
    )

    data["day"] = data["date_time"].dt.day

    data["month"] = data["date_time"].dt.month

    data["year"] = data["date_time"].dt.year

    # Weekend identification
    data["is_weekend"] = (
        data["day_of_week"] >= 5
    ).astype(int)

    # Morning and evening peak hours
    # Morning: 7 AM to 10 AM
    # Evening: 3 PM to 6 PM
    data["is_peak_hour"] = (
        (
            (data["hour"] >= 7) &
            (data["hour"] <= 10)
        ) |
        (
            (data["hour"] >= 15) &
            (data["hour"] <= 18)
        )
    ).astype(int)

    print("Time features created successfully!")

    return data


def create_cyclical_features(data):

    data = data.copy()

    # Hour repeats every 24 hours
    data["hour_sin"] = np.sin(
        2 * np.pi * data["hour"] / 24
    )

    data["hour_cos"] = np.cos(
        2 * np.pi * data["hour"] / 24
    )

    # Day of week repeats every 7 days
    data["day_sin"] = np.sin(
        2 * np.pi * data["day_of_week"] / 7
    )

    data["day_cos"] = np.cos(
        2 * np.pi * data["day_of_week"] / 7
    )

    print("Cyclical features created successfully!")

    return data


def create_holiday_feature(data):

    data = data.copy()

    holiday_values = (
        data["holiday"]
        .astype(str)
        .str.strip()
    )

    data["is_holiday"] = (
        holiday_values.ne("None") &
        holiday_values.ne("")
    ).astype(int)

    print("Holiday feature created successfully!")

    return data


def validate_engineered_data(data, original_row_count):

    print("\nVALIDATING ENGINEERED DATA")
    print("==============================")

    # Check generated features
    missing_features = [
        feature
        for feature in ENGINEERED_FEATURES
        if feature not in data.columns
    ]

    if missing_features:
        raise ValueError(
            f"Engineered features missing: {missing_features}"
        )

    print("All expected features are available.")

    # Check record count
    if len(data) != original_row_count:
        raise ValueError(
            "Record count changed during feature engineering."
        )

    print("Record count preserved:", len(data))

    # Check missing values
    missing_values = data.isnull().sum().sum()

    print("Total missing values:", missing_values)

    if missing_values > 0:
        raise ValueError(
            "Missing values found after feature engineering."
        )

    # Check chronological ordering
    if not data["date_time"].is_monotonic_increasing:
        raise ValueError(
            "Dataset is not sorted chronologically."
        )

    print("Chronological ordering verified.")

    print("Feature engineering validation successful!")


def engineer_traffic_features():

    print("\nTRAFFIC FEATURE ENGINEERING")
    print("==============================")

    # Step 1: Check dataset availability
    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found: {INPUT_PATH}"
        )

    # Step 2: Load cleaned dataset
    data = pd.read_csv(
        INPUT_PATH,
        keep_default_na=False
    )

    original_row_count = len(data)

    print("Original dataset shape:", data.shape)

    # Step 3: Validate required columns
    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Required columns missing: {missing_columns}"
        )

    # Step 4: Extract time features
    data = extract_time_features(data)

    # Step 5: Create cyclical features
    data = create_cyclical_features(data)

    # Step 6: Create holiday feature
    data = create_holiday_feature(data)

    # Step 7: Sort records chronologically
    data = data.sort_values("date_time")

    data = data.reset_index(drop=True)

    # Step 8: Validate engineered dataset
    validate_engineered_data(
        data,
        original_row_count
    )

    # Step 9: Save engineered dataset
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR / "engineered_traffic_data.csv"
    )

    data.to_csv(
        output_path,
        index=False
    )

    # Step 10: Display results
    print("\nFEATURE ENGINEERING COMPLETED!")
    print("==============================")

    print("Original records:", original_row_count)
    print("Final dataset shape:", data.shape)

    print("\nNew Features:")
    print(ENGINEERED_FEATURES)

    print(
        "\nTotal engineered features:",
        len(ENGINEERED_FEATURES)
    )

    print("\nPeak-hour distribution:")
    print(data["is_peak_hour"].value_counts())

    print("\nHoliday distribution:")
    print(data["is_holiday"].value_counts())

    print("\nEngineered dataset saved at:")
    print(output_path)

    return data


if __name__ == "__main__":

    engineered_data = engineer_traffic_features()