import pandas as pd
from pathlib import Path


# Project root directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# Raw dataset path
RAW_DATA_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "traffic"
    / "raw"
    / "Metro_Interstate_Traffic_Volume.csv"
)


# Processed dataset directory
PROCESSED_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "traffic"
    / "processed"
)


# Required dataset columns
REQUIRED_COLUMNS = [
    "holiday",
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
    "weather_main",
    "weather_description",
    "date_time",
    "traffic_volume"
]


# Numeric feature columns
NUMERIC_COLUMNS = [
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all"
]


# Categorical feature columns
CATEGORICAL_COLUMNS = [
    "weather_main",
    "weather_description"
]


def clean_traffic_dataset():

    print("\nTRAFFIC DATA CLEANING")
    print("==============================")

    # Step 1: Check whether the dataset exists
    if not RAW_DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found: {RAW_DATA_PATH}"
        )

    # Step 2: Load original dataset
    data = pd.read_csv(RAW_DATA_PATH)

    original_shape = data.shape

    print("Original dataset shape:", original_shape)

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

    # Step 4: Convert date_time into datetime format
    data["date_time"] = pd.to_datetime(
        data["date_time"],
        errors="coerce"
    )

    invalid_dates = data["date_time"].isna().sum()

    # Step 5: Remove records with invalid timestamps
    data = data.dropna(subset=["date_time"])

    print("Invalid timestamps removed:", invalid_dates)

    # Step 6: Remove duplicate records
    duplicate_count = data.duplicated().sum()

    data = data.drop_duplicates()

    print("Duplicates removed:", duplicate_count)

    # Step 7: Handle holiday information
    # Missing holiday values represent no recorded holiday.
    data["holiday"] = data["holiday"].fillna("None")

    # Step 8: Convert numeric columns into numeric format
    for column in NUMERIC_COLUMNS + ["traffic_volume"]:

        data[column] = pd.to_numeric(
            data[column],
            errors="coerce"
        )

    # Step 9: Remove records with missing prediction target
    missing_target_count = data["traffic_volume"].isna().sum()

    data = data.dropna(subset=["traffic_volume"])

    print("Missing target records removed:", missing_target_count)

    # Step 10: Handle missing numeric feature values
    for column in NUMERIC_COLUMNS:

        median_value = data[column].median()

        if pd.isna(median_value):
            raise ValueError(
                f"Column '{column}' contains no valid numeric values."
            )

        data[column] = data[column].fillna(median_value)

    # Step 11: Handle missing categorical values
    for column in CATEGORICAL_COLUMNS:

        data[column] = data[column].fillna("Unknown")

    # Step 12: Sort records chronologically
    data = data.sort_values("date_time")

    # Step 13: Reset row indexes
    data = data.reset_index(drop=True)

    # Step 14: Save cleaned dataset
    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        PROCESSED_DIR / "cleaned_traffic_data.csv"
    )

    data.to_csv(
        output_path,
        index=False
    )

    # Step 15: Display cleaning summary
    print("\nCLEANING COMPLETED!")
    print("==============================")

    print("Original dataset shape:", original_shape)
    print("Final dataset shape:", data.shape)

    print("\nRemaining missing values:")
    print(data.isnull().sum())

    print("\nTotal remaining missing values:",
          data.isnull().sum().sum())

    print("\nCleaned dataset saved at:")
    print(output_path)

    return data


if __name__ == "__main__":

    cleaned_data = clean_traffic_dataset()