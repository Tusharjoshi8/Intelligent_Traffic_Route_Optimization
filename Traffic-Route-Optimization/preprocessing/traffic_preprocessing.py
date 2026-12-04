"""Prepare traffic data for machine learning."""

import pandas as pd
import numpy as np
from pathlib import Path

from .data_cleaning import clean_traffic_dataset
from .feature_engineering import engineer_traffic_features


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_DIR = (
    PROJECT_ROOT
    / "datasets"
    / "traffic"
    / "processed"
)

ENGINEERED_DATA_PATH = (
    PROCESSED_DIR / "engineered_traffic_data.csv"
)


# Machine learning target
TARGET_COLUMN = "traffic_volume"


# Numerical input features
NUMERICAL_FEATURES = [
    "temp",
    "rain_1h",
    "snow_1h",
    "clouds_all",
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


# Categorical input features
CATEGORICAL_FEATURES = [
    "weather_main"
]


def validate_input_data(data):

    print("\nVALIDATING INPUT DATA")
    print("==============================")

    required_columns = (
        NUMERICAL_FEATURES
        + CATEGORICAL_FEATURES
        + [TARGET_COLUMN, "date_time"]
    )

    missing_columns = [
        column
        for column in required_columns
        if column not in data.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    # Validate timestamps
    data["date_time"] = pd.to_datetime(
        data["date_time"],
        errors="coerce"
    )

    if data["date_time"].isna().any():
        raise ValueError(
            "Invalid timestamps found in dataset."
        )

    # Validate numerical features
    data[NUMERICAL_FEATURES] = (
        data[NUMERICAL_FEATURES]
        .apply(pd.to_numeric, errors="coerce")
    )

    if data[NUMERICAL_FEATURES].isna().any().any():
        raise ValueError(
            "Missing or invalid numerical feature values found."
        )

    # Check infinite values
    if not np.isfinite(
        data[NUMERICAL_FEATURES].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Infinite values found in numerical features."
        )

    # Validate target
    data[TARGET_COLUMN] = pd.to_numeric(
        data[TARGET_COLUMN],
        errors="coerce"
    )

    if data[TARGET_COLUMN].isna().any():
        raise ValueError(
            "Invalid values found in traffic_volume."
        )

    if not np.isfinite(data[TARGET_COLUMN]).all():
        raise ValueError(
            "Infinite target values found."
        )

    # Validate categorical features
    for column in CATEGORICAL_FEATURES:

        data[column] = (
            data[column]
            .astype(str)
            .str.strip()
        )

        if data[column].eq("").any():
            raise ValueError(
                f"Empty categorical values found in {column}."
            )

    # Verify chronological ordering
    if not data["date_time"].is_monotonic_increasing:
        raise ValueError(
            "Dataset is not sorted chronologically."
        )

    print("Required columns verified.")
    print("Numerical features validated.")
    print("Categorical features validated.")
    print("Target variable validated.")
    print("Chronological ordering verified.")

    return data


def encode_categorical_features(
    X_train,
    X_test
):

    print("\nENCODING CATEGORICAL FEATURES")
    print("==============================")

    # Encode training data
    X_train = pd.get_dummies(
        X_train,
        columns=CATEGORICAL_FEATURES,
        dtype=int
    )

    # Encode testing data
    X_test = pd.get_dummies(
        X_test,
        columns=CATEGORICAL_FEATURES,
        dtype=int
    )

    # Align testing columns with training columns
    X_train, X_test = X_train.align(
        X_test,
        join="left",
        axis=1,
        fill_value=0
    )

    print("Categorical encoding completed.")
    print("Training features:", X_train.shape[1])
    print("Testing features:", X_test.shape[1])

    return X_train, X_test


def validate_prepared_data(
    X_train,
    X_test,
    y_train,
    y_test,
    train_data,
    test_data
):

    print("\nVALIDATING PREPARED DATA")
    print("==============================")

    # Check matching feature columns
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError(
            "Training and testing features do not match."
        )

    print("Training and testing features match.")

    # Check target separation
    if TARGET_COLUMN in X_train.columns:
        raise ValueError(
            "Target leakage detected in training features."
        )

    if TARGET_COLUMN in X_test.columns:
        raise ValueError(
            "Target leakage detected in testing features."
        )

    print("Target variable is separate from input features.")

    # Check record counts
    if len(X_train) != len(y_train):
        raise ValueError(
            "Training feature and target counts do not match."
        )

    if len(X_test) != len(y_test):
        raise ValueError(
            "Testing feature and target counts do not match."
        )

    print("Feature and target record counts match.")

    # Check chronological separation
    if (
        train_data["date_time"].max()
        >= test_data["date_time"].min()
    ):
        raise ValueError(
            "Training and testing time periods overlap."
        )

    print("Training and testing periods are separated.")

    # Check missing and infinite values
    for name, features, targets in [
        ("Training", X_train, y_train),
        ("Testing", X_test, y_test)
    ]:

        if features.isna().any().any():
            raise ValueError(
                f"Missing values found in {name} features."
            )

        if not np.isfinite(
            features.to_numpy(dtype=float)
        ).all():
            raise ValueError(
                f"Infinite values found in {name} features."
            )

        if not np.isfinite(targets.to_numpy(dtype=float)).all():
            raise ValueError(
                f"Infinite values found in {name} target."
            )

    print("Missing and infinite values check passed.")
    print("Prepared dataset validation successful!")


def prepare_traffic_data():

    print("\nTRAFFIC DATA PREPROCESSING")
    print("==============================")

    # Step 1: Run data cleaning
    print("\nSTEP 1: DATA CLEANING")

    clean_traffic_dataset()

    # Step 2: Run feature engineering
    print("\nSTEP 2: FEATURE ENGINEERING")

    engineer_traffic_features()

    # Step 3: Load engineered dataset
    print("\nSTEP 3: LOADING ENGINEERED DATA")

    if not ENGINEERED_DATA_PATH.exists():
        raise FileNotFoundError(
            "Engineered traffic dataset not found."
        )

    data = pd.read_csv(
        ENGINEERED_DATA_PATH,
        keep_default_na=False
    )

    print("Dataset shape:", data.shape)

    # Step 4: Validate input data
    print("\nSTEP 4: VALIDATING INPUT FEATURES")

    data = validate_input_data(data)

    # Step 5: Select input features and target
    print("\nSTEP 5: SELECTING FEATURES")

    X = data[
        NUMERICAL_FEATURES + CATEGORICAL_FEATURES
    ].copy()

    y = data[TARGET_COLUMN].copy()

    print("Input features shape:", X.shape)
    print("Target shape:", y.shape)

    # Step 6: Chronological train-test split
    print("\nSTEP 6: CHRONOLOGICAL TRAIN-TEST SPLIT")

    split_index = int(len(X) * 0.80)

    X_train = X.iloc[:split_index].copy()
    X_test = X.iloc[split_index:].copy()

    y_train = y.iloc[:split_index].copy()
    y_test = y.iloc[split_index:].copy()

    train_data = data.iloc[:split_index].copy()
    test_data = data.iloc[split_index:].copy()

    print("Training records:", len(X_train))
    print("Testing records:", len(X_test))

    print(
        "Training period:",
        train_data["date_time"].min(),
        "to",
        train_data["date_time"].max()
    )

    print(
        "Testing period:",
        test_data["date_time"].min(),
        "to",
        test_data["date_time"].max()
    )

    # Step 7: Encode categorical features
    X_train, X_test = encode_categorical_features(
        X_train,
        X_test
    )

    # Step 8: Validate prepared datasets
    validate_prepared_data(
        X_train,
        X_test,
        y_train,
        y_test,
        train_data,
        test_data
    )

    # Step 9: Combine features and target
    train_data = X_train.copy()
    train_data[TARGET_COLUMN] = y_train.to_numpy()

    test_data = X_test.copy()
    test_data[TARGET_COLUMN] = y_test.to_numpy()

    # Step 10: Save prepared datasets
    print("\nSTEP 10: SAVING PREPARED DATA")

    PROCESSED_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    train_path = (
        PROCESSED_DIR / "train_traffic_data.csv"
    )

    test_path = (
        PROCESSED_DIR / "test_traffic_data.csv"
    )

    train_data.to_csv(
        train_path,
        index=False
    )

    test_data.to_csv(
        test_path,
        index=False
    )

    # Step 11: Display final results
    print("\nPREPROCESSING COMPLETED!")
    print("==============================")

    print("Training dataset shape:", train_data.shape)
    print("Testing dataset shape:", test_data.shape)

    print("\nTotal input features:", X_train.shape[1])

    print("\nTraining data saved at:")
    print(train_path)

    print("\nTesting data saved at:")
    print(test_path)

    return X_train, X_test, y_train, y_test


if __name__ == "__main__":

    prepare_traffic_data()