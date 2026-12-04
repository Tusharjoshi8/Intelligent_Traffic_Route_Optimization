"""Reusable traffic prediction module using a trained XGBoost model."""

import json
import pandas as pd
from pathlib import Path
from xgboost import XGBRegressor


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_DIR = PROJECT_ROOT / "machine_learning" / "models"

MODEL_PATH = MODEL_DIR / "traffic_model.json"
METADATA_PATH = MODEL_DIR / "model_metadata.json"


class TrafficPredictor:
    """Load a trained model and predict traffic volume."""

    def __init__(self):

        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                f"Trained model not found: {MODEL_PATH}. "
                "Train the model first."
            )

        if not METADATA_PATH.exists():
            raise FileNotFoundError(
                f"Model metadata not found: {METADATA_PATH}."
            )

        # Load model metadata
        with open(METADATA_PATH, "r") as file:
            self.metadata = json.load(file)

        self.feature_names = self.metadata["features"]

        # Load trained XGBoost model
        self.model = XGBRegressor()
        self.model.load_model(str(MODEL_PATH))

        print("Traffic prediction model loaded successfully!")

    def predict(self, input_data):
        """
        Predict traffic volume for one or multiple records.

        input_data:
            pandas DataFrame containing the model input features.

        Returns:
            numpy array containing predicted traffic volumes.
        """

        if not isinstance(input_data, pd.DataFrame):
            raise TypeError("Input must be a pandas DataFrame.")

        missing_features = [
            feature
            for feature in self.feature_names
            if feature not in input_data.columns
        ]

        if missing_features:
            raise ValueError(
                f"Missing required features: {missing_features}"
            )

        # Arrange features in the exact training order
        input_data = input_data[self.feature_names].copy()

        if input_data.empty:
            raise ValueError("Input data cannot be empty.")

        if input_data.isnull().any().any():
            raise ValueError("Input data contains missing values.")

        predictions = self.model.predict(input_data)

        return predictions

    def predict_single(self, input_data):
        """Predict traffic volume for a single record."""

        if len(input_data) != 1:
            raise ValueError(
                "predict_single() requires exactly one input record."
            )

        return float(self.predict(input_data)[0])

    def get_model_information(self):
        """Return information about the trained model."""

        return self.metadata


if __name__ == "__main__":

    predictor = TrafficPredictor()

    # Load prepared test data for demonstration
    TEST_PATH = (
        PROJECT_ROOT
        / "datasets"
        / "traffic"
        / "processed"
        / "model_data"
        / "test_data.csv"
    )

    if not TEST_PATH.exists():
        raise FileNotFoundError(
            f"Testing dataset not found: {TEST_PATH}"
        )

    test_data = pd.read_csv(TEST_PATH)

    X_test = test_data.drop(columns=["traffic_volume"])

    # Predict the first five records
    sample = X_test.head(5)

    predictions = predictor.predict(sample)

    print("\nTRAFFIC PREDICTION RESULTS")
    print("====================================")

    for index, prediction in enumerate(predictions):

        print(
            f"Record {index + 1}: "
            f"Predicted Traffic Volume = {prediction:.2f}"
        )