"""Compare different machine learning algorithms for traffic prediction."""

import time
from pathlib import Path

import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from xgboost import XGBRegressor
from config.settings import TEST_DATA_PATH, TRAIN_DATA_PATH


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULT_PATH = PROJECT_ROOT / "evaluation" / "traffic_algorithm_comparison.csv"

TARGET = "traffic_volume"


def load_data():
    """Load the existing prepared training and testing datasets."""

    if not TRAIN_DATA_PATH.exists() or not TEST_DATA_PATH.exists():
        raise FileNotFoundError(
            "Prepared training/testing datasets not found. "
            f"Expected files at {TRAIN_DATA_PATH} and {TEST_DATA_PATH}."
        )

    train_data = pd.read_csv(TRAIN_DATA_PATH)
    test_data = pd.read_csv(TEST_DATA_PATH)

    X_train = train_data.drop(columns=[TARGET])
    y_train = train_data[TARGET]

    X_test = test_data.drop(columns=[TARGET])
    y_test = test_data[TARGET]

    # Ensure identical feature columns and ordering.
    if list(X_train.columns) != list(X_test.columns):
        raise ValueError("Training and testing features do not match.")

    return X_train, X_test, y_train, y_test


def get_algorithms():
    """Create the algorithms to be compared."""

    return {
        "XGBoost": XGBRegressor(
            n_estimators=400,
            learning_rate=0.05,
            max_depth=8,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            eval_metric="rmse",
            random_state=42,
            n_jobs=-1
        ),

        "Random Forest": RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ),

        "Gradient Boosting": GradientBoostingRegressor(
            n_estimators=100,
            learning_rate=0.1,
            max_depth=3,
            random_state=42
        ),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=10,
            random_state=42
        )
    }


def compare_algorithms():
    """Train and evaluate all algorithms on the same datasets."""

    X_train, X_test, y_train, y_test = load_data()

    algorithms = get_algorithms()
    results = []

    print("\nTRAFFIC PREDICTION ALGORITHM COMPARISON")
    print("=" * 65)

    print(f"Training samples: {len(X_train)}")
    print(f"Testing samples:  {len(X_test)}")
    print(f"Input features:   {X_train.shape[1]}")

    for name, model in algorithms.items():

        print(f"\nTraining {name}...")

        # Training time
        start_time = time.perf_counter()
        model.fit(X_train, y_train)
        training_time = time.perf_counter() - start_time

        # Prediction time
        start_time = time.perf_counter()
        predictions = model.predict(X_test)
        prediction_time = time.perf_counter() - start_time

        # Evaluation metrics
        mae = mean_absolute_error(y_test, predictions)
        rmse = mean_squared_error(y_test, predictions) ** 0.5
        r2 = r2_score(y_test, predictions)

        results.append({
            "Algorithm": name,
            "MAE": mae,
            "RMSE": rmse,
            "R2": r2,
            "Training Time (seconds)": training_time,
            "Prediction Time (seconds)": prediction_time
        })

        print(f"MAE:             {mae:.4f}")
        print(f"RMSE:            {rmse:.4f}")
        print(f"R2 Score:        {r2:.4f}")
        print(f"Training Time:   {training_time:.4f} seconds")
        print(f"Prediction Time: {prediction_time:.4f} seconds")

    # Create comparison table
    results_df = pd.DataFrame(results)

    results_df = results_df.sort_values(
        by="RMSE",
        ascending=True
    ).reset_index(drop=True)

    RESULT_PATH.parent.mkdir(parents=True, exist_ok=True)
    results_df.to_csv(RESULT_PATH, index=False)

    print("\nFINAL COMPARISON")
    print("=" * 65)
    print(results_df.to_string(index=False))

    print(f"\nResults saved to: {RESULT_PATH}")

    print(
        f"\nBest algorithm based on RMSE: "
        f"{results_df.iloc[0]['Algorithm']}"
    )

    return results_df


if __name__ == "__main__":
    compare_algorithms()