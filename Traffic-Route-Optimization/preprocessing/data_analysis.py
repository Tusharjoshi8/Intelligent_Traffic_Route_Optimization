# Import required libraries

from pathlib import Path
import numpy as np
import pandas as pd


# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

METRO_DATA_PATH = (
    PROJECT_ROOT
    / "datasets"
    / "traffic"
    / "processed"
    / "cleaned_traffic_data.csv"
)

MAT_DATA_DIRECTORY = (
    PROJECT_ROOT
    / "datasets"
    / "traffic"
    / "external"
)


# ============================================================
# 1. METRO TRAFFIC DATA ANALYSIS
# ============================================================

def analyze_traffic_data():

    print("\nMETRO TRAFFIC DATA ANALYSIS")
    print("=" * 45)

    if not METRO_DATA_PATH.exists():

        raise FileNotFoundError(
            "Cleaned Metro dataset not found. "
            "Run data_cleaning.py first."
        )

    data = pd.read_csv(
        METRO_DATA_PATH,
        keep_default_na=False
    )

    data["date_time"] = pd.to_datetime(
        data["date_time"],
        errors="coerce"
    )

    print("Dataset loaded successfully!")

    # Dataset information
    print("\n1. DATASET INFORMATION")
    print("-" * 40)

    print("Shape:", data.shape)
    print("Columns:", data.columns.tolist())

    print("\nData Types:")
    print(data.dtypes)

    # Missing values
    print("\n2. MISSING VALUES")
    print("-" * 40)

    print(data.isnull().sum())

    print(
        "Total missing values:",
        data.isnull().sum().sum()
    )

    # Duplicate records
    print("\n3. DUPLICATE RECORDS")
    print("-" * 40)

    print("Duplicates:", data.duplicated().sum())

    # Statistical summary
    print("\n4. STATISTICAL SUMMARY")
    print("-" * 40)

    print(data.describe())

    # Traffic volume statistics
    print("\n5. TRAFFIC VOLUME STATISTICS")
    print("-" * 40)

    print(data["traffic_volume"].describe())

    print(
        "Average traffic volume:",
        round(data["traffic_volume"].mean(), 2)
    )

    print(
        "Maximum traffic volume:",
        data["traffic_volume"].max()
    )

    print(
        "Minimum traffic volume:",
        data["traffic_volume"].min()
    )

    # Date range
    print("\n6. DATE RANGE")
    print("-" * 40)

    print("Start:", data["date_time"].min())
    print("End:", data["date_time"].max())

    # Weather conditions
    print("\n7. WEATHER CONDITIONS")
    print("-" * 40)

    print(data["weather_main"].value_counts())

    # Traffic by hour
    print("\n8. TRAFFIC VOLUME BY HOUR")
    print("-" * 40)

    data["hour"] = data["date_time"].dt.hour

    hourly_traffic = (
        data.groupby("hour")["traffic_volume"]
        .mean()
        .round(2)
    )

    print(hourly_traffic)

    print("Highest traffic hour:", hourly_traffic.idxmax())
    print("Lowest traffic hour:", hourly_traffic.idxmin())

    # Traffic by day
    print("\n9. TRAFFIC VOLUME BY DAY")
    print("-" * 40)

    data["day_of_week"] = data["date_time"].dt.day_of_week

    daily_traffic = (
        data.groupby("day_of_week")["traffic_volume"]
        .mean()
        .round(2)
    )

    print(daily_traffic)

    # Traffic categories
    print("\n10. TRAFFIC VOLUME CATEGORIES")
    print("-" * 40)

    data["traffic_category"] = pd.cut(
        data["traffic_volume"],
        bins=[-1, 1000, 3000, float("inf")],
        labels=["Low", "Medium", "High"]
    )

    print(data["traffic_category"].value_counts())

    # Correlation
    print("\n11. NUMERICAL FEATURE CORRELATION")
    print("-" * 40)

    numeric_data = data.select_dtypes(
        include=["number"]
    )

    print(
        numeric_data.corr()["traffic_volume"]
        .sort_values(ascending=False)
        .round(3)
    )

    print("\nMETRO ANALYSIS COMPLETED!")


# ============================================================
# 2. MAT DATASET LOADING
# ============================================================

def load_mat_analysis_data():
    
    from scipy.io import loadmat

    # Find MAT files inside the external traffic directory
    if not MAT_DATA_DIRECTORY.exists():

        raise FileNotFoundError(
            f"External traffic directory not found: "
            f"{MAT_DATA_DIRECTORY}"
        )

    mat_files = list(
        MAT_DATA_DIRECTORY.rglob("traffic_dataset.mat")
    )

    if not mat_files:

        raise FileNotFoundError(
            "traffic_dataset.mat was not found inside: "
            f"{MAT_DATA_DIRECTORY}"
        )

    if len(mat_files) > 1:

        raise ValueError(
            "Multiple traffic_dataset.mat files found. "
            "Keep only the intended dataset or specify its path."
        )

    mat_file_path = mat_files[0]

    print("MAT dataset found:", mat_file_path)

    data = loadmat(
        mat_file_path,
        squeeze_me=False,
        struct_as_record=False
    )

    # Remove MATLAB internal metadata
    data = {
        key: value
        for key, value in data.items()
        if not key.startswith("__")
    }

    required_variables = {
        "tra_X_tr",
        "tra_Y_tr",
        "tra_X_te",
        "tra_Y_te",
        "tra_adj_mat"
    }

    missing_variables = (
        required_variables - set(data.keys())
    )

    if missing_variables:

        raise ValueError(
            f"Missing MAT variables: {missing_variables}"
        )

    return data


# ============================================================
# 3. VALIDATE MAT INPUT SAMPLES
# ============================================================

def validate_mat_samples(samples, dataset_name):

    print(f"\n{dataset_name} SAMPLE VALIDATION")
    print("-" * 45)

    if samples.ndim != 2 or samples.shape[0] != 1:

        raise ValueError(
            f"{dataset_name} must have shape (1, number_of_samples). "
            f"Received: {samples.shape}"
        )

    sample_count = samples.shape[1]

    valid_samples = 0
    invalid_samples = 0

    all_values = []

    for index, sample in enumerate(samples.flat):

        # Check sample shape
        if not hasattr(sample, "shape") or sample.shape != (36, 48):

            invalid_samples += 1

            print(
                f"Invalid sample {index}: "
                f"{getattr(sample, 'shape', 'No shape')}"
            )

            continue

        # Convert sparse matrix only for inspection
        if hasattr(sample, "toarray"):

            sample = sample.toarray()

        sample = np.asarray(sample)

        if not np.issubdtype(sample.dtype, np.number):

            invalid_samples += 1
            continue

        # Check missing and infinite values
        if not np.isfinite(sample).all():

            invalid_samples += 1
            continue

        valid_samples += 1

        all_values.append(sample)

    print("Total samples:", sample_count)
    print("Valid samples:", valid_samples)
    print("Invalid samples:", invalid_samples)

    if all_values:

        all_values = np.stack(all_values)

        print("Combined shape:", all_values.shape)

        print("Minimum value:", np.min(all_values))
        print("Maximum value:", np.max(all_values))
        print("Mean value:", np.mean(all_values))
        print("Standard deviation:", np.std(all_values))

    return valid_samples, invalid_samples


# ============================================================
# 4. TARGET DATA ANALYSIS
# ============================================================

def analyze_mat_targets(targets, dataset_name):

    print(f"\n{dataset_name} TARGET ANALYSIS")
    print("-" * 45)

    targets = np.asarray(targets)

    print("Target shape:", targets.shape)
    print("Data type:", targets.dtype)

    if targets.ndim != 2 or targets.shape[0] != 36:

        raise ValueError(
            f"{dataset_name} targets must have 36 sensor rows."
        )

    finite_mask = np.isfinite(targets)

    print("Total target values:", targets.size)
    print("Missing or infinite values:", (~finite_mask).sum())

    if not finite_mask.all():

        print("WARNING: Invalid target values detected.")

        return

    print("Minimum:", np.min(targets))
    print("Maximum:", np.max(targets))
    print("Mean:", np.mean(targets))
    print("Standard deviation:", np.std(targets))

    # Sensor-wise target statistics
    print("\nSensor-wise average target values:")

    sensor_means = np.mean(targets, axis=1)

    print("Minimum sensor mean:", np.min(sensor_means))
    print("Maximum sensor mean:", np.max(sensor_means))


# ============================================================
# 5. FEATURE COLUMN ANALYSIS
# ============================================================

def analyze_mat_features(samples):

    print("\nFEATURE COLUMN ANALYSIS")
    print("-" * 45)

    # Select first sample
    first_sample = samples[0, 0]

    if hasattr(first_sample, "toarray"):

        first_sample = first_sample.toarray()

    first_sample = np.asarray(first_sample)

    print("First sample shape:", first_sample.shape)
    print("Number of sensors:", first_sample.shape[0])
    print("Number of features:", first_sample.shape[1])

    print("\nColumn-wise statistics:")

    for column in range(first_sample.shape[1]):

        values = first_sample[:, column]

        print(
            f"Column {column + 1:02d}: "
            f"Min={np.min(values):.4f}, "
            f"Max={np.max(values):.4f}, "
            f"Mean={np.mean(values):.4f}, "
            f"Std={np.std(values):.4f}"
        )

    # Check constant columns in the first sample
    constant_columns = []

    for column in range(first_sample.shape[1]):

        if np.all(
            first_sample[:, column] == first_sample[0, column]
        ):

            constant_columns.append(column + 1)

    print("\nConstant columns in first sample:")

    print(
        constant_columns
        if constant_columns
        else "None"
    )

    print(
        "\nNote: These statistics describe the first sample, "
        "not the complete dataset."
    )


# ============================================================
# 6. SENSOR ADJACENCY MATRIX ANALYSIS
# ============================================================

def analyze_adjacency_matrix(adjacency):

    print("\nSENSOR ADJACENCY MATRIX ANALYSIS")
    print("-" * 45)

    adjacency = np.asarray(adjacency)

    print("Shape:", adjacency.shape)
    print("Data type:", adjacency.dtype)

    if adjacency.shape != (36, 36):

        raise ValueError(
            "Expected adjacency matrix shape (36, 36)."
        )

    print(
        "Symmetric:",
        np.array_equal(adjacency, adjacency.T)
    )

    print(
        "Diagonal values:",
        np.diag(adjacency)
    )

    # Identify connections
    connection_mask = adjacency != 0

    directed_connections = int(
        np.count_nonzero(connection_mask)
    )

    print(
        "Non-zero entries:",
        directed_connections
    )

    if np.array_equal(adjacency, adjacency.T):

        undirected_connections = int(
            np.count_nonzero(
                np.triu(connection_mask, k=1)
            )
        )

        print(
            "Undirected sensor connections:",
            undirected_connections
        )

    # Sensor degrees
    sensor_degrees = np.count_nonzero(
        connection_mask,
        axis=1
    )

    print("\nSensor connection counts:")

    for sensor, degree in enumerate(sensor_degrees):

        print(
            f"Sensor {sensor + 1}: {degree} connections"
        )

    isolated_sensors = np.where(
        sensor_degrees == 0
    )[0]

    print(
        "\nIsolated sensors:",
        (isolated_sensors + 1).tolist()
    )

    print(
        "Total isolated sensors:",
        len(isolated_sensors)
    )


# ============================================================
# 7. COMPLETE MAT TRAFFIC DATA ANALYSIS
# ============================================================

def analyze_mat_traffic_data():

    print("\nSPATIAL-TEMPORAL MAT TRAFFIC ANALYSIS")
    print("=" * 50)

    data = load_mat_analysis_data()

    print("MAT dataset loaded successfully!")

    # Training input
    train_samples = data["tra_X_tr"]

    # Testing input
    test_samples = data["tra_X_te"]

    # Training target
    train_targets = data["tra_Y_tr"]

    # Testing target
    test_targets = data["tra_Y_te"]

    # Adjacency matrix
    adjacency = data["tra_adj_mat"]

    # Dataset overview
    print("\n1. DATASET OVERVIEW")
    print("-" * 45)

    print("Training input:", train_samples.shape)
    print("Training targets:", train_targets.shape)

    print("Testing input:", test_samples.shape)
    print("Testing targets:", test_targets.shape)

    print("Adjacency matrix:", adjacency.shape)

    # Validate training samples
    train_valid, train_invalid = validate_mat_samples(
        train_samples,
        "TRAINING"
    )

    # Validate testing samples
    test_valid, test_invalid = validate_mat_samples(
        test_samples,
        "TESTING"
    )

    # Validate training targets
    analyze_mat_targets(
        train_targets,
        "TRAINING"
    )

    # Validate testing targets
    analyze_mat_targets(
        test_targets,
        "TESTING"
    )

    # Feature analysis
    if train_valid > 0:

        analyze_mat_features(train_samples)

    # Sensor connectivity
    analyze_adjacency_matrix(adjacency)

    # Final summary
    print("\nMAT DATA ANALYSIS SUMMARY")
    print("=" * 50)

    print("Valid training samples:", train_valid)
    print("Invalid training samples:", train_invalid)

    print("Valid testing samples:", test_valid)
    print("Invalid testing samples:", test_invalid)

    if train_valid == train_samples.shape[1] and \
       test_valid == test_samples.shape[1]:

        print("\nAll input samples passed validation.")

    else:

        print("\nWARNING: Some input samples failed validation.")

    print("\nMAT DATA ANALYSIS COMPLETED!")


# ============================================================
# 8. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    # Analyze Metro dataset
    analyze_traffic_data()

    # Analyze spatial-temporal MAT dataset
    analyze_mat_traffic_data()