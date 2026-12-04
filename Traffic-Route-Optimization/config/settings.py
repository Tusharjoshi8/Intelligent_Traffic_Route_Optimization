"""Project configuration settings."""
"""Central configuration settings for the traffic optimization project."""

from pathlib import Path


# ==========================================
# PROJECT DIRECTORIES
# ==========================================

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_DIR = PROJECT_ROOT / "datasets"
TRAFFIC_DATA_DIR = DATASET_DIR / "traffic"
PROCESSED_DATA_DIR = TRAFFIC_DATA_DIR / "processed"

CVRP_DATA_DIR = DATASET_DIR / "cvrp" / "benchmark_instances"
SOLOMON_DATA_DIR = DATASET_DIR / "solomon" / "vrptw_instances"

ROAD_DATA_DIR = DATASET_DIR / "road_network" / "road_data"
INTERSECTION_DATA_DIR = (
    DATASET_DIR / "road_network" / "intersection_data"
)


# ==========================================
# MACHINE LEARNING PATHS
# ==========================================

ML_DIR = PROJECT_ROOT / "machine_learning"
MODEL_DIR = ML_DIR / "models"

TRAFFIC_MODEL_PATH = MODEL_DIR / "traffic_model.json"
MODEL_METADATA_PATH = MODEL_DIR / "model_metadata.json"

TRAIN_DATA_PATH = (
    PROCESSED_DATA_DIR / "model_data" / "train_data.csv"
)

TEST_DATA_PATH = (
    PROCESSED_DATA_DIR / "model_data" / "test_data.csv"
)


# ==========================================
# TRAFFIC DATA PATHS
# ==========================================

RAW_TRAFFIC_DATA_PATH = (
    TRAFFIC_DATA_DIR
    / "raw"
    / "Metro_Interstate_Traffic_Volume.csv"
)

CLEANED_TRAFFIC_DATA_PATH = (
    PROCESSED_DATA_DIR / "cleaned_traffic_data.csv"
)

ENGINEERED_TRAFFIC_DATA_PATH = (
    PROCESSED_DATA_DIR / "engineered_traffic_data.csv"
)


# ==========================================
# MODEL CONFIGURATION
# ==========================================

RANDOM_STATE = 42

TRAIN_TEST_SPLIT = 0.80

TARGET_COLUMN = "traffic_volume"


# ==========================================
# PROJECT INFORMATION
# ==========================================

PROJECT_NAME = "Traffic Vehicle Route Optimization for Smart City"

PROJECT_VERSION = "1.0.0"