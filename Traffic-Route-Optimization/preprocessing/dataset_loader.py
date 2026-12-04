# Import required libraries

from pathlib import Path
import json
import pandas as pd


# Find the main project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# Supported dataset formats
SUPPORTED_FORMATS = {
    ".csv",
    ".mat",
    ".xlsx",
    ".xls",
    ".json",
    ".geojson",
    ".parquet",
    ".vrp",
    ".txt"
}


# ============================================================
# 1. DATASET VALIDATION
# ============================================================

def validate_dataset(file_path):
    """
    Validate dataset path and file format.
    """

    file_path = Path(file_path).expanduser().resolve()

    # Check whether file exists
    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    # Check whether path is a file
    if not file_path.is_file():
        raise ValueError(
            "The provided path must be a file."
        )

    # Check file extension
    if file_path.suffix.lower() not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported dataset format: {file_path.suffix}"
        )

    return file_path


# ============================================================
# 2. CSV DATASET LOADER
# ============================================================

def load_csv(file_path):
    """
    Load CSV dataset.
    """

    return pd.read_csv(file_path)


# ============================================================
# 3. MATLAB MAT DATASET LOADER
# ============================================================

def load_mat(file_path):
    """
    Load MATLAB MAT dataset.

    Preserves:
    - NumPy arrays
    - MATLAB cell arrays
    - Sparse matrices
    - Original variable structures

    MATLAB internal metadata is excluded.
    """

    try:

        from scipy.io import loadmat

        # Load MAT file without converting its structures
        data = loadmat(
            file_path,
            squeeze_me=False,
            struct_as_record=False
        )

        # Remove MATLAB internal metadata
        data = {
            key: value
            for key, value in data.items()
            if not key.startswith("__")
        }

        if not data:
            raise ValueError(
                "MAT file does not contain any dataset variables."
            )

        return data

    except ImportError:

        raise ImportError(
            "SciPy is required to load MAT files. "
            "Install it using: pip install scipy"
        )


# ============================================================
# 4. EXCEL DATASET LOADER
# ============================================================

def load_excel(file_path):
    """
    Load Excel dataset.
    """

    return pd.read_excel(file_path)


# ============================================================
# 5. JSON DATASET LOADER
# ============================================================

def load_json(file_path):
    """
    Load JSON dataset.
    """

    with open(file_path, "r", encoding="utf-8") as file:

        return json.load(file)


# ============================================================
# 6. GEOJSON DATASET LOADER
# ============================================================

def load_geojson(file_path):
    """
    Load and validate GeoJSON dataset.
    """

    with open(file_path, "r", encoding="utf-8") as file:

        data = json.load(file)

    # Check whether data is a dictionary
    if not isinstance(data, dict):

        raise ValueError(
            "Invalid GeoJSON structure."
        )

    valid_types = {
        "FeatureCollection",
        "Feature",
        "Point",
        "MultiPoint",
        "LineString",
        "MultiLineString",
        "Polygon",
        "MultiPolygon",
        "GeometryCollection"
    }

    if data.get("type") not in valid_types:

        raise ValueError(
            "Invalid GeoJSON structure."
        )

    return data


# ============================================================
# 7. PARQUET DATASET LOADER
# ============================================================

def load_parquet(file_path):
    """
    Load Parquet dataset.
    """

    return pd.read_parquet(file_path)


# ============================================================
# 8. TEXT DATASET LOADER
# ============================================================

def load_text_dataset(file_path):
    """
    Load VRP and TXT benchmark files as raw text.
    """

    with open(
        file_path,
        "r",
        encoding="utf-8-sig"
    ) as file:

        return file.read()


# ============================================================
# 9. MAIN DATASET LOADER
# ============================================================

def load_dataset(file_path):
    """
    Load a dataset according to its file format.
    """

    file_path = validate_dataset(file_path)

    extension = file_path.suffix.lower()

    print("\nLoading dataset...")
    print("Filename:", file_path.name)
    print("Format:", extension)

    # Select appropriate loading method

    if extension == ".csv":

        data = load_csv(file_path)

    elif extension == ".mat":

        data = load_mat(file_path)

    elif extension in {".xlsx", ".xls"}:

        data = load_excel(file_path)

    elif extension == ".json":

        data = load_json(file_path)

    elif extension == ".geojson":

        data = load_geojson(file_path)

    elif extension == ".parquet":

        data = load_parquet(file_path)

    elif extension in {".vrp", ".txt"}:

        data = load_text_dataset(file_path)

    else:

        raise ValueError(
            f"No loading method available for {extension}"
        )

    print("Dataset loaded successfully!")

    return data


# ============================================================
# 10. MAT VARIABLE INFORMATION
# ============================================================

def get_mat_variable_information(value):
    """
    Return information about a MATLAB variable.

    Handles sparse matrices, NumPy arrays,
    MATLAB cell arrays and other objects.
    """

    import numpy as np

    from scipy.sparse import issparse

    information = {
        "type": type(value).__name__
    }

    # Check sparse matrix
    if issparse(value):

        information["shape"] = value.shape
        information["non_zero_values"] = value.nnz
        information["format"] = value.format

    # Check NumPy array
    elif isinstance(value, np.ndarray):

        information["shape"] = value.shape
        information["dtype"] = str(value.dtype)

        # MATLAB cell arrays commonly load as object arrays
        if value.dtype == object:

            sample_shapes = []

            for item in value.flat[:5]:

                sample_shapes.append(
                    getattr(item, "shape", type(item).__name__)
                )

            information["cell_array"] = True
            information["sample_element_shapes"] = sample_shapes

    else:

        information["value_type"] = type(value).__name__

    return information


# ============================================================
# 11. DISPLAY DATASET INFORMATION
# ============================================================

def display_dataset_information(data, file_path):
    """
    Display basic information about a loaded dataset.
    """

    print("\nDATASET INFORMATION")
    print("=" * 50)

    print("Filename:", Path(file_path).name)

    # Pandas DataFrame
    if isinstance(data, pd.DataFrame):

        print("Data type: DataFrame")
        print("Shape:", data.shape)
        print("Columns:", list(data.columns))

        print("\nFirst five rows:")
        print(data.head())

    # Dictionary (MAT, JSON, GeoJSON)
    elif isinstance(data, dict):

        print("Data type: Dictionary")

        print("\nAvailable variables:")

        for key, value in data.items():

            if Path(file_path).suffix.lower() == ".mat":

                information = get_mat_variable_information(value)

                print(f"\n{key}:")

                for info_key, info_value in information.items():

                    print(f"  {info_key}: {info_value}")

            else:

                print(
                    f"{key}: "
                    f"{getattr(value, 'shape', type(value).__name__)}"
                )

    # Text dataset
    elif isinstance(data, str):

        print("Data type: Text")
        print("Total characters:", len(data))

        print("\nFirst 500 characters:")
        print(data[:500])

    else:

        print("Data type:", type(data).__name__)


# ============================================================
# 12. LOAD MULTIPLE DATASETS
# ============================================================

def load_multiple_datasets(file_paths):
    """
    Load multiple datasets from different categories.
    """

    loaded_datasets = {}

    failed_datasets = []

    for file_path in file_paths:

        try:

            file_path = Path(file_path)

            data = load_dataset(file_path)

            loaded_datasets[file_path.name] = data

            print("Loaded:", file_path.name)

        except Exception as error:

            print("\nFailed to load:", file_path)

            print("Reason:", error)

            failed_datasets.append({

                "file": str(file_path),

                "error": str(error)

            })

    return {

        "loaded": loaded_datasets,

        "failed": failed_datasets

    }


# ============================================================
# 13. LOAD DATASETS FROM INVENTORY
# ============================================================

def load_from_inventory(inventory, category=None):
    """
    Load datasets discovered by data_collection.py.

    If category is None, load datasets from all categories.
    """

    loaded_datasets = {}

    failed_datasets = []

    selected_categories = (

        [category]

        if category is not None

        else list(inventory.keys())

    )

    for dataset_category in selected_categories:

        if dataset_category not in inventory:

            raise ValueError(
                f"Unknown dataset category: {dataset_category}"
            )

        print(
            f"\nLOADING {dataset_category.upper()} DATASETS"
        )

        print("=" * 40)

        for dataset_info in inventory[dataset_category]["datasets"]:

            file_path = Path(dataset_info["path"])

            try:

                data = load_dataset(file_path)

                loaded_datasets.setdefault(

                    dataset_category, {}

                )[file_path.name] = data

            except Exception as error:

                print("Failed:", file_path.name)

                print("Reason:", error)

                failed_datasets.append({

                    "category": dataset_category,

                    "file": str(file_path),

                    "error": str(error)

                })

    return {

        "loaded": loaded_datasets,

        "failed": failed_datasets

    }


# ============================================================
# 14. MAIN EXECUTION
# ============================================================

if __name__ == "__main__":

    print("\nMULTI-DATASET LOADER")

    print("=" * 40)

    # Import dataset inventory function
    from data_collection import get_dataset_inventory

    # Discover available datasets
    inventory = get_dataset_inventory()

    # Load all discovered datasets
    results = load_from_inventory(inventory)

    # Display information about loaded datasets
    for category, datasets in results["loaded"].items():

        for filename, data in datasets.items():

            display_dataset_information(

                data,

                filename

            )

    # Loading summary
    print("\n\nLOADING SUMMARY")

    print("=" * 40)

    total_loaded = sum(

        len(category_data)

        for category_data in results["loaded"].values()

    )

    print("Successfully loaded:", total_loaded)

    print("Failed:", len(results["failed"]))