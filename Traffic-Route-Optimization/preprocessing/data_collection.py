# Import required libraries

from pathlib import Path


# Find the main project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent


# Define dataset directories
DATASET_DIRECTORIES = {

    "traffic": [
        PROJECT_ROOT / "datasets" / "traffic" / "raw",
        PROJECT_ROOT / "datasets" / "traffic" / "external"
    ],

    "cvrp": [
        PROJECT_ROOT / "datasets" / "cvrp" / "benchmark_instances"
    ],

    "solomon": [
        PROJECT_ROOT / "datasets" / "solomon" / "vrptw_instances"
    ],

    "road_network": [
        PROJECT_ROOT / "datasets" / "road_network" / "road_data"
    ],

    "intersection": [
        PROJECT_ROOT / "datasets" / "road_network" / "intersection_data"
    ]

}


# Supported dataset formats
SUPPORTED_FORMATS = {

    ".csv",
    ".txt",
    ".vrp",
    ".json",
    ".geojson",
    ".xlsx",
    ".xls",
    ".parquet",
    ".mat"

}


# Supporting documentation formats
DOCUMENTATION_FORMATS = {

    ".docx",
    ".pdf",
    ".md"

}


def check_dataset_directories():
    """
    Check whether all required dataset directories exist.
    """

    print("\nCHECKING DATASET DIRECTORIES")
    print("=" * 45)

    missing_directories = []

    for category, directories in DATASET_DIRECTORIES.items():

        print(f"\nCategory: {category.upper()}")

        for directory in directories:

            if directory.exists():

                print("Available:", directory.relative_to(PROJECT_ROOT))

            else:

                print("Missing:", directory.relative_to(PROJECT_ROOT))

                missing_directories.append(directory)

    return missing_directories


def discover_datasets():
    """
    Automatically discover datasets from existing directories.
    """

    inventory = {}

    for category, directories in DATASET_DIRECTORIES.items():

        inventory[category] = {
            "datasets": [],
            "documentation": [],
            "unsupported": []
        }

        for directory in directories:

            if not directory.exists():
                continue

            # Search files recursively
            for file_path in directory.rglob("*"):

                if not file_path.is_file():
                    continue

                # Ignore hidden files and hidden directories
                if any(
                    part.startswith(".")
                    for part in file_path.relative_to(directory).parts
                ):
                    continue

                extension = file_path.suffix.lower()

                file_info = {
                    "name": file_path.name,
                    "path": file_path,
                    "format": extension
                }

                if extension in SUPPORTED_FORMATS:

                    inventory[category]["datasets"].append(file_info)

                elif extension in DOCUMENTATION_FORMATS:

                    inventory[category]["documentation"].append(file_info)

                else:

                    inventory[category]["unsupported"].append(file_info)

    return inventory


def display_inventory(inventory):
    """
    Display all discovered datasets category-wise.
    """

    total_datasets = 0
    total_documentation = 0
    total_unsupported = 0

    print("\n\nDATASET INVENTORY")
    print("=" * 50)

    for category, details in inventory.items():

        datasets = details["datasets"]
        documentation = details["documentation"]
        unsupported = details["unsupported"]

        print(f"\n{category.upper()}")
        print("-" * 40)

        if datasets:

            print("\nAvailable datasets:")

            for index, dataset in enumerate(datasets, start=1):

                print(
                    f"{index}. {dataset['name']} "
                    f"({dataset['format']})"
                )

                print(f"   Location: {dataset['path']}")

        else:

            print("\nNo datasets found.")

        if documentation:

            print("\nSupporting documentation:")

            for document in documentation:

                print(f"- {document['name']}")

        if unsupported:

            print("\nUnsupported files:")

            for file in unsupported:

                print(f"- {file['name']}")

        total_datasets += len(datasets)
        total_documentation += len(documentation)
        total_unsupported += len(unsupported)

    print("\n\nINVENTORY SUMMARY")
    print("=" * 50)

    print("Total datasets:", total_datasets)
    print("Total documentation files:", total_documentation)
    print("Total unsupported files:", total_unsupported)


def get_dataset_inventory():
    """
    Check directories and return the dataset inventory.
    """

    missing_directories = check_dataset_directories()

    inventory = discover_datasets()

    display_inventory(inventory)

    if missing_directories:

        print("\nWARNING:")
        print("Some dataset directories are missing.")

    return inventory


# Main execution
if __name__ == "__main__":

    print("\nTRAFFIC ROUTE OPTIMIZATION")
    print("MULTI-DATASET COLLECTION AND INVENTORY SYSTEM")

    get_dataset_inventory()