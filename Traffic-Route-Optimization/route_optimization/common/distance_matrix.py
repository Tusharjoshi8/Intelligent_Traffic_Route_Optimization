"""Build and query road-network distance matrices."""
import numpy as np


def calculate_distance_matrix(locations):
    """
    Calculate the distance between every pair of locations.

    Parameters:
        locations: Dictionary containing location coordinates.

    Returns:
        NumPy array containing pairwise distances.
    """

    location_names = list(locations.keys())

    coordinates = np.array([
        locations[name] for name in location_names
    ])

    number_of_locations = len(coordinates)

    distance_matrix = np.zeros(
        (number_of_locations, number_of_locations)
    )

    for i in range(number_of_locations):
        for j in range(number_of_locations):

            dx = coordinates[i][0] - coordinates[j][0]
            dy = coordinates[i][1] - coordinates[j][1]

            distance = np.sqrt(dx**2 + dy**2)

            distance_matrix[i][j] = distance

    return location_names, distance_matrix


if __name__ == "__main__":

    # Synthetic road-network coordinates
    locations = {
        "Depot": (0, 0),
        "A": (3, 4),
        "B": (6, 8),
        "C": (8, 2),
        "D": (2, 7)
    }

    names, matrix = calculate_distance_matrix(locations)

    print("\nDISTANCE MATRIX")
    print("=" * 50)

    print("Locations:", names)
    print("\nDistance between locations:\n")

    print(matrix.round(2))

    print("\nDistance Matrix Shape:", matrix.shape)

    print("\nDISTANCE MATRIX GENERATED SUCCESSFULLY!")