"""Build and query travel-time matrices."""
import numpy as np

from distance_matrix import calculate_distance_matrix


def calculate_travel_time_matrix(distance_matrix, average_speed=30):
    """
    Calculate travel time between locations.

    Parameters:
        distance_matrix: Pairwise distance matrix (km).
        average_speed: Average vehicle speed (km/hour).

    Returns:
        Travel time matrix in minutes.
    """

    if average_speed <= 0:
        raise ValueError("Average speed must be greater than zero.")

    travel_time_matrix = (
        distance_matrix / average_speed
    ) * 60

    return travel_time_matrix


if __name__ == "__main__":

    # Synthetic coordinates (treated as kilometres)
    locations = {
        "Depot": (0, 0),
        "A": (3, 4),
        "B": (6, 8),
        "C": (8, 2),
        "D": (2, 7)
    }

    # Generate distance matrix
    names, distance_matrix = calculate_distance_matrix(locations)

    # Assume average vehicle speed of 30 km/hour
    average_speed = 30

    # Generate travel time matrix
    time_matrix = calculate_travel_time_matrix(
        distance_matrix,
        average_speed
    )

    print("\nTRAVEL TIME MATRIX")
    print("=" * 50)

    print("Locations:", names)
    print("\nAverage Vehicle Speed:", average_speed, "km/hour")

    print("\nTravel Time Between Locations (minutes):\n")

    print(time_matrix.round(2))

    print("\nTravel Time Matrix Shape:", time_matrix.shape)

    print("\nTRAVEL TIME MATRIX GENERATED SUCCESSFULLY!")