"""Evaluate route solution fitness."""
import numpy as np


def calculate_route_distance(route, distance_matrix):
    """
    Calculate the total distance travelled along a route.

    route: List of location indexes.
    distance_matrix: Matrix containing distances between locations.
    """

    total_distance = 0

    for i in range(len(route) - 1):

        current_location = route[i]
        next_location = route[i + 1]

        if current_location >= len(distance_matrix) or next_location >= len(distance_matrix):
            raise ValueError("Route contains an invalid location index.")

        distance = distance_matrix[current_location][next_location]

        total_distance += distance

    return total_distance


if __name__ == "__main__":

    # Example distance matrix for one depot and four customers.
    distance_matrix = np.array([
        [0, 5, 10, 8.25, 7.28],
        [5, 0, 5, 5.39, 3.16],
        [10, 5, 0, 6.32, 4.12],
        [8.25, 5.39, 6.32, 0, 7.81],
        [7.28, 3.16, 4.12, 7.81, 0]
    ])

    route = [0, 1, 2, 3, 4, 0]

    total_distance = calculate_route_distance(
        route,
        distance_matrix
    )

    print("\nROUTE FITNESS FUNCTION")
    print("=" * 45)

    print("Route:", " -> ".join(map(str, route)))

    print("\nTotal Route Distance:", round(total_distance, 2))

    print("\nFITNESS FUNCTION EXECUTED SUCCESSFULLY!")