import numpy as np


class TabuSearch:

    def __init__(
        self,
        distance_matrix,
        initial_route,
        max_iterations=50,
        tabu_tenure=5
    ):

        self.distance_matrix = np.array(distance_matrix)

        self.current_route = initial_route.copy()
        self.best_route = initial_route.copy()

        self.max_iterations = max_iterations
        self.tabu_tenure = tabu_tenure

        self.tabu_list = []

        self.best_distance = self.calculate_distance(
            self.best_route
        )

        self.history = []

    def calculate_distance(self, route):

        total_distance = 0

        for i in range(len(route) - 1):

            current = route[i]
            next_location = route[i + 1]

            total_distance += self.distance_matrix[
                current
            ][next_location]

        return total_distance

    def generate_neighbors(self, route):

        neighbors = []

        for i in range(1, len(route) - 2):

            for j in range(i + 1, len(route) - 1):

                new_route = route.copy()

                new_route[i], new_route[j] = (
                    new_route[j],
                    new_route[i]
                )

                neighbors.append(new_route)

        return neighbors

    def optimize(self):

        print("\nTABU SEARCH OPTIMIZATION")
        print("=" * 50)

        for iteration in range(1, self.max_iterations + 1):

            neighbors = self.generate_neighbors(
                self.current_route
            )

            best_candidate = None
            best_candidate_distance = float("inf")

            for neighbor in neighbors:

                neighbor_key = tuple(neighbor)

                distance = self.calculate_distance(neighbor)

                # Check whether the route is in the Tabu List
                is_tabu = neighbor_key in self.tabu_list

                # Aspiration criterion:
                # Allow a tabu route if it improves global best.
                if is_tabu and distance >= self.best_distance:
                    continue

                if distance < best_candidate_distance:

                    best_candidate = neighbor
                    best_candidate_distance = distance

            if best_candidate is None:
                print("No admissible neighbor found.")
                break

            # Store the previous route in Tabu List
            previous_route = tuple(self.current_route)

            self.tabu_list.append(previous_route)

            # Keep Tabu List within tenure
            if len(self.tabu_list) > self.tabu_tenure:
                self.tabu_list.pop(0)

            # Move to selected candidate
            self.current_route = best_candidate.copy()

            # Update global best solution
            if best_candidate_distance < self.best_distance:

                self.best_route = best_candidate.copy()

                self.best_distance = best_candidate_distance

            self.history.append(self.best_distance)

            if iteration % 10 == 0:

                print(
                    f"Iteration: {iteration} | "
                    f"Best Distance: {self.best_distance:.2f}"
                )

        print("\nOPTIMIZATION COMPLETED!")

        return self.best_route, self.best_distance


if __name__ == "__main__":

    # Synthetic distance matrix
    distance_matrix = [
        [0, 5, 10, 8.25, 7.28],
        [5, 0, 5, 5.39, 3.16],
        [10, 5, 0, 6.32, 4.12],
        [8.25, 5.39, 6.32, 0, 7.81],
        [7.28, 3.16, 4.12, 7.81, 0]
    ]

    initial_route = [0, 1, 2, 3, 4, 0]

    tabu_search = TabuSearch(
        distance_matrix=distance_matrix,
        initial_route=initial_route,
        max_iterations=50,
        tabu_tenure=5
    )

    best_route, best_distance = tabu_search.optimize()

    print("\nFINAL RESULTS")
    print("=" * 50)

    print(
        "Initial Route:",
        " -> ".join(map(str, initial_route))
    )

    print(
        "Best Route:",
        " -> ".join(map(str, best_route))
    )

    print("Initial Distance:", round(
        tabu_search.calculate_distance(initial_route), 2
    ))

    print("Optimized Distance:", round(best_distance, 2))

    print("Tabu List Size:", len(tabu_search.tabu_list))

    print("\nTABU SEARCH EXECUTED SUCCESSFULLY!")