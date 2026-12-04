"""Ant colony optimization for route optimization."""
import numpy as np

from route_optimization.common.fitness_function import (
    calculate_route_distance
)

from route_optimization.common.route_validator import (
    validate_route
)


class AntColonyOptimization:

    def __init__(
        self,
        distance_matrix,
        number_of_ants=10,
        max_iterations=100,
        alpha=1.0,
        beta=2.0,
        evaporation_rate=0.5,
        Q=100
    ):

        self.distance_matrix = np.array(
            distance_matrix,
            dtype=float
        )

        self.number_of_locations = len(
            self.distance_matrix
        )

        self.number_of_customers = (
            self.number_of_locations - 1
        )

        self.number_of_ants = number_of_ants
        self.max_iterations = max_iterations

        self.alpha = alpha
        self.beta = beta

        self.evaporation_rate = evaporation_rate
        self.Q = Q

        # Initialize pheromone matrix
        self.pheromone = np.ones(
            (
                self.number_of_locations,
                self.number_of_locations
            )
        )

        # Calculate heuristic information
        self.heuristic = np.zeros_like(
            self.distance_matrix
        )

        for i in range(self.number_of_locations):

            for j in range(self.number_of_locations):

                if i != j and self.distance_matrix[i][j] > 0:

                    self.heuristic[i][j] = (
                        1 / self.distance_matrix[i][j]
                    )

        self.best_route = None
        self.best_distance = float("inf")

        self.history = []

    def calculate_probabilities(
        self,
        current_location,
        unvisited_customers
    ):

        probabilities = []

        for customer in unvisited_customers:

            pheromone_value = (
                self.pheromone[
                    current_location
                ][customer] ** self.alpha
            )

            heuristic_value = (
                self.heuristic[
                    current_location
                ][customer] ** self.beta
            )

            probability = (
                pheromone_value * heuristic_value
            )

            probabilities.append(probability)

        probabilities = np.array(probabilities)

        total = probabilities.sum()

        if total == 0:

            return np.ones(
                len(unvisited_customers)
            ) / len(unvisited_customers)

        return probabilities / total

    def construct_route(self):

        route = [0]

        unvisited_customers = list(
            range(1, self.number_of_locations)
        )

        current_location = 0

        while unvisited_customers:

            probabilities = self.calculate_probabilities(
                current_location,
                unvisited_customers
            )

            next_customer = np.random.choice(
                unvisited_customers,
                p=probabilities
            )

            route.append(next_customer)

            unvisited_customers.remove(
                next_customer
            )

            current_location = next_customer

        route.append(0)

        return route

    def update_pheromones(self, ant_routes):

        # Evaporation
        self.pheromone *= (
            1 - self.evaporation_rate
        )

        # Deposit pheromones
        for route, distance in ant_routes:

            if distance <= 0:
                continue

            pheromone_deposit = (
                self.Q / distance
            )

            for i in range(len(route) - 1):

                current = route[i]
                next_location = route[i + 1]

                self.pheromone[
                    current
                ][next_location] += pheromone_deposit

                self.pheromone[
                    next_location
                ][current] += pheromone_deposit

    def optimize(self):

        print("\nANT COLONY OPTIMIZATION")
        print("=" * 50)

        for iteration in range(
            1,
            self.max_iterations + 1
        ):

            ant_routes = []

            for ant in range(self.number_of_ants):

                route = self.construct_route()

                is_valid, message = validate_route(
                    route,
                    self.number_of_customers
                )

                if not is_valid:
                    raise ValueError(message)

                distance = calculate_route_distance(
                    route,
                    self.distance_matrix
                )

                ant_routes.append(
                    (route, distance)
                )

                if distance < self.best_distance:

                    self.best_distance = distance

                    self.best_route = route.copy()

            self.update_pheromones(
                ant_routes
            )

            self.history.append(
                self.best_distance
            )

            if iteration % 10 == 0:

                print(
                    f"Iteration: {iteration} | "
                    f"Best Distance: "
                    f"{self.best_distance:.2f}"
                )

        print("\nOPTIMIZATION COMPLETED!")

        return self.best_route, self.best_distance


if __name__ == "__main__":

    distance_matrix = [
        [0, 5, 10, 8.25, 7.28],
        [5, 0, 5, 5.39, 3.16],
        [10, 5, 0, 6.32, 4.12],
        [8.25, 5.39, 6.32, 0, 7.81],
        [7.28, 3.16, 4.12, 7.81, 0]
    ]

    aco = AntColonyOptimization(
        distance_matrix=distance_matrix,
        number_of_ants=10,
        max_iterations=100,
        alpha=1.0,
        beta=2.0,
        evaporation_rate=0.5,
        Q=100
    )

    best_route, best_distance = aco.optimize()

    print("\nFINAL RESULTS")
    print("=" * 50)

    print(
        "Best Route:",
        " -> ".join(map(str, best_route))
    )

    print(
        "Best Distance:",
        round(best_distance, 2)
    )

    print("\nACO EXECUTED SUCCESSFULLY!")