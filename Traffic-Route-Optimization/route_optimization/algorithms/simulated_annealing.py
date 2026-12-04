"""Simulated annealing for route optimization."""
import random
import math


class SimulatedAnnealing:

    def __init__(
        self,
        distance_matrix,
        initial_temperature=1000,
        cooling_rate=0.995,
        minimum_temperature=0.01,
        max_iterations=5000
    ):

        self.distance_matrix = distance_matrix
        self.initial_temperature = initial_temperature
        self.cooling_rate = cooling_rate
        self.minimum_temperature = minimum_temperature
        self.max_iterations = max_iterations

        self.number_of_customers = len(distance_matrix) - 1
        self.history = []

    # Calculate total route distance
    def calculate_distance(self, route):

        total_distance = 0

        for i in range(len(route) - 1):
            current = route[i]
            next_location = route[i + 1]
            total_distance += self.distance_matrix[current][next_location]
        return total_distance

    # Generate a neighboring route by swapping customers
    def generate_neighbor(self, route):

        new_route = route.copy()
        i, j = random.sample(
            range(1, len(new_route) - 1),
            2
        )

        new_route[i], new_route[j] = (
            new_route[j],
            new_route[i]
        )
        return new_route

    # Main optimization function
    def optimize(self):

        random.seed(42)

        # Generate initial route
        customers = list(range(1, self.number_of_customers + 1))
        random.shuffle(customers)

        current_route = [0] + customers + [0]

        current_distance = self.calculate_distance(current_route)

        best_route = current_route.copy()
        best_distance = current_distance

        temperature = self.initial_temperature

        print("\nSIMULATED ANNEALING OPTIMIZATION")
        print("=" * 50)

        for iteration in range(1, self.max_iterations + 1):

            # Generate neighboring solution
            new_route = self.generate_neighbor(current_route)

            new_distance = self.calculate_distance(new_route)

            difference = new_distance - current_distance

            # Accept better solutions
            if difference < 0:

                current_route = new_route
                current_distance = new_distance

            else:

                # Sometimes accept worse solutions
                probability = math.exp(
                    -difference / temperature
                )

                if random.random() < probability:

                    current_route = new_route
                    current_distance = new_distance

            # Update global best solution
            if current_distance < best_distance:

                best_route = current_route.copy()
                best_distance = current_distance

            self.history.append(best_distance)

            # Reduce temperature
            temperature *= self.cooling_rate

            if iteration % 500 == 0:

                print(
                    f"Iteration: {iteration} | "
                    f"Temperature: {temperature:.2f} | "
                    f"Best Distance: {best_distance:.2f}"
                )

            if temperature < self.minimum_temperature:
                break

        print("\nSIMULATED ANNEALING COMPLETED!")

        return best_route, best_distance


if __name__ == "__main__":

    # Synthetic distance matrix
    distance_matrix = [
        [0, 5, 10, 8.25, 7.28],
        [5, 0, 5, 5.39, 3.16],
        [10, 5, 0, 6.32, 4.12],
        [8.25, 5.39, 6.32, 0, 7.81],
        [7.28, 3.16, 4.12, 7.81, 0]
    ]

    sa = SimulatedAnnealing(
        distance_matrix=distance_matrix,
        initial_temperature=1000,
        cooling_rate=0.995,
        minimum_temperature=0.01,
        max_iterations=5000
    )

    best_route, best_distance = sa.optimize()

    print("\nFINAL RESULTS")
    print("=" * 50)

    print(
        "Best Route:",
        " -> ".join(map(str, best_route))
    )

    print("Optimized Distance:", round(best_distance, 2))

    print("Initial Temperature:", sa.initial_temperature)

    print("Cooling Rate:", sa.cooling_rate)

    print("Iterations Completed:", len(sa.history))

    print("\nSIMULATED ANNEALING EXECUTED SUCCESSFULLY!")