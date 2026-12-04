"""Genetic algorithm for route optimization."""
import random
class GeneticAlgorithm:

    def __init__(
        self,
        distance_matrix,
        population_size=50,
        generations=100,
        mutation_rate=0.1,
        elite_size=2
    ):

        self.distance_matrix = distance_matrix

        self.number_of_customers = len(distance_matrix) - 1

        self.population_size = population_size
        self.generations = generations
        self.mutation_rate = mutation_rate
        self.elite_size = elite_size

        self.history = []

        if self.number_of_customers < 2:
            raise ValueError("At least two customers are required.")

        if elite_size >= population_size:
            raise ValueError("Elite size must be smaller than population size.")

    # Calculate total route distance
    def calculate_distance(self, chromosome):

        route = [0] + chromosome + [0]

        total_distance = 0

        for i in range(len(route) - 1):

            current = route[i]
            next_location = route[i + 1]

            total_distance += self.distance_matrix[current][next_location]

        return total_distance

    # Generate initial population
    def create_initial_population(self):
        population = []
        customers = list(range(1, self.number_of_customers + 1))
        for _ in range(self.population_size):
            chromosome = customers.copy()
            random.shuffle(chromosome)
            population.append(chromosome)
        return population

    # Select parent using tournament selection
    def selection(self, population):
        tournament = random.sample(
            population,
            min(3, len(population))
        )
        best_parent = min(
            tournament,
            key=self.calculate_distance
        )
        return best_parent.copy()

    # Ordered crossover (OX)
    def crossover(self, parent1, parent2):
        size = len(parent1)
        start, end = sorted(random.sample(range(size), 2))
        child = [None] * size

        # Copy a section from parent 1
        child[start:end + 1] = parent1[start:end + 1]

        # Fill remaining positions using parent 2
        remaining = [
            customer
            for customer in parent2
            if customer not in child
        ]

        position = (end + 1) % size

        for customer in remaining:
            while child[position] is not None:
                position = (position + 1) % size
            child[position] = customer
        return child

    # Swap mutation
    def mutation(self, chromosome):
        chromosome = chromosome.copy()
        if random.random() < self.mutation_rate:
            i, j = random.sample(
                range(len(chromosome)),
                2
            )
            chromosome[i], chromosome[j] = (
                chromosome[j],
                chromosome[i]
            )

        return chromosome

    # Main genetic algorithm
    def optimize(self):

        random.seed(42)

        population = self.create_initial_population()

        best_route = None
        best_distance = float("inf")

        print("\nGENETIC ALGORITHM OPTIMIZATION")
        print("=" * 50)

        for generation in range(1, self.generations + 1):

            # Sort population by route distance
            population.sort(
                key=self.calculate_distance
            )

            # Update global best
            current_best = population[0]

            current_distance = self.calculate_distance(
                current_best
            )

            if current_distance < best_distance:

                best_distance = current_distance
                best_route = current_best.copy()

            self.history.append(best_distance)

            # Keep the best individuals (elitism)
            new_population = [
                chromosome.copy()
                for chromosome in population[:self.elite_size]
            ]

            # Generate the next population
            while len(new_population) < self.population_size:

                parent1 = self.selection(population)
                parent2 = self.selection(population)

                child = self.crossover(parent1, parent2)

                child = self.mutation(child)

                new_population.append(child)

            population = new_population

            if generation % 10 == 0:

                print(
                    f"Generation: {generation} | "
                    f"Best Distance: {best_distance:.2f}"
                )

        final_route = [0] + best_route + [0]

        print("\nGENETIC ALGORITHM COMPLETED!")

        return final_route, best_distance


if __name__ == "__main__":

    # Synthetic distance matrix
    distance_matrix = [
        [0, 5, 10, 8.25, 7.28],
        [5, 0, 5, 5.39, 3.16],
        [10, 5, 0, 6.32, 4.12],
        [8.25, 5.39, 6.32, 0, 7.81],
        [7.28, 3.16, 4.12, 7.81, 0]
    ]

    ga = GeneticAlgorithm(
        distance_matrix=distance_matrix,
        population_size=50,
        generations=100,
        mutation_rate=0.1,
        elite_size=2
    )

    best_route, best_distance = ga.optimize()

    print("\nFINAL RESULTS")
    print("=" * 50)

    print("Best Route:", " -> ".join(map(str, best_route)))

    print("Optimized Distance:", round(best_distance, 2))

    print("Population Size:", ga.population_size)

    print("Total Generations:", ga.generations)

    print("\nGENETIC ALGORITHM EXECUTED SUCCESSFULLY!")