import matplotlib.pyplot as plt
from genetic_algorithm import GeneticAlgorithm


# Synthetic distance matrix
distance_matrix = [
    [0, 5, 10, 8.25, 7.28],
    [5, 0, 5, 5.39, 3.16],
    [10, 5, 0, 6.32, 4.12],
    [8.25, 5.39, 6.32, 0, 7.81],
    [7.28, 3.16, 4.12, 7.81, 0]
]


# Create Genetic Algorithm object
ga = GeneticAlgorithm(
    distance_matrix=distance_matrix,
    population_size=50,
    generations=100,
    mutation_rate=0.1,
    elite_size=2
)


# Run optimization
best_route, best_distance = ga.optimize()


# Plot convergence graph
plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(ga.history) + 1),
    ga.history,
    marker="o"
)

plt.xlabel("Generations")
plt.ylabel("Best Route Distance")
plt.title("Genetic Algorithm Convergence")

plt.grid(True)

plt.savefig(
    "route_optimization/algorithms/genetic_algorithm_convergence.png"
)

plt.show()

print("\nGenetic Algorithm convergence graph saved successfully!")