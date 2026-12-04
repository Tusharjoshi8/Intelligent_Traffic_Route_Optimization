
import matplotlib.pyplot as plt

from route_optimization.algorithms.ant_colony_optimization import (
    AntColonyOptimization
)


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


plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(aco.history) + 1),
    aco.history,
    marker="o"
)

plt.xlabel("Iterations")
plt.ylabel("Best Route Distance")

plt.title("Ant Colony Optimization Convergence")

plt.grid(True)

plt.savefig(
    "route_optimization/algorithms/ant_colony_convergence.png"
)

plt.show()


print("\nBest Route:", " -> ".join(map(str, best_route)))
print("Best Distance:", round(best_distance, 2))

print("\nACO convergence graph saved successfully!")