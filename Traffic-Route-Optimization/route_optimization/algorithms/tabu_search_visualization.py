import matplotlib.pyplot as plt

from tabu_search import TabuSearch


distance_matrix = [
    [0, 5, 10, 8.25, 7.28],
    [5, 0, 5, 5.39, 3.16],
    [10, 5, 0, 6.32, 4.12],
    [8.25, 5.39, 6.32, 0, 7.81],
    [7.28, 3.16, 4.12, 7.81, 0]
]

initial_route = [0, 1, 2, 3, 4, 0]

tabu_search = TabuSearch(
    distance_matrix,
    initial_route,
    max_iterations=50,
    tabu_tenure=5
)

best_route, best_distance = tabu_search.optimize()

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(tabu_search.history) + 1),
    tabu_search.history,
    marker="o"
)

plt.xlabel("Iterations")
plt.ylabel("Best Route Distance")

plt.title("Tabu Search Convergence")

plt.grid(True)

plt.savefig(
    "route_optimization/algorithms/tabu_search_convergence.png"
)

plt.show()

print("\nConvergence graph saved successfully!")