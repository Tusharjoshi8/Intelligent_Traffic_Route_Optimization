import matplotlib.pyplot as plt
from simulated_annealing import SimulatedAnnealing


    # Synthetic distance matrix
distance_matrix = [
    [0, 5, 10, 8.25, 7.28],
    [5, 0, 5, 5.39, 3.16],
    [10, 5, 0, 6.32, 4.12],
    [8.25, 5.39, 6.32, 0, 7.81],
    [7.28, 3.16, 4.12, 7.81, 0]
]


# Create Simulated Annealing object
sa = SimulatedAnnealing(
    distance_matrix=distance_matrix,
    initial_temperature=1000,
    cooling_rate=0.995,
    minimum_temperature=0.01,
    max_iterations=5000
)


    # Run optimizationbest_route, best_distance = sa.optimize()


    # Plot convergence graphplt.figure(figsize=(9, 5))
plt.plot(    range(1, len(sa.history) + 1),    sa.history)
plt.xlabel("Iterations")plt.ylabel("Best Route Distance")plt.title("Simulated Annealing Convergence")

plt.grid(True)

plt.savefig(
    "route_optimization/algorithms/simulated_annealing_convergence.png"
)

plt.show()

print("\nSimulated Annealing convergence graph saved successfully!")