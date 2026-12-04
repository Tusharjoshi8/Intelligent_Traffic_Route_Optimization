"""Compare five metaheuristics on clearly labeled synthetic signal scenarios."""

import argparse
import json
import math
import random
import time

import numpy as np
import pandas as pd

from config.settings import PROJECT_ROOT
from signal_optimization.signal_data import INTERSECTION_DATA, SIGNAL_CONFIG
from signal_optimization.signal_objective import calculate_total_delay


SCENARIO_FACTORS = {"low": 0.75, "base": 1.0, "peak": 1.25}
QUEUE_PENALTY_SECONDS = 60.0
RESULTS_PATH = PROJECT_ROOT / "evaluation" / "traffic_signal_comparison.csv"
SUMMARY_PATH = (
    PROJECT_ROOT / "evaluation" / "traffic_signal_algorithm_summary.csv"
)
SCENARIO_SUMMARY_PATH = (
    PROJECT_ROOT / "evaluation" / "traffic_signal_scenario_summary.csv"
)
CONVERGENCE_PATH = (
    PROJECT_ROOT / "evaluation" / "traffic_signal_convergence.csv"
)
SCENARIOS_PATH = (
    PROJECT_ROOT / "evaluation" / "traffic_signal_scenarios.csv"
)


def project_green_times(values, signal_config=SIGNAL_CONFIG):
    """Project a vector onto bounded green times with the exact cycle sum."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) != len(INTERSECTION_DATA):
        raise ValueError(
            f"Expected {len(INTERSECTION_DATA)} green-time values."
        )
    minimum = float(signal_config["minimum_green_time"])
    maximum = float(signal_config["maximum_green_time"])
    available = float(
        signal_config["cycle_time"] - signal_config["clearance_time"]
    )
    if len(values) * minimum > available or len(values) * maximum < available:
        raise ValueError("Green-time bounds cannot satisfy the cycle constraint.")
    if not np.isfinite(values).all():
        raise ValueError("Green-time values must be finite.")

    low = float(np.min(values - maximum) - 1)
    high = float(np.max(values - minimum) + 1)
    for _ in range(100):
        middle = (low + high) / 2
        projected = np.clip(values - middle, minimum, maximum)
        if projected.sum() > available:
            low = middle
        else:
            high = middle
    projected = np.clip(values - (low + high) / 2, minimum, maximum)
    difference = available - float(projected.sum())
    for index in range(len(projected)):
        if abs(difference) <= 1e-10:
            break
        if difference > 0:
            adjustment = min(difference, maximum - projected[index])
        else:
            adjustment = max(difference, minimum - projected[index])
        projected[index] += adjustment
        difference -= adjustment
    if abs(float(projected.sum()) - available) > 1e-8:
        raise ValueError("Could not project green times onto the cycle constraint.")
    return projected


def _make_scenarios():
    scenarios = []
    for name, factor in SCENARIO_FACTORS.items():
        approaches = {
            direction: {
                "traffic_volume": details["traffic_volume"] * factor,
                "lanes": details["lanes"],
            }
            for direction, details in INTERSECTION_DATA.items()
        }
        scenarios.append(
            {
                "name": name,
                "factor": factor,
                "approaches": approaches,
            }
        )
    return scenarios


class SignalProblem:
    def __init__(self, scenario, signal_config=SIGNAL_CONFIG):
        self.scenario = scenario
        self.signal_config = dict(signal_config)
        self.directions = tuple(scenario["approaches"])
        self.evaluations = 0

    def evaluate(self, green_times):
        green_times = project_green_times(green_times, self.signal_config)
        self.evaluations += 1
        average_delay = calculate_total_delay(
            green_times,
            self.scenario["approaches"],
            self.signal_config,
        )
        cycle_time = self.signal_config["cycle_time"]
        saturation_flow = self.signal_config["saturation_flow"]
        residual_queue = 0.0
        for index, direction in enumerate(self.directions):
            approach = self.scenario["approaches"][direction]
            capacity = (
                saturation_flow
                * approach["lanes"]
                * green_times[index]
                / cycle_time
            )
            residual_queue += (
                max(0.0, approach["traffic_volume"] - capacity)
                * cycle_time
                / 3600
            )
        objective = average_delay + QUEUE_PENALTY_SECONDS * residual_queue
        return {
            "green_times": tuple(float(value) for value in green_times),
            "average_delay": float(average_delay),
            "residual_queue": float(residual_queue),
            "objective": float(objective),
        }


def _random_feasible(rng):
    return project_green_times(
        [
            rng.uniform(
                SIGNAL_CONFIG["minimum_green_time"],
                SIGNAL_CONFIG["maximum_green_time"],
            )
            for _ in INTERSECTION_DATA
        ]
    )


def _baseline():
    return project_green_times([26, 22, 30, 26])


def _neighbor(current, rng):
    lower = SIGNAL_CONFIG["minimum_green_time"]
    upper = SIGNAL_CONFIG["maximum_green_time"]
    transferable = [
        (donor, receiver)
        for donor in range(len(current))
        for receiver in range(len(current))
        if donor != receiver
        and current[donor] > lower + 1e-9
        and current[receiver] < upper - 1e-9
    ]
    if not transferable:
        return _random_feasible(rng)
    donor, receiver = rng.choice(transferable)
    amount = min(
        rng.uniform(0.5, 6.0),
        current[donor] - lower,
        upper - current[receiver],
    )
    candidate = np.asarray(current, dtype=float).copy()
    candidate[donor] -= amount
    candidate[receiver] += amount
    return candidate


def _run_aco(problem, rng, budget, initial):
    lower = int(SIGNAL_CONFIG["minimum_green_time"])
    upper = int(SIGNAL_CONFIG["maximum_green_time"])
    available = int(
        SIGNAL_CONFIG["cycle_time"] - SIGNAL_CONFIG["clearance_time"]
    )
    values = list(range(lower, upper + 1))
    pheromone = [[1.0 for _ in values] for _ in problem.directions]
    best = None
    history = []
    evaporation = 0.12

    for evaluation in range(budget):
        if evaluation == 0:
            candidate = initial.copy()
        else:
            candidate = None
            for _ in range(1000):
                proposed = [
                    rng.choices(values, weights=pheromone[index], k=1)[0]
                    for index in range(len(problem.directions) - 1)
                ]
                final = available - sum(proposed)
                if lower <= final <= upper:
                    candidate = np.asarray(proposed + [final], dtype=float)
                    break
            if candidate is None:
                candidate = _random_feasible(rng)
        result = problem.evaluate(candidate)
        if best is None or result["objective"] < best["objective"]:
            best = result
        history.append(best["objective"])

        for row in pheromone:
            for index in range(len(row)):
                row[index] = max(1e-8, row[index] * (1 - evaporation))
        reward = 1.0 / (1.0 + result["objective"])
        for direction_index, green_time in enumerate(result["green_times"]):
            value_index = int(round(green_time)) - lower
            pheromone[direction_index][value_index] += reward
    return best, history


def _run_genetic(problem, rng, budget, initial):
    population_size = min(20, budget)
    population = []
    history = []
    best = None

    while len(population) < population_size:
        candidate = initial.copy() if not population else _random_feasible(rng)
        result = problem.evaluate(candidate)
        population.append((candidate, result))
        if best is None or result["objective"] < best["objective"]:
            best = result
        history.append(best["objective"])

    while len(history) < budget:
        first = min(rng.sample(population, min(3, len(population))),
                    key=lambda item: item[1]["objective"])[0]
        second = min(rng.sample(population, min(3, len(population))),
                     key=lambda item: item[1]["objective"])[0]
        alpha = rng.random()
        child = project_green_times(alpha * first + (1 - alpha) * second)
        if rng.random() < 0.8:
            index = rng.randrange(len(child))
            child[index] += rng.gauss(0, 4)
            child = project_green_times(child)
        result = problem.evaluate(child)
        population.append((child, result))
        population.sort(key=lambda item: item[1]["objective"])
        population = population[:population_size]
        if result["objective"] < best["objective"]:
            best = result
        history.append(best["objective"])
    return best, history


def _run_simulated_annealing(problem, rng, budget, initial):
    current = initial.copy()
    current_result = problem.evaluate(current)
    best = current_result
    history = [best["objective"]]
    temperature = max(1.0, best["objective"] * 0.05)

    while len(history) < budget:
        candidate = _neighbor(current, rng)
        result = problem.evaluate(candidate)
        difference = result["objective"] - current_result["objective"]
        if difference < 0 or rng.random() < math.exp(
            -difference / max(temperature, 1e-12)
        ):
            current, current_result = candidate, result
        if result["objective"] < best["objective"]:
            best = result
        history.append(best["objective"])
        temperature *= 0.99
    return best, history


def _run_tabu(problem, rng, budget, initial):
    current = initial.copy()
    current_result = problem.evaluate(current)
    best = current_result
    history = [best["objective"]]
    tabu = {}

    while len(history) < budget:
        batch_size = min(12, budget - len(history))
        candidates = []
        batch_history = []
        for _ in range(batch_size):
            candidate = _neighbor(current, rng)
            result = problem.evaluate(candidate)
            key = tuple(round(value, 2) for value in candidate)
            candidates.append((candidate, result, key))
            if result["objective"] < best["objective"]:
                best = result
            batch_history.append(best["objective"])
        admissible = [
            item
            for item in candidates
            if item[2] not in tabu or item[1]["objective"] < best["objective"]
        ]
        if not admissible:
            admissible = candidates
        current, current_result, key = min(
            admissible,
            key=lambda item: item[1]["objective"],
        )
        tabu[key] = len(history) + 12
        tabu = {
            candidate_key: expiry
            for candidate_key, expiry in tabu.items()
            if expiry >= len(history)
        }
        history.extend(batch_history)
    return best, history[:budget]


def _run_pso(problem, rng, budget, initial):
    swarm_size = min(20, budget)
    particles = []
    best = None
    history = []
    for index in range(swarm_size):
        position = initial.copy() if index == 0 else _random_feasible(rng)
        velocity = np.asarray(
            [rng.uniform(-2.0, 2.0) for _ in problem.directions],
            dtype=float,
        )
        result = problem.evaluate(position)
        particle = {
            "position": position,
            "velocity": velocity,
            "best_position": position.copy(),
            "best_result": result,
        }
        particles.append(particle)
        if best is None or result["objective"] < best["objective"]:
            best = result
        history.append(best["objective"])
        if len(history) >= budget:
            break

    while len(history) < budget:
        for particle in particles:
            if len(history) >= budget:
                break
            r1 = np.asarray(
                [rng.random() for _ in problem.directions],
                dtype=float,
            )
            r2 = np.asarray(
                [rng.random() for _ in problem.directions],
                dtype=float,
            )
            particle["velocity"] = (
                0.7 * particle["velocity"]
                + 1.4 * r1 * (particle["best_position"] - particle["position"])
                + 1.4 * r2 * (best["green_times"] - particle["position"])
            )
            particle["velocity"] = np.clip(
                particle["velocity"],
                -8.0,
                8.0,
            )
            particle["position"] = project_green_times(
                particle["position"] + particle["velocity"]
            )
            result = problem.evaluate(particle["position"])
            if result["objective"] < particle["best_result"]["objective"]:
                particle["best_result"] = result
                particle["best_position"] = particle["position"].copy()
            if result["objective"] < best["objective"]:
                best = result
            history.append(best["objective"])
    return best, history


ALGORITHMS = {
    "Ant Colony Optimization": _run_aco,
    "Genetic Algorithm": _run_genetic,
    "Simulated Annealing": _run_simulated_annealing,
    "Tabu Search": _run_tabu,
    "Particle Swarm Optimization": _run_pso,
}


def compare_algorithms(scenarios, evaluations=500, runs=3):
    if evaluations < 1 or runs < 1:
        raise ValueError("evaluations and runs must be positive.")
    results = []
    convergence = []
    for scenario in scenarios:
        print(f"Comparing {scenario['name']} synthetic signal scenario...")
        for algorithm_name, algorithm in ALGORITHMS.items():
            for run_index in range(runs):
                seed = 42 + run_index
                problem = SignalProblem(scenario)
                start = time.perf_counter()
                best, history = algorithm(
                    problem,
                    random.Random(seed),
                    evaluations,
                    _baseline(),
                )
                elapsed = time.perf_counter() - start
                green_times = dict(
                    zip(problem.directions, best["green_times"])
                )
                results.append(
                    {
                        "Scenario": scenario["name"],
                        "Algorithm": algorithm_name,
                        "Run": run_index + 1,
                        "Seed": seed,
                        "Green Times Seconds": json.dumps(
                            green_times,
                            separators=(",", ":"),
                        ),
                        "Average Delay Seconds per Vehicle": best[
                            "average_delay"
                        ],
                        "Residual Queue Vehicles per Cycle": best[
                            "residual_queue"
                        ],
                        "Objective Score": best["objective"],
                        "Evaluations": problem.evaluations,
                        "Feasible": (
                            min(best["green_times"])
                            >= SIGNAL_CONFIG["minimum_green_time"] - 1e-8
                            and max(best["green_times"])
                            <= SIGNAL_CONFIG["maximum_green_time"] + 1e-8
                            and math.isclose(
                                sum(best["green_times"]),
                                SIGNAL_CONFIG["cycle_time"]
                                - SIGNAL_CONFIG["clearance_time"],
                                abs_tol=1e-8,
                            )
                        ),
                        "Runtime Seconds": elapsed,
                    }
                )
                convergence.extend(
                    {
                        "Scenario": scenario["name"],
                        "Algorithm": algorithm_name,
                        "Run": run_index + 1,
                        "Seed": seed,
                        "Evaluation": evaluation_number,
                        "Best Objective": objective,
                    }
                    for evaluation_number, objective in enumerate(
                        history,
                        start=1,
                    )
                )

    result_frame = pd.DataFrame(results)
    scenario_summary = (
        result_frame.groupby(["Scenario", "Algorithm"], as_index=False)
        .agg(
            Mean_Delay_Seconds=("Average Delay Seconds per Vehicle", "mean"),
            Mean_Queue_Vehicles=("Residual Queue Vehicles per Cycle", "mean"),
            Mean_Objective=("Objective Score", "mean"),
            Mean_Runtime_Seconds=("Runtime Seconds", "mean"),
            Feasibility_Rate=("Feasible", "mean"),
        )
        .sort_values(["Scenario", "Mean_Objective", "Mean_Runtime_Seconds"])
    )
    algorithm_summary = (
        result_frame.groupby("Algorithm", as_index=False)
        .agg(
            Mean_Delay_Seconds=("Average Delay Seconds per Vehicle", "mean"),
            Mean_Queue_Vehicles=("Residual Queue Vehicles per Cycle", "mean"),
            Mean_Objective=("Objective Score", "mean"),
            Mean_Runtime_Seconds=("Runtime Seconds", "mean"),
        )
        .sort_values(["Mean_Objective", "Mean_Runtime_Seconds"])
    )
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    result_frame.to_csv(RESULTS_PATH, index=False)
    scenario_summary.to_csv(SCENARIO_SUMMARY_PATH, index=False)
    algorithm_summary.to_csv(SUMMARY_PATH, index=False)
    pd.DataFrame(convergence).to_csv(CONVERGENCE_PATH, index=False)

    scenario_rows = [
        {
            "Scenario": scenario["name"],
            "Volume_Scale": scenario["factor"],
            "Approach": direction,
            "Traffic_Volume_Vehicles_per_Hour": details["traffic_volume"],
            "Lanes": details["lanes"],
            "Input_Type": "synthetic scaled project example; not observed counts",
        }
        for scenario in scenarios
        for direction, details in scenario["approaches"].items()
    ]
    pd.DataFrame(scenario_rows).to_csv(SCENARIOS_PATH, index=False)
    print("\nOverall comparison (lower objective is better):")
    print(algorithm_summary.to_string(index=False))
    print(f"\nDetailed runs: {RESULTS_PATH}")
    print(f"Per-scenario summary: {SCENARIO_SUMMARY_PATH}")
    print(f"Overall summary: {SUMMARY_PATH}")
    print(f"Convergence: {CONVERGENCE_PATH}")
    print(f"Scenario inputs: {SCENARIOS_PATH}")
    return result_frame, scenario_summary, algorithm_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=int, default=500)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIO_FACTORS),
        help="Run one volume scenario; default compares low, base, and peak.",
    )
    args = parser.parse_args()
    scenarios = _make_scenarios()
    if args.scenario:
        scenarios = [
            scenario
            for scenario in scenarios
            if scenario["name"] == args.scenario
        ]
    compare_algorithms(
        scenarios,
        evaluations=args.evaluations,
        runs=args.runs,
    )


if __name__ == "__main__":
    main()
