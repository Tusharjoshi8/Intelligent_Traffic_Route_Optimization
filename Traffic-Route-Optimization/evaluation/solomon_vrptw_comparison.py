"""Preprocess Solomon VRPTW data and compare five route optimizers."""

import argparse
import csv
import json
import math
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from config.settings import PROJECT_ROOT, SOLOMON_DATA_DIR


PROCESSED_DATA_DIR = PROJECT_ROOT / "datasets" / "solomon" / "processed"
RESULTS_PATH = PROJECT_ROOT / "evaluation" / "solomon_vrptw_comparison.csv"
INSTANCE_SUMMARY_PATH = (
    PROJECT_ROOT / "evaluation" / "solomon_vrptw_instance_summary.csv"
)
ALGORITHM_SUMMARY_PATH = (
    PROJECT_ROOT / "evaluation" / "solomon_vrptw_algorithm_summary.csv"
)
NODE_COLUMNS = (
    "customer_id",
    "x",
    "y",
    "demand",
    "ready_time",
    "due_date",
    "service_time",
)


@dataclass(frozen=True)
class SolomonInstance:
    name: str
    vehicle_count: int
    capacity: float
    nodes: tuple
    distances: tuple


def _read_instance(path):
    """Parse and validate a Solomon text instance into canonical numeric rows."""
    lines = path.read_text(encoding="utf-8-sig").splitlines()
    capacity_index = next(
        (index for index, line in enumerate(lines) if "CAPACITY" in line.upper()),
        None,
    )
    if capacity_index is None:
        raise ValueError(f"{path.name}: missing VEHICLE CAPACITY header.")

    fleet = None
    for line in lines[capacity_index + 1 :]:
        values = line.split()
        if len(values) == 2 and all(re.fullmatch(r"\d+", value) for value in values):
            fleet = (int(values[0]), float(values[1]))
            break
        if "CUSTOMER" in line.upper():
            break
    if fleet is None or fleet[0] <= 0 or fleet[1] <= 0:
        raise ValueError(f"{path.name}: invalid vehicle count or capacity.")

    rows = []
    for line in lines:
        values = line.split()
        if len(values) < 7 or not re.fullmatch(r"\d+", values[0]):
            continue
        try:
            row = [int(values[0])] + [float(value) for value in values[1:7]]
        except ValueError:
            continue
        if 0 <= row[0] <= 100:
            rows.append(row)

    if len(rows) != 101:
        raise ValueError(
            f"{path.name}: expected depot plus 100 customers; found {len(rows)} rows."
        )
    rows.sort(key=lambda row: row[0])
    if [row[0] for row in rows] != list(range(101)):
        raise ValueError(f"{path.name}: customer IDs must be unique and range from 0 to 100.")

    canonical_nodes = []
    for row in rows:
        node = dict(zip(NODE_COLUMNS, row))
        numeric_values = [node[column] for column in NODE_COLUMNS[1:]]
        if not all(math.isfinite(value) for value in numeric_values):
            raise ValueError(f"{path.name}: non-finite value in customer {node['customer_id']}.")
        if node["demand"] < 0 or node["service_time"] < 0:
            raise ValueError(f"{path.name}: negative demand or service time.")
        if node["ready_time"] > node["due_date"]:
            raise ValueError(f"{path.name}: invalid time window for customer {node['customer_id']}.")
        canonical_nodes.append(node)

    if canonical_nodes[0]["demand"] != 0:
        raise ValueError(f"{path.name}: depot demand must be zero.")

    return fleet[0], fleet[1], canonical_nodes


def preprocess_instances(instance_paths=None):
    """Write validated Solomon source instances to normalized CSV files."""
    paths = sorted(instance_paths or SOLOMON_DATA_DIR.glob("*.txt"))
    paths = [path for path in paths if path.name.upper() != "SOURCE_MIRROR_LICENSE.TXT"]
    if not paths:
        raise FileNotFoundError(f"No Solomon instance files found in {SOLOMON_DATA_DIR}.")

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    processed = []
    for path in paths:
        vehicle_count, capacity, nodes = _read_instance(path)
        output_path = PROCESSED_DATA_DIR / f"{path.stem}.csv"
        with output_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=NODE_COLUMNS)
            writer.writeheader()
            writer.writerows(nodes)
        processed.append(
            {
                "name": path.stem,
                "vehicle_count": vehicle_count,
                "capacity": capacity,
                "nodes": tuple(nodes),
            }
        )
    return processed


def _make_instance(data):
    nodes = data["nodes"]
    distances = []
    for source in nodes:
        row = []
        for destination in nodes:
            row.append(
                math.hypot(
                    source["x"] - destination["x"],
                    source["y"] - destination["y"],
                )
            )
        distances.append(tuple(row))
    return SolomonInstance(
        name=data["name"],
        vehicle_count=data["vehicle_count"],
        capacity=data["capacity"],
        nodes=tuple(nodes),
        distances=tuple(distances),
    )


class RouteEvaluator:
    """Shared route splitter, feasibility checks, and lexicographic objective."""

    def __init__(self, instance):
        self.instance = instance
        self.nodes = instance.nodes
        self.distances = instance.distances
        max_distance = max(max(row) for row in self.distances)
        self.distance_bound = (2 * len(self.nodes) + 1) * max_distance + 1

    def decode(self, order):
        routes = []
        current_route = [0]
        current_load = 0.0
        current_time = 0.0
        current_location = 0
        distance = 0.0
        max_route_duration = getattr(
            self.instance, "max_route_duration", None
        )

        for customer in order:
            node = self.nodes[customer]
            travel = self.distances[current_location][customer]
            arrival = current_time + travel
            service_start = max(arrival, node["ready_time"])
            service_end = service_start + node["service_time"]
            exceeds_capacity = current_load + node["demand"] > self.instance.capacity
            misses_window = service_start > node["due_date"]
            exceeds_duration = (
                max_route_duration is not None
                and service_end + self.distances[customer][0] > max_route_duration
            )

            if exceeds_capacity or misses_window or exceeds_duration:
                if len(current_route) == 1:
                    raise ValueError(
                        f"Customer {customer} cannot be served within route constraints."
                    )
                distance += self.distances[current_location][0]
                current_route.append(0)
                routes.append(current_route)
                current_route = [0]
                current_load = 0.0
                current_time = 0.0
                current_location = 0
                travel = self.distances[0][customer]
                arrival = travel
                service_start = max(arrival, node["ready_time"])
                service_end = service_start + node["service_time"]
                if (
                    node["demand"] > self.instance.capacity
                    or service_start > node["due_date"]
                    or (
                        max_route_duration is not None
                        and service_end + self.distances[customer][0]
                        > max_route_duration
                    )
                ):
                    raise ValueError(
                        f"Customer {customer} cannot be served within route constraints."
                    )

            distance += travel
            current_route.append(customer)
            current_load += node["demand"]
            current_time = service_end
            current_location = customer

        if len(current_route) > 1:
            distance += self.distances[current_location][0]
            current_route.append(0)
            routes.append(current_route)

        feasible = len(routes) <= self.instance.vehicle_count
        excess_routes = max(0, len(routes) - self.instance.vehicle_count)
        score = (
            (len(routes) + 2 * excess_routes) * self.distance_bound + distance
        )
        return {
            "routes": routes,
            "distance": distance,
            "vehicle_count": len(routes),
            "feasible": feasible,
            "score": score,
        }


def _random_order(rng, customer_count):
    order = list(range(1, customer_count + 1))
    rng.shuffle(order)
    return order


def _baseline_order(evaluator):
    """Build a shared feasible solution with least-cost customer insertion."""
    unvisited = set(range(1, len(evaluator.nodes)))
    order = []

    def route_is_feasible(route):
        load = 0.0
        current_time = 0.0
        current_location = 0
        for customer in route:
            node = evaluator.nodes[customer]
            arrival = (
                current_time
                + evaluator.distances[current_location][customer]
            )
            service_start = max(arrival, node["ready_time"])
            if service_start > node["due_date"]:
                return False
            load += node["demand"]
            if load > evaluator.instance.capacity:
                return False
            current_time = service_start + node["service_time"]
            current_location = customer
        max_route_duration = getattr(
            evaluator.instance, "max_route_duration", None
        )
        if (
            max_route_duration is not None
            and current_time + evaluator.distances[current_location][0]
            > max_route_duration
        ):
            return False
        return True

    while unvisited:
        seed = min(
            unvisited,
            key=lambda customer: (
                evaluator.nodes[customer]["due_date"],
                evaluator.nodes[customer]["ready_time"],
                customer,
            ),
        )
        route = [seed]
        unvisited.remove(seed)
        while True:
            best_insertion = None
            for customer in unvisited:
                for position in range(len(route) + 1):
                    candidate = route[:position] + [customer] + route[position:]
                    if not route_is_feasible(candidate):
                        continue
                    previous = 0 if position == 0 else route[position - 1]
                    following = 0 if position == len(route) else route[position]
                    added_distance = (
                        evaluator.distances[previous][customer]
                        + evaluator.distances[customer][following]
                        - evaluator.distances[previous][following]
                    )
                    key = (
                        added_distance,
                        evaluator.nodes[customer]["due_date"],
                        customer,
                        position,
                    )
                    if best_insertion is None or key < best_insertion[0]:
                        best_insertion = (key, customer, position)
            if best_insertion is None:
                break
            _, customer, position = best_insertion
            route.insert(position, customer)
            unvisited.remove(customer)
        order.extend(route)
    return order


def _swap_neighbor(order, rng):
    candidate = order.copy()
    first, second = rng.sample(range(len(candidate)), 2)
    candidate[first], candidate[second] = candidate[second], candidate[first]
    return candidate


def _relocate_neighbor(order, rng):
    candidate = order.copy()
    source, target = rng.sample(range(len(candidate)), 2)
    customer = candidate.pop(source)
    candidate.insert(target, customer)
    return candidate


def _run_aco(evaluator, seed, budget, initial_order=None):
    rng = random.Random(seed)
    size = len(evaluator.nodes)
    pheromone = [[1.0] * size for _ in range(size)]
    pheromone_scale = 1.0
    best_order = list(initial_order or _baseline_order(evaluator))
    best = evaluator.decode(best_order)
    evaluations = 0
    ants = min(10, budget)
    while evaluations < budget:
        iteration_results = []
        for _ in range(min(ants, budget - evaluations)):
            order = []
            unvisited = set(range(1, size))
            current = 0
            while unvisited:
                choices = sorted(unvisited)
                weights = [
                    ((pheromone[current][node] * pheromone_scale) ** 1.0)
                    * (1.0 / max(evaluator.distances[current][node], 1e-9)) ** 2.0
                    for node in choices
                ]
                total = sum(weights)
                selected = rng.choices(
                    choices,
                    weights=weights if total > 0 else None,
                    k=1,
                )[0]
                order.append(selected)
                unvisited.remove(selected)
                current = selected
            result = evaluator.decode(order)
            evaluations += 1
            iteration_results.append((order, result))
            if result["score"] < best["score"]:
                best_order, best = order, result
        pheromone_scale *= 0.8
        if pheromone_scale < 1e-20:
            for row in pheromone:
                for index in range(size):
                    row[index] *= pheromone_scale
            pheromone_scale = 1.0
        for order, result in iteration_results:
            deposit = 100.0 / max(result["score"], 1e-9)
            route = [0] + order + [0]
            for source, destination in zip(route, route[1:]):
                normalized_deposit = deposit / pheromone_scale
                pheromone[source][destination] += normalized_deposit
                pheromone[destination][source] += normalized_deposit
    return best, evaluations


def _run_genetic(evaluator, seed, budget, initial_order=None):
    rng = random.Random(seed)
    population_size = min(30, budget)
    population = []
    best_order = list(initial_order or _baseline_order(evaluator))
    best = evaluator.decode(best_order)
    evaluations = 0
    for index in range(population_size):
        order = (
            best_order.copy()
            if index == 0
            else _random_order(rng, len(evaluator.nodes) - 1)
        )
        result = evaluator.decode(order)
        evaluations += 1
        population.append((order, result))
        if result["score"] < best["score"]:
            best_order, best = order, result

    while evaluations < budget:
        population.sort(key=lambda item: item[1]["score"])
        next_population = population[:2]
        while len(next_population) < population_size and evaluations < budget:
            parent_a = min(rng.sample(population, min(3, len(population))), key=lambda item: item[1]["score"])[0]
            parent_b = min(rng.sample(population, min(3, len(population))), key=lambda item: item[1]["score"])[0]
            start, end = sorted(rng.sample(range(len(parent_a)), 2))
            child = [None] * len(parent_a)
            child[start : end + 1] = parent_a[start : end + 1]
            remaining = [customer for customer in parent_b if customer not in child]
            position = (end + 1) % len(child)
            for customer in remaining:
                while child[position] is not None:
                    position = (position + 1) % len(child)
                child[position] = customer
            if rng.random() < 0.2:
                first, second = rng.sample(range(len(child)), 2)
                child[first], child[second] = child[second], child[first]
            result = evaluator.decode(child)
            evaluations += 1
            next_population.append((child, result))
            if result["score"] < best["score"]:
                best_order, best = child, result
        population = next_population
    return best, evaluations


def _run_simulated_annealing(evaluator, seed, budget, initial_order=None):
    rng = random.Random(seed)
    current_order = list(initial_order or _baseline_order(evaluator))
    current = evaluator.decode(current_order)
    best_order, best = current_order.copy(), current
    temperature = max(1.0, current["score"] * 0.01)
    evaluations = 0
    while evaluations < budget:
        candidate_order = (
            _swap_neighbor(current_order, rng)
            if rng.random() < 0.5
            else _relocate_neighbor(current_order, rng)
        )
        candidate = evaluator.decode(candidate_order)
        evaluations += 1
        difference = candidate["score"] - current["score"]
        if difference < 0 or rng.random() < math.exp(-difference / max(temperature, 1e-12)):
            current_order, current = candidate_order, candidate
        if candidate["score"] < best["score"]:
            best_order, best = candidate_order, candidate
        temperature *= 0.995
    return best, evaluations


def _run_tabu(evaluator, seed, budget, initial_order=None):
    rng = random.Random(seed)
    current_order = list(initial_order or _baseline_order(evaluator))
    current = evaluator.decode(current_order)
    best_order, best = current_order.copy(), current
    tabu = {}
    evaluations = 0
    while evaluations < budget:
        candidates = []
        batch_size = min(20, budget - evaluations)
        for _ in range(batch_size):
            candidate_order = _swap_neighbor(current_order, rng)
            result = evaluator.decode(candidate_order)
            evaluations += 1
            candidates.append((candidate_order, result))
        admissible = [
            item
            for item in candidates
            if tuple(item[0]) not in tabu or item[1]["score"] < best["score"]
        ]
        if not admissible:
            admissible = candidates
        current_order, current = min(admissible, key=lambda item: item[1]["score"])
        tabu[tuple(current_order)] = evaluations + 100
        tabu = {key: expiry for key, expiry in tabu.items() if expiry >= evaluations}
        if current["score"] < best["score"]:
            best_order, best = current_order.copy(), current
    return best, evaluations


def _run_pso(evaluator, seed, budget, initial_order=None):
    rng = random.Random(seed)
    customer_count = len(evaluator.nodes) - 1
    swarm_size = min(20, budget)
    particles = []
    best_order = list(initial_order or _baseline_order(evaluator))
    best = evaluator.decode(best_order)
    global_position = None
    evaluations = 0

    for index in range(swarm_size):
        order = (
            best_order.copy()
            if index == 0
            else _random_order(rng, customer_count)
        )
        ranks = {customer: rank for rank, customer in enumerate(order)}
        position = [float(ranks[customer]) + rng.random() * 0.01 for customer in range(1, customer_count + 1)]
        velocity = [rng.uniform(-1.0, 1.0) for _ in range(customer_count)]
        result = evaluator.decode(order)
        evaluations += 1
        particles.append(
            {
                "position": position,
                "velocity": velocity,
                "best_position": position.copy(),
                "best_result": result,
            }
        )
        if result["score"] < best["score"]:
            best_order, best = order, result
            global_position = position.copy()

    if not particles:
        return best, evaluations
    if global_position is None:
        global_position = particles[0]["best_position"].copy()

    while evaluations < budget:
        for particle in particles:
            if evaluations >= budget:
                break
            for index in range(customer_count):
                velocity = (
                    0.7 * particle["velocity"][index]
                    + 1.4 * rng.random()
                    * (particle["best_position"][index] - particle["position"][index])
                    + 1.4 * rng.random()
                    * (global_position[index] - particle["position"][index])
                )
                particle["velocity"][index] = max(-4.0, min(4.0, velocity))
                particle["position"][index] += particle["velocity"][index]
            order = sorted(
                range(1, customer_count + 1),
                key=lambda customer: particle["position"][customer - 1],
            )
            result = evaluator.decode(order)
            evaluations += 1
            if result["score"] < particle["best_result"]["score"]:
                particle["best_result"] = result
                particle["best_position"] = particle["position"].copy()
            if result["score"] < best["score"]:
                best_order, best = order, result
                global_position = particle["position"].copy()
    return best, evaluations


ALGORITHMS = {
    "Ant Colony Optimization": _run_aco,
    "Genetic Algorithm": _run_genetic,
    "Simulated Annealing": _run_simulated_annealing,
    "Tabu Search": _run_tabu,
    "Particle Swarm Optimization": _run_pso,
}


def compare_algorithms(instances, evaluations=500, runs=3):
    if evaluations < 1 or runs < 1:
        raise ValueError("evaluations and runs must be positive.")
    records = []
    for data in instances:
        instance = _make_instance(data)
        evaluator = RouteEvaluator(instance)
        print(f"Comparing {instance.name} ({len(instance.nodes) - 1} customers)...")
        initial_order = _baseline_order(evaluator)
        initial_result = evaluator.decode(initial_order)
        if not initial_result["feasible"]:
            raise ValueError(
                f"Shared initializer produced an infeasible solution for {instance.name}."
            )
        for algorithm_name, algorithm in ALGORITHMS.items():
            for run_index in range(runs):
                seed = 42 + run_index
                start = time.perf_counter()
                result, used_evaluations = algorithm(
                    evaluator, seed, evaluations, initial_order
                )
                elapsed = time.perf_counter() - start
                records.append(
                    {
                        "Instance": instance.name,
                        "Algorithm": algorithm_name,
                        "Run": run_index + 1,
                        "Seed": seed,
                        "Vehicles": result["vehicle_count"],
                        "Total Distance": result["distance"],
                        "Feasible": result["feasible"],
                        "Evaluations": used_evaluations,
                        "Runtime Seconds": elapsed,
                        "Routes": json.dumps(result["routes"], separators=(",", ":")),
                    }
                )

    results = pd.DataFrame(records)
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(RESULTS_PATH, index=False)
    instance_summary = (
        results.groupby(["Instance", "Algorithm"], as_index=False)
        .agg(
            Mean_Vehicles=("Vehicles", "mean"),
            Mean_Distance=("Total Distance", "mean"),
            Feasibility_Rate=("Feasible", "mean"),
            Mean_Runtime_Seconds=("Runtime Seconds", "mean"),
        )
    )
    instance_summary.to_csv(INSTANCE_SUMMARY_PATH, index=False)
    algorithm_summary = (
        results.groupby("Algorithm", as_index=False)
        .agg(
            Mean_Vehicles=("Vehicles", "mean"),
            Mean_Distance=("Total Distance", "mean"),
            Feasibility_Rate=("Feasible", "mean"),
            Mean_Runtime_Seconds=("Runtime Seconds", "mean"),
        )
        .sort_values(["Mean_Vehicles", "Mean_Distance", "Mean_Runtime_Seconds"])
    )
    algorithm_summary.to_csv(ALGORITHM_SUMMARY_PATH, index=False)
    print("\nOverall comparison (fewer vehicles, then shorter distance):")
    print(algorithm_summary.to_string(index=False))
    print(f"\nDetailed runs: {RESULTS_PATH}")
    print(f"Per-instance summary: {INSTANCE_SUMMARY_PATH}")
    print(f"Overall summary: {ALGORITHM_SUMMARY_PATH}")
    return results, instance_summary, algorithm_summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluations", type=int, default=500)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--instance", help="Run one Solomon file stem, e.g. C101.")
    parser.add_argument("--preprocess-only", action="store_true")
    args = parser.parse_args()

    instances = preprocess_instances()
    if args.instance:
        instances = [instance for instance in instances if instance["name"].upper() == args.instance.upper()]
        if not instances:
            raise FileNotFoundError(
                f"Solomon instance {args.instance!r} was not found in {SOLOMON_DATA_DIR}."
            )
    print(f"Validated and normalized {len(instances)} Solomon instances to {PROCESSED_DATA_DIR}.")
    if not args.preprocess_only:
        compare_algorithms(instances, evaluations=args.evaluations, runs=args.runs)


if __name__ == "__main__":
    main()
