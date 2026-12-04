"""Preprocess OR-Library VRPNC instances and compare five route optimizers."""

import argparse
import csv
import json
import math
import time
from dataclasses import dataclass

import pandas as pd

from config.settings import CVRP_DATA_DIR, PROJECT_ROOT
from evaluation.solomon_vrptw_comparison import (
    ALGORITHMS,
    RouteEvaluator,
    _baseline_order,
)


PROCESSED_DATA_DIR = PROJECT_ROOT / "datasets" / "cvrp" / "processed"
RESULTS_PATH = PROJECT_ROOT / "evaluation" / "vrpnc_algorithm_comparison.csv"
INSTANCE_SUMMARY_PATH = (
    PROJECT_ROOT / "evaluation" / "vrpnc_instance_summary.csv"
)
ALGORITHM_SUMMARY_PATH = (
    PROJECT_ROOT / "evaluation" / "vrpnc_algorithm_summary.csv"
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
class VRPNCInstance:
    name: str
    vehicle_count: int
    capacity: float
    nodes: tuple
    distances: tuple
    max_route_duration: float


def _read_instance(path):
    """Parse one OR-Library VRPNC file and validate its numeric records."""
    lines = [line.split() for line in path.read_text(encoding="utf-8-sig").splitlines()]
    lines = [tokens for tokens in lines if tokens]
    if not lines or len(lines[0]) != 4:
        raise ValueError(f"{path.name}: expected a four-value VRPNC header.")

    try:
        customer_count = int(lines[0][0])
        capacity = float(lines[0][1])
        max_route_duration = float(lines[0][2])
        service_time = float(lines[0][3])
    except ValueError as error:
        raise ValueError(f"{path.name}: invalid VRPNC header values.") from error

    if customer_count < 1 or capacity <= 0 or max_route_duration <= 0 or service_time < 0:
        raise ValueError(f"{path.name}: invalid customer count, capacity, or route constraints.")
    if len(lines) != customer_count + 2:
        raise ValueError(
            f"{path.name}: expected depot plus {customer_count} customer rows; "
            f"found {max(0, len(lines) - 1)}."
        )

    nodes = []
    for customer_id, tokens in enumerate(lines[1:]):
        if len(tokens) != (2 if customer_id == 0 else 3):
            raise ValueError(f"{path.name}: malformed coordinate/demand row {customer_id}.")
        try:
            x, y = float(tokens[0]), float(tokens[1])
            demand = 0.0 if customer_id == 0 else float(tokens[2])
        except ValueError as error:
            raise ValueError(f"{path.name}: non-numeric row {customer_id}.") from error
        if not all(math.isfinite(value) for value in (x, y, demand)):
            raise ValueError(f"{path.name}: non-finite value in row {customer_id}.")
        if demand < 0 or demand > capacity:
            raise ValueError(f"{path.name}: invalid demand for customer {customer_id}.")
        nodes.append(
            {
                "customer_id": customer_id,
                "x": x,
                "y": y,
                "demand": demand,
                "ready_time": 0.0,
                "due_date": max_route_duration,
                "service_time": 0.0 if customer_id == 0 else service_time,
            }
        )
    return customer_count, capacity, max_route_duration, nodes


def preprocess_instances(instance_paths=None):
    """Validate all VRPNC inputs and save normalized per-instance CSV files."""
    paths = list(instance_paths or CVRP_DATA_DIR.glob("vrpnc*.txt"))
    paths.sort(key=lambda path: int(path.stem.removeprefix("vrpnc")))
    if not paths:
        raise FileNotFoundError(f"No OR-Library VRPNC instances found in {CVRP_DATA_DIR}.")

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    processed = []
    for path in paths:
        customer_count, capacity, duration, nodes = _read_instance(path)
        output_path = PROCESSED_DATA_DIR / f"{path.stem}.csv"
        with output_path.open("w", newline="", encoding="utf-8") as output_file:
            writer = csv.DictWriter(output_file, fieldnames=NODE_COLUMNS)
            writer.writeheader()
            writer.writerows(nodes)
        processed.append(
            {
                "name": path.stem,
                "customer_count": customer_count,
                "capacity": capacity,
                "max_route_duration": duration,
                "nodes": tuple(nodes),
            }
        )
    return processed


def _make_instance(data):
    nodes = data["nodes"]
    distances = tuple(
        tuple(
            math.hypot(source["x"] - destination["x"], source["y"] - destination["y"])
            for destination in nodes
        )
        for source in nodes
    )
    return VRPNCInstance(
        name=data["name"],
        vehicle_count=data["customer_count"],
        capacity=data["capacity"],
        nodes=tuple(nodes),
        distances=distances,
        max_route_duration=data["max_route_duration"],
    )


def compare_algorithms(instances, evaluations=500, runs=3):
    if evaluations < 1 or runs < 1:
        raise ValueError("evaluations and runs must be positive.")
    records = []
    for data in instances:
        instance = _make_instance(data)
        evaluator = RouteEvaluator(instance)
        initial_order = _baseline_order(evaluator)
        initial_result = evaluator.decode(initial_order)
        if not initial_result["feasible"]:
            raise ValueError(f"Shared initializer failed for {instance.name}.")

        print(
            f"Comparing {instance.name} ({data['customer_count']} customers; "
            f"route duration limit {data['max_route_duration']:g})..."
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
                        "Capacity And Duration Feasible": result["feasible"],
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
            Feasibility_Rate=("Capacity And Duration Feasible", "mean"),
            Mean_Runtime_Seconds=("Runtime Seconds", "mean"),
        )
    )
    instance_summary.to_csv(INSTANCE_SUMMARY_PATH, index=False)
    algorithm_summary = (
        results.groupby("Algorithm", as_index=False)
        .agg(
            Mean_Vehicles=("Vehicles", "mean"),
            Mean_Distance=("Total Distance", "mean"),
            Feasibility_Rate=("Capacity And Duration Feasible", "mean"),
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
    parser.add_argument("--instance", help="Run one instance, e.g. vrpnc1.")
    parser.add_argument("--preprocess-only", action="store_true")
    args = parser.parse_args()

    instances = preprocess_instances()
    if args.instance:
        instances = [
            instance
            for instance in instances
            if instance["name"].lower() == args.instance.lower()
        ]
        if not instances:
            raise FileNotFoundError(
                f"VRPNC instance {args.instance!r} was not found in {CVRP_DATA_DIR}."
            )
    print(f"Validated and normalized {len(instances)} instances to {PROCESSED_DATA_DIR}.")
    if not args.preprocess_only:
        compare_algorithms(instances, evaluations=args.evaluations, runs=args.runs)


if __name__ == "__main__":
    main()
