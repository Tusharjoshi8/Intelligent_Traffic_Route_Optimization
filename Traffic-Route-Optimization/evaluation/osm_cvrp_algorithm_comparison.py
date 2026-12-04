"""Compare five route optimizers on a synthetic-demand Hyderabad road CVRP."""

import argparse
import csv
import heapq
import json
import math
import random
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from config.settings import PROJECT_ROOT
from evaluation.solomon_vrptw_comparison import (
    ALGORITHMS,
    RouteEvaluator,
    _baseline_order,
)


ROAD_NETWORK_DIR = PROJECT_ROOT / "datasets" / "road_network"
ROAD_SEGMENTS_PATH = (
    ROAD_NETWORK_DIR / "road_data" / "hyderabad_hitechcity_road_segments.csv"
)
INTERSECTIONS_PATH = (
    ROAD_NETWORK_DIR
    / "intersection_data"
    / "hyderabad_hitechcity_intersections.csv"
)
TRAFFIC_SIGNALS_PATH = (
    ROAD_NETWORK_DIR
    / "intersection_data"
    / "hyderabad_hitechcity_traffic_signals.json"
)
SCENARIO_DIR = ROAD_NETWORK_DIR / "processed"
SCENARIO_PATH = SCENARIO_DIR / "hyderabad_synthetic_cvrp_customers.csv"
RESULTS_PATH = PROJECT_ROOT / "evaluation" / "osm_cvrp_algorithm_comparison.csv"
SUMMARY_PATH = PROJECT_ROOT / "evaluation" / "osm_cvrp_algorithm_summary.csv"
CONVERGENCE_PATH = (
    PROJECT_ROOT / "evaluation" / "osm_cvrp_convergence.csv"
)
EARTH_RADIUS_KM = 6371.0088
DEMAND_SEED = 42


@dataclass(frozen=True)
class RoadCVRPInstance:
    name: str
    vehicle_count: int
    capacity: float
    nodes: tuple
    distances: tuple
    region_node_count: int
    road_graph_node_count: int


def _haversine_km(lat_a, lon_a, lat_b, lon_b):
    lat_a, lon_a, lat_b, lon_b = map(
        math.radians, (lat_a, lon_a, lat_b, lon_b)
    )
    delta_lat = lat_b - lat_a
    delta_lon = lon_b - lon_a
    value = (
        math.sin(delta_lat / 2) ** 2
        + math.cos(lat_a) * math.cos(lat_b) * math.sin(delta_lon / 2) ** 2
    )
    return 2 * EARTH_RADIUS_KM * math.asin(math.sqrt(value))


def _add_edge(graph, source, destination, weight):
    graph.setdefault(source, {})
    graph[source][destination] = min(
        weight, graph[source].get(destination, math.inf)
    )


def _load_road_graph():
    for path in (ROAD_SEGMENTS_PATH, INTERSECTIONS_PATH, TRAFFIC_SIGNALS_PATH):
        if not path.is_file():
            raise FileNotFoundError(f"Required Hyderabad road data is missing: {path}")

    segments = pd.read_csv(
        ROAD_SEGMENTS_PATH,
        dtype={"from_node": str, "to_node": str, "oneway": str},
    )
    required_columns = {
        "from_node",
        "to_node",
        "from_lat",
        "from_lon",
        "to_lat",
        "to_lon",
        "oneway",
    }
    if not required_columns.issubset(segments.columns):
        raise ValueError(
            "Road-segment CSV must contain: "
            + ", ".join(sorted(required_columns))
        )

    graph = {}
    coordinates = {}
    for row in segments.itertuples(index=False):
        if pd.isna(row.from_node) or pd.isna(row.to_node):
            continue
        source, destination = str(row.from_node), str(row.to_node)
        source_coords = (float(row.from_lat), float(row.from_lon))
        destination_coords = (float(row.to_lat), float(row.to_lon))
        coordinates.setdefault(source, source_coords)
        coordinates.setdefault(destination, destination_coords)
        weight = _haversine_km(*source_coords, *destination_coords)
        oneway = str(row.oneway).strip().lower()
        if oneway == "-1":
            _add_edge(graph, destination, source, weight)
        else:
            _add_edge(graph, source, destination, weight)
            if oneway not in {"yes", "true", "1"}:
                _add_edge(graph, destination, source, weight)
    for node in coordinates:
        graph.setdefault(node, {})

    intersections = pd.read_csv(INTERSECTIONS_PATH, dtype={"node_id": str})
    required_columns = {"node_id", "latitude", "longitude"}
    if not required_columns.issubset(intersections.columns):
        raise ValueError(
            "Intersection CSV must contain: "
            + ", ".join(sorted(required_columns))
        )
    intersection_coordinates = {
        str(row.node_id): (float(row.latitude), float(row.longitude))
        for row in intersections.itertuples(index=False)
        if not pd.isna(row.node_id)
    }
    signal_data = json.loads(TRAFFIC_SIGNALS_PATH.read_text(encoding="utf-8"))
    signal_nodes = {
        str(element["id"])
        for element in signal_data.get("elements", [])
        if element.get("type") == "node" and "id" in element
    }
    return graph, coordinates, intersection_coordinates, signal_nodes


def _reverse_graph(graph):
    reverse = {node: {} for node in graph}
    for source, neighbors in graph.items():
        for destination, weight in neighbors.items():
            reverse[destination][source] = weight
    return reverse


def _reachable(graph, start):
    reached = {start}
    pending = [start]
    while pending:
        node = pending.pop()
        for neighbor in graph[node]:
            if neighbor not in reached:
                reached.add(neighbor)
                pending.append(neighbor)
    return reached


def _shortest_paths(graph, start):
    distances = {start: 0.0}
    pending = [(0.0, start)]
    while pending:
        distance, node = heapq.heappop(pending)
        if distance != distances[node]:
            continue
        for neighbor, weight in graph[node].items():
            candidate = distance + weight
            if candidate < distances.get(neighbor, math.inf):
                distances[neighbor] = candidate
                heapq.heappush(pending, (candidate, neighbor))
    return distances


def _select_network_region(graph, intersection_coordinates, signal_nodes):
    reverse = _reverse_graph(graph)
    candidates = set(intersection_coordinates) & set(graph)
    signal_candidates = sorted(signal_nodes & set(graph))
    if not candidates or not signal_candidates:
        raise ValueError(
            "No mapped intersections or OSM traffic signals are available "
            "in the road graph."
        )

    regions = []
    for signal in signal_candidates:
        region = _reachable(graph, signal) & _reachable(reverse, signal)
        regions.append((len(candidates & region), signal, region))
    _, depot_node, region = max(
        regions,
        key=lambda item: (item[0], item[1]),
    )
    region_candidates = candidates & region
    if len(region_candidates) < 6:
        raise ValueError(
            "The traffic-signal-connected road region has fewer than six "
            "candidate intersections."
        )

    region_signals = sorted(signal_nodes & region)
    if len(region_signals) > 1:
        signal_distances = {
            signal: _shortest_paths(graph, signal)
            for signal in region_signals
        }
        depot_node = min(
            region_signals,
            key=lambda signal: (
                sum(signal_distances[signal][other] for other in region_signals),
                signal,
            ),
        )
    return depot_node, sorted(region_candidates - {depot_node}), region


def _select_customers(candidates, coordinates, depot_node, customer_count):
    if customer_count < 5:
        raise ValueError("customer_count must be at least 5.")
    if customer_count > len(candidates):
        raise ValueError(
            f"Requested {customer_count} customers, but only "
            f"{len(candidates)} mutually reachable candidate intersections exist."
        )

    depot_lat, depot_lon = coordinates[depot_node]
    selected = [
        max(
            candidates,
            key=lambda node: (
                _haversine_km(
                    depot_lat,
                    depot_lon,
                    *coordinates[node],
                ),
                node,
            ),
        )
    ]
    while len(selected) < customer_count:
        remaining = set(candidates) - set(selected)
        selected.append(
            max(
                remaining,
                key=lambda node: (
                    min(
                        _haversine_km(
                            *coordinates[node],
                            *coordinates[chosen],
                        )
                        for chosen in [depot_node] + selected
                    ),
                    node,
                ),
            )
        )
    return selected


def create_scenario(customer_count=20, capacity=50):
    """Create a deterministic customer/demand scenario on the OSM road graph."""
    if capacity <= 0:
        raise ValueError("capacity must be positive.")
    graph, road_coordinates, intersection_coordinates, signal_nodes = (
        _load_road_graph()
    )
    coordinates = {
        **road_coordinates,
        **intersection_coordinates,
    }
    depot_node, candidates, region = _select_network_region(
        graph,
        intersection_coordinates,
        signal_nodes,
    )
    customers = _select_customers(
        candidates,
        coordinates,
        depot_node,
        customer_count,
    )
    terminals = [depot_node] + customers
    rng = random.Random(DEMAND_SEED)
    customer_demands = [rng.randint(5, 20) for _ in customers]
    if max(customer_demands) > capacity:
        raise ValueError(
            "Capacity must be at least 20 to accommodate generated customer demands."
        )

    distance_rows = []
    for source in terminals:
        paths = _shortest_paths(graph, source)
        missing = [node for node in terminals if node not in paths]
        if missing:
            raise ValueError(
                f"Terminals are not mutually reachable from OSM node {source}: "
                f"{missing}"
            )
        distance_rows.append(tuple(paths[node] for node in terminals))

    scenario_rows = [
        {
            "customer_id": 0,
            "osm_node_id": depot_node,
            "latitude": coordinates[depot_node][0],
            "longitude": coordinates[depot_node][1],
            "demand": 0,
            "role": "depot",
            "capacity": capacity,
            "demand_seed": DEMAND_SEED,
        }
    ]
    scenario_rows.extend(
        {
            "customer_id": index,
            "osm_node_id": node,
            "latitude": coordinates[node][0],
            "longitude": coordinates[node][1],
            "demand": customer_demands[index - 1],
            "role": "customer",
            "capacity": capacity,
            "demand_seed": DEMAND_SEED,
        }
        for index, node in enumerate(customers, start=1)
    )
    SCENARIO_DIR.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(scenario_rows).to_csv(SCENARIO_PATH, index=False)
    nodes = tuple(
        {
            "customer_id": row["customer_id"],
            "x": row["longitude"],
            "y": row["latitude"],
            "demand": row["demand"],
            "ready_time": 0,
            "due_date": math.inf,
            "service_time": 0,
        }
        for row in scenario_rows
    )
    return RoadCVRPInstance(
        name=f"Hyderabad-OSM-CVRP-{customer_count}",
        vehicle_count=customer_count,
        capacity=capacity,
        nodes=nodes,
        distances=tuple(distance_rows),
        region_node_count=len(region),
        road_graph_node_count=len(graph),
    )


class _TrackingEvaluator(RouteEvaluator):
    def __init__(self, instance):
        super().__init__(instance)
        self.score_history = []

    def decode(self, order):
        result = super().decode(order)
        self.score_history.append(result["score"])
        return result


def compare_algorithms(instance, evaluations=500, runs=3):
    if evaluations < 2 or runs < 1:
        raise ValueError("evaluations must be at least 2 and runs must be positive.")
    results = []
    convergence = []
    print(
        f"Comparing {instance.name} "
        f"({len(instance.nodes) - 1} customers; road distances in km)..."
    )
    baseline_evaluator = RouteEvaluator(instance)
    initial_order = _baseline_order(baseline_evaluator)
    if not baseline_evaluator.decode(initial_order)["feasible"]:
        raise ValueError("The shared initializer produced an infeasible solution.")

    for algorithm_name, algorithm in ALGORITHMS.items():
        for run_index in range(runs):
            seed = 42 + run_index
            evaluator = _TrackingEvaluator(instance)
            start = time.perf_counter()
            result, used_evaluations = algorithm(
                evaluator,
                seed,
                evaluations - 1,
                initial_order,
            )
            elapsed = time.perf_counter() - start
            if (
                used_evaluations != evaluations - 1
                or len(evaluator.score_history) != evaluations
            ):
                raise RuntimeError(
                    f"{algorithm_name} used {len(evaluator.score_history)} "
                    f"objective evaluations; expected {evaluations}."
                )
            best_so_far = math.inf
            curve = []
            for evaluation_number, score in enumerate(
                evaluator.score_history, start=1
            ):
                best_so_far = min(best_so_far, score)
                curve.append(
                    {
                        "Instance": instance.name,
                        "Algorithm": algorithm_name,
                        "Run": run_index + 1,
                        "Seed": seed,
                        "Evaluation": evaluation_number,
                        "Best Score": best_so_far,
                    }
                )
            convergence.extend(curve)
            results.append(
                {
                    "Instance": instance.name,
                    "Algorithm": algorithm_name,
                    "Run": run_index + 1,
                    "Seed": seed,
                    "Vehicles": result["vehicle_count"],
                    "Total Distance (km)": result["distance"],
                    "Feasible": result["feasible"],
                    "Evaluations": len(evaluator.score_history),
                    "Runtime Seconds": elapsed,
                    "Routes": json.dumps(result["routes"], separators=(",", ":")),
                    "Convergence": json.dumps(
                        [row["Best Score"] for row in curve],
                        separators=(",", ":"),
                    ),
                }
            )

    result_frame = pd.DataFrame(results)
    summary = (
        result_frame.groupby("Algorithm", as_index=False)
        .agg(
            Mean_Vehicles=("Vehicles", "mean"),
            Mean_Distance_km=("Total Distance (km)", "mean"),
            Feasibility_Rate=("Feasible", "mean"),
            Mean_Evaluations=("Evaluations", "mean"),
            Mean_Runtime_Seconds=("Runtime Seconds", "mean"),
        )
        .sort_values(
            ["Mean_Vehicles", "Mean_Distance_km", "Mean_Runtime_Seconds"]
        )
    )
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    result_frame.to_csv(RESULTS_PATH, index=False)
    summary.to_csv(SUMMARY_PATH, index=False)
    pd.DataFrame(convergence).to_csv(CONVERGENCE_PATH, index=False)
    print("\nOverall comparison (fewer vehicles, then shorter road distance):")
    print(summary.to_string(index=False))
    print(f"\nSynthetic scenario: {SCENARIO_PATH}")
    print(f"Detailed runs: {RESULTS_PATH}")
    print(f"Summary: {SUMMARY_PATH}")
    print(f"Convergence: {CONVERGENCE_PATH}")
    return result_frame, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--customers", type=int, default=20)
    parser.add_argument("--capacity", type=int, default=50)
    parser.add_argument("--evaluations", type=int, default=500)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--preprocess-only", action="store_true")
    args = parser.parse_args()

    instance = create_scenario(
        customer_count=args.customers,
        capacity=args.capacity,
    )
    print(
        f"Created {instance.name} with {len(instance.nodes) - 1} "
        f"synthetic-demand customers on a {instance.road_graph_node_count}-node "
        f"directed OSM graph ({instance.region_node_count} nodes in the "
        "traffic-signal-connected region)."
    )
    if not args.preprocess_only:
        compare_algorithms(
            instance,
            evaluations=args.evaluations,
            runs=args.runs,
        )


if __name__ == "__main__":
    main()
