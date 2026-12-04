import math

from evaluation.solomon_vrptw_comparison import (
    ALGORITHMS,
    RouteEvaluator,
    _make_instance,
    _read_instance,
)


def _small_instance():
    nodes = [
        {
            "customer_id": 0,
            "x": 0.0,
            "y": 0.0,
            "demand": 0.0,
            "ready_time": 0.0,
            "due_date": 1000.0,
            "service_time": 0.0,
        }
    ]
    for customer_id, x in enumerate((1.0, 2.0, 10.0, 11.0), start=1):
        nodes.append(
            {
                "customer_id": customer_id,
                "x": x,
                "y": 0.0,
                "demand": 1.0,
                "ready_time": 0.0,
                "due_date": 1000.0,
                "service_time": 0.0,
            }
        )
    return _make_instance(
        {
            "name": "tiny",
            "vehicle_count": 3,
            "capacity": 2.0,
            "nodes": tuple(nodes),
        }
    )


def test_solomon_parser_normalizes_all_customer_rows(tmp_path):
    source = tmp_path / "tiny.txt"
    records = [
        "TINY",
        "VEHICLE",
        "NUMBER CAPACITY",
        " 3 2",
        "CUSTOMER",
        "CUST NO. XCOORD. YCOORD. DEMAND READY TIME DUE DATE SERVICE TIME",
    ]
    records.extend(
        f"{customer_id} {customer_id} 0 {0 if customer_id == 0 else 1} 0 1000 0"
        for customer_id in range(101)
    )
    source.write_text("\n".join(records), encoding="utf-8")

    vehicle_count, capacity, nodes = _read_instance(source)

    assert vehicle_count == 3
    assert capacity == 2
    assert len(nodes) == 101
    assert nodes[0]["customer_id"] == 0
    assert nodes[-1]["customer_id"] == 100


def test_decoder_splits_routes_to_respect_capacity():
    result = RouteEvaluator(_small_instance()).decode([1, 2, 3, 4])

    assert result["feasible"] is True
    assert result["vehicle_count"] == 2
    assert result["routes"] == [[0, 1, 2, 0], [0, 3, 4, 0]]
    assert math.isclose(result["distance"], 26.0)


def test_five_algorithms_use_same_evaluator_and_return_valid_routes():
    evaluator = RouteEvaluator(_small_instance())
    for algorithm in ALGORITHMS.values():
        result, evaluations = algorithm(evaluator, seed=7, budget=7)
        visited = [
            customer
            for route in result["routes"]
            for customer in route[1:-1]
        ]

        assert evaluations == 7
        assert result["feasible"] is True
        assert sorted(visited) == [1, 2, 3, 4]
        assert result["vehicle_count"] == len(result["routes"])
