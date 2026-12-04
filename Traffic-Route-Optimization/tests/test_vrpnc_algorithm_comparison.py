import math

from evaluation.solomon_vrptw_comparison import ALGORITHMS, RouteEvaluator
from evaluation.vrpnc_algorithm_comparison import (
    _make_instance,
    _read_instance,
)


def _write_tiny_instance(path):
    path.write_text(
        "3 4 8 1\n"
        "0 0\n"
        "1 0 1\n"
        "2 0 1\n"
        "3 0 1\n",
        encoding="utf-8",
    )
    return path


def test_vrpnc_parser_reads_header_and_customer_rows(tmp_path):
    customer_count, capacity, duration, nodes = _read_instance(
        _write_tiny_instance(tmp_path / "tiny.txt")
    )

    assert customer_count == 3
    assert capacity == 4
    assert duration == 8
    assert len(nodes) == 4
    assert nodes[0]["customer_id"] == 0
    assert nodes[1]["service_time"] == 1


def test_vrpnc_decoder_enforces_return_in_route_duration(tmp_path):
    path = _write_tiny_instance(tmp_path / "tiny.txt")
    count, capacity, duration, nodes = _read_instance(path)
    evaluator = RouteEvaluator(
        _make_instance(
            {
                "name": "tiny",
                "customer_count": count,
                "capacity": capacity,
                "max_route_duration": duration,
                "nodes": tuple(nodes),
            }
        )
    )
    result = evaluator.decode([1, 2, 3])
    assert result["feasible"] is True
    assert result["routes"] == [[0, 1, 2, 0], [0, 3, 0]]
    assert math.isclose(result["distance"], 10.0)


def test_five_algorithms_respect_vrpnc_route_constraints(tmp_path):
    path = _write_tiny_instance(tmp_path / "tiny.txt")
    count, capacity, duration, nodes = _read_instance(path)
    evaluator = RouteEvaluator(
        _make_instance(
            {
                "name": "tiny",
                "customer_count": count,
                "capacity": capacity,
                "max_route_duration": duration,
                "nodes": tuple(nodes),
            }
        )
    )
    for algorithm in ALGORITHMS.values():
        result, evaluations = algorithm(evaluator, seed=7, budget=7)
        assert evaluations == 7
        assert result["feasible"] is True
        served = [
            customer
            for route in result["routes"]
            for customer in route[1:-1]
        ]
        assert sorted(served) == [1, 2, 3]
